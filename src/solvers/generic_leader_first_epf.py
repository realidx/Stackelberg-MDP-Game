from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple, Optional
from fractions import Fraction

# Reuse EPF primitives from your leader-first implementation
from src.solvers.infinite_epf_value_iteration import EPF, EPFPoint, Origin


class LeaderFirstGameAdapter:
    """Adapter interface for generic leader-first Stackelberg Markov games.

    Implementations should provide:
      - states(): iterable of state keys (hashable)
      - root(): initial state key
      - A1(s): list of leader actions available at state s
      - A2(s, a1): list of follower actions after leader picks a1 at s
      - step(s, a1, a2): successor state key s'
      - reward(s, a1, a2): tuple (r1, r2) immediate totals for leader/follower in this stage
    """
    def states(self) -> List[Any]: ...
    def root(self) -> Any: ...
    def A1(self, s: Any) -> List[Any]: ...
    def A2(self, s: Any, a1: Any) -> List[Any]: ...
    def step(self, s: Any, a1: Any, a2: Any) -> Any: ...
    def reward(self, s: Any, a1: Any, a2: Any) -> Tuple[float, float]: ...


def transform_dual(child: EPF,
                   gamma1: Fraction,
                   gamma2: Fraction,
                   r1: Fraction,
                   r2: Fraction,
                   origin: Optional[Origin] = None) -> EPF:
    """Dual-discount affine map: x = r2 + γ2·x', y = r1 + γ1·y'.
    If child empty or gammas == 0, returns singleton (r2, r1).
    """
    if not isinstance(gamma1, Fraction):
        gamma1 = Fraction(gamma1).limit_denominator(10**6)
    if not isinstance(gamma2, Fraction):
        gamma2 = Fraction(gamma2).limit_denominator(10**6)
    r1f = r1 if isinstance(r1, Fraction) else Fraction(r1).limit_denominator(10**6)
    r2f = r2 if isinstance(r2, Fraction) else Fraction(r2).limit_denominator(10**6)
    if not child.points or (gamma1 == 0 and gamma2 == 0):
        return EPF([EPFPoint(r2f, r1f, origin)])
    pts: List[EPFPoint] = []
    for p in child.points:
        x = r2f + gamma2 * p.follower_payoff
        y = r1f + gamma1 * p.leader_payoff
        pts.append(EPFPoint(x, y, origin))
    return EPF(pts)


StateKey = Any


class GenericLeaderFirstEPF:
    def __init__(self,
                 game: LeaderFirstGameAdapter,
                 gamma1: float,
                 gamma2: float,
                 max_den: int = 10**6):
        assert 0.0 < gamma1 < 1.0 and 0.0 < gamma2 < 1.0
        self.g = game
        self.gamma1: Fraction = Fraction(gamma1).limit_denominator(max_den)
        self.gamma2: Fraction = Fraction(gamma2).limit_denominator(max_den)
        self.states: List[StateKey] = list(self.g.states())
        self.levels: List[Dict[StateKey, EPF]] = []

    # ----- one-state backup (leader-first) -----
    def _backup_state_level(self,
                            s: StateKey,
                            use_continuation: bool,
                            U_prev: Optional[Dict[StateKey, EPF]]) -> EPF:
        aLs = self.g.A1(s)
        if not aLs:
            return EPF([])

        leader_children: List[EPF] = []
        for aL in aLs:
            aFs = self.g.A2(s, aL)
            min_domains: List[Fraction] = []
            transformed: List[EPF] = []
            for aF in aFs:
                sp = self.g.step(s, aL, aF)
                cont = EPF([]) if (not use_continuation or U_prev is None) else U_prev[sp]
                r1, r2 = self.g.reward(s, aL, aF)
                r1f = Fraction(r1).limit_denominator(10**6)
                r2f = Fraction(r2).limit_denominator(10**6)
                curve = transform_dual(cont, self.gamma1, self.gamma2, r1f, r2f,
                                       origin=Origin(aF=aF, aL=aL, s_prime=sp, r1_total=r1f, r2_total=r2f))
                transformed.append(curve)
                if curve.points:
                    min_domains.append(curve.domain_min())

            # Compute threshold tau
            tau = max(min_domains) if min_domains else None

            # CRITICAL FIX: Merge first, compute UCE, THEN truncate
            # (not truncate before merge as before)
            merged = []
            for c in transformed:
                merged.extend(c.points)
            follower_env = EPF(merged).upper_concave_envelope()

            # Apply truncation to the follower envelope (after UCE)
            # IMPORTANT: Keep tau as Fraction for numerical precision (don't convert to float)
            follower_env = follower_env.left_truncate(tau) if tau is not None else follower_env

            leader_children.append(follower_env)

        merged = []
        for c in leader_children:
            merged.extend(c.points)
        return EPF(merged).upper_concave_envelope()

    # ----- levels and solve -----
    def build_level1(self) -> Dict[StateKey, EPF]:
        U1: Dict[StateKey, EPF] = {}
        for s in self.states:
            U1[s] = self._backup_state_level(s, use_continuation=False, U_prev=None)
        self.levels = [U1]
        return U1

    def build_next_level(self) -> Dict[StateKey, EPF]:
        assert self.levels, "Call build_level1() first."
        U_prev = self.levels[-1]
        Uk: Dict[StateKey, EPF] = {}
        for s in self.states:
            Uk[s] = self._backup_state_level(s, use_continuation=True, U_prev=U_prev)
        self.levels.append(Uk)
        return Uk

    def solve(self, max_levels: int = 200, tol: float = 1e-6, verbose: bool = False) -> Dict[StateKey, EPF]:
        last = self.build_level1()
        if verbose:
            print("[Generic-EPF] Level 1 built.")
        for k in range(2, max_levels + 1):
            Uk = self.build_next_level()
            delta = 0.0
            for s in self.states:
                delta = max(delta, Uk[s].sup_norm_diff(last[s]))
            if verbose:
                print(f"[Generic-EPF] Level {k}  maxΔ={delta:.6g}")
            if delta <= tol:
                if verbose:
                    print("[Generic-EPF] Converged.")
                break
            last = Uk
        return self.levels[-1]

    def get_root_epf(self) -> EPF:
        return self.levels[-1][self.g.root()]

    def convergence_history_for_state(self, s: Optional[StateKey] = None):
        assert self.levels, "Run solve() first."
        if s is None:
            s = self.g.root()
        history = []
        prev = None
        for i, Uk in enumerate(self.levels, start=1):
            epf = Uk[s]
            pts = [(float(p.follower_payoff), float(p.leader_payoff)) for p in epf.points]
            delta = None if prev is None else epf.sup_norm_diff(prev)
            history.append({"iter": i, "delta": delta, "points": pts})
            prev = epf
        return history

    # ----- policy extraction (leader-first; mixing at both layers) -----
    def extract_policy(self,
                       start_state: Optional[StateKey] = None) -> Tuple[
                           Dict[StateKey, Dict[Any, float]],
                           Dict[Tuple[StateKey, Any], Dict[Any, float]]
                       ]:
        assert self.levels, "Run solve() first."
        Ustar = self.levels[-1]
        if start_state is None:
            start_state = self.g.root()
        leader_policy: Dict[StateKey, Dict[Any, float]] = {}
        follower_policy: Dict[Tuple[StateKey, Any], Dict[Any, float]] = {}
        processed: Dict[StateKey, Fraction] = {}
        g1, g2 = self.gamma1, self.gamma2

        def select_target_mu(epf: EPF) -> Fraction:
            if not epf.points:
                return Fraction(0, 1)
            p = max(epf.points, key=lambda q: q.leader_payoff)
            return p.follower_payoff

        def dfs(s: StateKey, mu_goal: Optional[Fraction] = None):
            if s in processed:
                return
            epf_s = Ustar[s]
            mu_goal = select_target_mu(epf_s) if mu_goal is None else mu_goal
            processed[s] = mu_goal

            # Build follower-node EPFs per leader action with truncated child curves
            aLs = self.g.A1(s)
            leader_children: List[Tuple[Any, EPF, List[Tuple[Any, EPF, EPF, Tuple[Fraction, Fraction], StateKey]]]] = []
            for aL in aLs:
                child_curves = []
                min_domains: List[Fraction] = []
                for aF in self.g.A2(s, aL):
                    sp = self.g.step(s, aL, aF)
                    cont = Ustar[sp]
                    r1, r2 = self.g.reward(s, aL, aF)
                    r1f = Fraction(r1).limit_denominator(10**6)
                    r2f = Fraction(r2).limit_denominator(10**6)
                    curve = transform_dual(cont, g1, g2, r1f, r2f,
                                           origin=Origin(aF=aF, aL=aL, s_prime=sp, r1_total=r1f, r2_total=r2f))
                    child_curves.append((aF, curve, (r1f, r2f), sp))
                    if curve.points:
                        min_domains.append(curve.domain_min())
                tau = max(min_domains) if min_domains else None
                recs = []
                merged = []
                for (aF, curve, immed, sp) in child_curves:
                    trunc = curve.left_truncate(tau) if tau is not None else curve
                    recs.append((aF, curve, trunc, immed, sp))
                    merged.extend(trunc.points)
                follower_env = EPF(merged).upper_concave_envelope()
                leader_children.append((aL, follower_env, recs))

            # Leader envelope and mixing at μ
            merged = []
            for (_aL, fe, _recs) in leader_children:
                merged.extend(fe.points)
            leader_env = EPF(merged).upper_concave_envelope()
            if not leader_env.points:
                return
            mu_goal = min(max(mu_goal, leader_env.points[0].follower_payoff), leader_env.points[-1].follower_payoff)
            pts = leader_env.points
            lo = 0
            while lo + 1 < len(pts) and pts[lo + 1].follower_payoff <= mu_goal:
                lo += 1
            hi = min(lo + 1, len(pts) - 1)
            v0, v1 = pts[lo], pts[hi]
            mu0, mu1 = v0.follower_payoff, v1.follower_payoff

            def argmax_leader_at(mu_x: Fraction):
                best = None
                best_val = None
                for (aL, fe, recs) in leader_children:
                    y = fe.evaluate(mu_x)
                    if best_val is None or y > best_val:
                        best_val = y
                        best = (aL, fe, recs)
                return best

            aL0, fe0, recs0 = argmax_leader_at(mu0)
            aL1, fe1, recs1 = argmax_leader_at(mu1)
            leader_mix: Dict[Any, float] = {}
            if mu1 == mu0 or aL0 == aL1:
                leader_mix[aL0] = 1.0
            else:
                theta = float((mu_goal - mu0) / (mu1 - mu0))
                theta = max(0.0, min(1.0, theta))
                leader_mix[aL0] = 1.0 - theta
                leader_mix[aL1] = theta
            leader_policy[s] = leader_mix

            # Follower mixing inside each leader branch
            def follower_mix_for(recs_branch, mu_branch: Fraction):
                merged = []
                for (_aF, _curve, trunc, _immed, _sp) in recs_branch:
                    merged.extend(trunc.points)
                env = EPF(merged).upper_concave_envelope()
                if not env.points:
                    return {}, []
                lo = 0
                while lo + 1 < len(env.points) and env.points[lo + 1].follower_payoff <= mu_branch:
                    lo += 1
                hi = min(lo + 1, len(env.points) - 1)
                vL, vR = env.points[lo], env.points[hi]
                muL, muR = vL.follower_payoff, vR.follower_payoff

                def arg_edge_at(mu_x: Fraction):
                    best = None
                    best_val = None
                    for (aF, _curve, trunc, _immed, sp) in recs_branch:
                        y = trunc.evaluate(mu_x)
                        if best_val is None or y > best_val:
                            best_val = y
                            best = (aF, sp, _immed)
                    return best

                aF_L, sp_L, imm_L = arg_edge_at(muL)
                aF_R, sp_R, imm_R = arg_edge_at(muR)
                if muR == muL or aF_L == aF_R:
                    return ({aF_L: 1.0}, [(aF_L, muL, sp_L, imm_L)])
                alphaF = float((mu_branch - muL) / (muR - muL))
                alphaF = max(0.0, min(1.0, alphaF))
                return ({aF_L: 1.0 - alphaF, aF_R: alphaF},
                        [(aF_L, muL, sp_L, imm_L), (aF_R, muR, sp_R, imm_R)])

            branches = []
            if leader_mix.get(aL0, 0.0) > 0:
                mixF0, used0 = follower_mix_for(recs0, mu0)
                follower_policy[(s, aL0)] = mixF0
                branches.append((used0, mu0))
            if leader_mix.get(aL1, 0.0) > 0 and aL1 != aL0:
                mixF1, used1 = follower_mix_for(recs1, mu1)
                follower_policy[(s, aL1)] = mixF1
                branches.append((used1, mu1))

            # Recurse via affine inverse on μ for each used edge
            for (used_edges, mu_parent) in branches:
                for (_aF_used, mu_end, sp, (_r1, r2)) in used_edges:
                    mu_child = (mu_end - r2) / g2 if g2 != 0 else mu_end
                    dfs(sp, mu_child)

        dfs(start_state)
        return leader_policy, follower_policy

