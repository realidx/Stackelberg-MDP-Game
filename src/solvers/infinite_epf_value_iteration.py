from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional
from fractions import Fraction

# Import your game types
from src.forest_game import ForestCollectionMDP, Action

# ---------------- EPF primitives ----------------

@dataclass
class Origin:
    aF: Optional[Action] = None
    aL: Optional[Action] = None
    s_prime: Optional[Tuple[Tuple[int, int], Tuple[int, int]]] = None
    r1_total: Optional[Fraction] = None
    r2_total: Optional[Fraction] = None
    from_trunc: bool = False


@dataclass(order=True)
class EPFPoint:
    follower_payoff: Fraction  # μ2 (x-axis)
    leader_payoff: Fraction    # U1 (y-axis)
    origin: Optional[Origin] = field(default=None, compare=False)

class EPF:
    """Piecewise-linear concave frontier stored as sorted points by μ2."""
    def __init__(self, points: Optional[List[EPFPoint]] = None):
        pts = points or []
        coerced: List[EPFPoint] = []
        for p in pts:
            x = p.follower_payoff if isinstance(p.follower_payoff, Fraction) else Fraction(p.follower_payoff).limit_denominator(10**6)
            y = p.leader_payoff if isinstance(p.leader_payoff, Fraction) else Fraction(p.leader_payoff).limit_denominator(10**6)
            coerced.append(EPFPoint(x, y, p.origin if isinstance(p, EPFPoint) else None))
        self.points: List[EPFPoint] = sorted(coerced, key=lambda p: p.follower_payoff)

    @staticmethod
    def singleton(mu2: float, u1: float) -> "EPF":
        return EPF([EPFPoint(Fraction(mu2).limit_denominator(10**6),
                             Fraction(u1).limit_denominator(10**6), None)])

    def copy(self) -> "EPF":
        return EPF([EPFPoint(Fraction(p.follower_payoff), Fraction(p.leader_payoff), p.origin) for p in self.points])

    def domain_min(self) -> Fraction:
        return self.points[0].follower_payoff if self.points else Fraction(1, 0)

    def evaluate(self, mu2) -> Fraction:
        if not self.points:
            return Fraction(0, 1)
        xq = mu2 if isinstance(mu2, Fraction) else Fraction(mu2).limit_denominator(10**6)
        pts = self.points
        if xq <= pts[0].follower_payoff:
            return pts[0].leader_payoff
        if xq >= pts[-1].follower_payoff:
            return pts[-1].leader_payoff
        lo, hi = 0, len(pts) - 1
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if pts[mid].follower_payoff <= xq:
                lo = mid
            else:
                hi = mid
        x0, y0 = pts[lo].follower_payoff, pts[lo].leader_payoff
        x1, y1 = pts[hi].follower_payoff, pts[hi].leader_payoff
        t = (xq - x0) / (x1 - x0)
        return y0 + t * (y1 - y0)

    def sup_norm_diff(self, other: "EPF") -> float:
        xs = sorted({p.follower_payoff for p in self.points} | {p.follower_payoff for p in other.points})
        if not xs:
            return 0.0
        diffs = [abs(self.evaluate(x) - other.evaluate(x)) for x in xs]
        return float(max(diffs)) if diffs else 0.0

    # NEW: shift+scale transform with generic α (no (1-γ) normalization)
    @staticmethod
    def transform_with(alpha, r1, r2, child: "EPF", origin: Optional[Origin] = None) -> "EPF":
        """Return EPF for (a_L, a_F) child: x = r2 + α·x', y = r1 + α·y'.
        If child is empty and α>0, treat continuation as 0; result degenerates to singleton (r2, r1).
        """
        a = alpha if isinstance(alpha, Fraction) else Fraction(alpha).limit_denominator(10**6)
        r1f = r1 if isinstance(r1, Fraction) else Fraction(r1).limit_denominator(10**6)
        r2f = r2 if isinstance(r2, Fraction) else Fraction(r2).limit_denominator(10**6)
        if not child.points or a == 0:
            return EPF([EPFPoint(r2f, r1f, origin)])
        return EPF([EPFPoint(r2f + a * p.follower_payoff,
                             r1f + a * p.leader_payoff,
                             origin) for p in child.points])

    def left_truncate(self, threshold) -> "EPF":  # Union[float, Fraction]
        if not self.points:
            return EPF()
        keep = [p for p in self.points if p.follower_payoff >= threshold]
        if not keep:
            return EPF()
        if keep[0].follower_payoff > threshold:
            # interpolate a boundary point
            lefts = [p for p in self.points if p.follower_payoff < threshold]
            if lefts:
                L = max(lefts, key=lambda p: p.follower_payoff)
                R = keep[0]
                t = (threshold - L.follower_payoff) / (R.follower_payoff - L.follower_payoff)
                y = L.leader_payoff + t * (R.leader_payoff - L.leader_payoff)
                tag = R.origin
                if tag is not None:
                    tag = Origin(aF=tag.aF, aL=tag.aL, s_prime=tag.s_prime, r1_total=tag.r1_total, r2_total=tag.r2_total, from_trunc=True)
                keep.insert(0, EPFPoint(threshold, y, tag))
            else:
                tag = keep[0].origin
                if tag is not None:
                    tag = Origin(aF=tag.aF, aL=tag.aL, s_prime=tag.s_prime, r1_total=tag.r1_total, r2_total=tag.r2_total, from_trunc=True)
                keep.insert(0, EPFPoint(threshold, keep[0].leader_payoff, tag))
        return EPF(keep)

    def upper_concave_envelope(self) -> "EPF":
        pts = sorted(self.points, key=lambda p: (p.follower_payoff, p.leader_payoff))
        # collapse duplicate x with max y (preserve origin)
        by_x: Dict[Fraction, EPFPoint] = {}
        for p in pts:
            q = by_x.get(p.follower_payoff)
            if q is None or p.leader_payoff > q.leader_payoff:
                by_x[p.follower_payoff] = p
        pts2 = [by_x[x] for x in sorted(by_x.keys())]
        if len(pts2) <= 2:
            return EPF(pts2)
        # Use cross-product to enforce upper concavity without division
        hull: List[EPFPoint] = []
        def cross(a: EPFPoint, b: EPFPoint, c: EPFPoint) -> Fraction:
            return (b.leader_payoff - a.leader_payoff) * (c.follower_payoff - b.follower_payoff) - \
                   (b.follower_payoff - a.follower_payoff) * (c.leader_payoff - b.leader_payoff)
        for p in pts2:
            while len(hull) >= 2 and cross(hull[-2], hull[-1], p) <= 0:
                hull.pop()
            hull.append(p)
        return EPF(hull)

    def max_point(self) -> Tuple[float, float]:
        if not self.points:
            return (0.0, 0.0)
        p = max(self.points, key=lambda q: q.leader_payoff)
        return (float(p.follower_payoff), float(p.leader_payoff))

# ---------------- Solver: two-move stationary levels ----------------

StateKey = Tuple[Tuple[int, int], Tuple[int, int]]  # (leader_pos, follower_pos)

class TwoMoveEPFLevels:
    def __init__(self, mdp: ForestCollectionMDP, gamma: float, gamma_max_den: int = 10**6):
        assert 0.0 < gamma < 1.0
        self.mdp = mdp
        self.gamma: Fraction = Fraction(gamma).limit_denominator(gamma_max_den)
        self.states: List[StateKey] = self._enumerate_states()
        self.levels: List[Dict[StateKey, EPF]] = []  # U^{(k)} for k=1..K

    # --- grid state enumeration ---
    def _enumerate_states(self) -> List[StateKey]:
        if hasattr(self.mdp, "width") and hasattr(self.mdp, "height"):
            W, H = int(self.mdp.width), int(self.mdp.height)
        elif hasattr(self.mdp, "grid_size"):
            W, H = map(int, self.mdp.grid_size)
        else:
            # Fallback from forest_map
            W, H = int(self.mdp.forest_map.shape[0]), int(self.mdp.forest_map.shape[1])
        states: List[StateKey] = []
        for lx in range(W):
            for ly in range(H):
                for fx in range(W):
                    for fy in range(H):
                        states.append(((lx, ly), (fx, fy)))
        return states

    # --- environment helpers ---
    def _leader_actions(self, s: StateKey) -> List[Action]:
        (L, F) = s
        return self.mdp.get_valid_actions(L)

    def _follower_actions(self, s_after_leader: StateKey) -> List[Action]:
        (L2, F) = s_after_leader
        return self.mdp.get_valid_actions(F)

    def _leader_step(self, L: Tuple[int,int], a_L: Action) -> Tuple[Tuple[int,int], Fraction, Fraction]:
        """Apply leader move. Return next leader position and immediate rewards
        realized on leader move: (leader_wood_at_L2, follower_fruit_at_L2)."""
        L2 = self.mdp.apply_action(L, a_L)
        wood, fruit = self.mdp.get_cell_rewards(L2)
        return L2, Fraction(wood), Fraction(fruit)

    def _follower_step(self, F: Tuple[int,int], a_F: Action) -> Tuple[Tuple[int,int], Fraction, Fraction]:
        """Apply follower move. Return next follower position and immediate rewards
        realized on follower move: (follower_fruit_at_F2, leader_wood_at_F2)."""
        F2 = self.mdp.apply_action(F, a_F)
        wood, fruit = self.mdp.get_cell_rewards(F2)
        return F2, Fraction(fruit), Fraction(wood)

    # --- one state backup for a given level with α=γ (stage-level discount) ---
    def _backup_state_level(self, s: StateKey, alpha: Fraction, U_prev: Optional[Dict[StateKey, EPF]]) -> EPF:
        (L, F) = s
        aLs = self._leader_actions(s)
        if not aLs:
            return EPF.singleton(0.0, 0.0)

        leader_children: List[EPF] = []
        for aL in aLs:
            # Leader moves first
            L2, r1_leader_L2, r2_follower_L2 = self._leader_step(L, aL)
            s_after_leader = (L2, F)
            aFs = self._follower_actions(s_after_leader)

            min_mus: List[Fraction] = []
            transformed_children: List[EPF] = []

            for aF in aFs:
                F2, r2_follower_F2, r1_leader_F2 = self._follower_step(F, aF)
                s_prime = (L2, F2)
                cont = EPF.singleton(0.0, 0.0) if (alpha == 0 or U_prev is None) else U_prev[s_prime]
                # Immediate totals for this two-move stage (no intra-stage discount)
                r1_total = r1_leader_L2 + r1_leader_F2
                r2_total = r2_follower_L2 + r2_follower_F2

                curve = EPF.transform_with(alpha, r1_total, r2_total, cont,
                                           origin=Origin(aF=aF, aL=aL, s_prime=s_prime,
                                                         r1_total=r1_total, r2_total=r2_total)
                                           )
                min_mus.append(curve.domain_min())
                transformed_children.append(curve)

            tau = max(min_mus) if min_mus else None

            # Step 3: Follower node — UCE across follower actions (no per-child truncation)
            merged = []
            for c in transformed_children:
                merged.extend(c.points)
            follower_env = EPF(merged).upper_concave_envelope()

            # Step 4: Apply a single truncation to the follower envelope at tau
            follower_epf = follower_env.left_truncate(tau) if tau is not None else follower_env

            # Collect this follower-level EPF as the child for leader action aL
            leader_children.append(follower_epf)

        # leader envelope across a_L
        merged = []
        for c in leader_children:
            merged.extend(c.points)
        return EPF(merged).upper_concave_envelope()

    # --- build levels ---
    def build_level1(self) -> Dict[StateKey, EPF]:
        U1: Dict[StateKey, EPF] = {}
        for s in self.states:
            U1[s] = self._backup_state_level(s, alpha=Fraction(0, 1), U_prev=None)
        self.levels = [U1]
        return U1

    def build_next_level(self) -> Dict[StateKey, EPF]:
        assert self.levels, "Call build_level1() first."
        k = len(self.levels) + 1
        # Use fixed α = γ (stage-level discount)
        alpha: Fraction = self.gamma
        U_prev = self.levels[-1]
        U_k: Dict[StateKey, EPF] = {}
        for s in self.states:
            U_k[s] = self._backup_state_level(s, alpha=alpha, U_prev=U_prev)
        self.levels.append(U_k)
        return U_k

    def solve(self, max_levels: int = 50, tol: float = 1e-6, verbose: bool = False) -> Tuple[int, Dict[StateKey, EPF]]:
        U1 = self.build_level1()
        if verbose:
            print("[TwoMove-EPF] Level 1 built.")
        last = U1
        for k in range(2, max_levels + 1):
            U_k = self.build_next_level()
            # sup-norm difference across states
            delta = 0.0
            for s in self.states:
                delta = max(delta, U_k[s].sup_norm_diff(last[s]))
            if verbose:
                print(f"[TwoMove-EPF] Level {k}  maxΔ={delta:.6g} (α=γ={float(self.gamma):.6g})")
            if delta <= tol:
                if verbose:
                    print("[TwoMove-EPF] Converged by level difference.")
                return k, U_k
            last = U_k
        return len(self.levels), self.levels[-1]

    def get_root_epf(self) -> EPF:
        s0: StateKey = (tuple(self.mdp.leader_start), tuple(self.mdp.follower_start))
        return self.levels[-1][s0]

    # --- visualization helper: convergence history for one state ---
    def convergence_history_for_state(self, state: Optional[StateKey] = None) -> List[Dict[str, object]]:
        """Return a history suitable for visualize_epf_convergence/animate_epf_convergence.

        Each entry is a dict with keys:
          - "iter": 1-based level index
          - "delta": sup-norm diff to previous level for this state (None for first level)
          - "points": list of (mu2, u1) tuples representing the EPF frontier

        Args:
            state: If None, use (leader_start, follower_start).
        """
        assert self.levels, "Run solve() or build levels first."
        if state is None:
            state = (tuple(self.mdp.leader_start), tuple(self.mdp.follower_start))
        history: List[Dict[str, object]] = []
        prev: Optional[EPF] = None
        for i, Uk in enumerate(self.levels, start=1):
            epf = Uk[state]
            pts = [(float(p.follower_payoff), float(p.leader_payoff)) for p in epf.points]
            if prev is None:
                delta = None
            else:
                delta = epf.sup_norm_diff(prev)
            history.append({"iter": i, "delta": delta, "points": pts})
            prev = epf
        return history

    # --------- Policy extraction (fallback, no provenance) ---------
    def extract_policy(self,
                       start_state: Optional[StateKey] = None,
                       objective: str = "leader_max") -> Tuple[
                           Dict[StateKey, Dict[Action, float]],
                           Dict[Tuple[StateKey, Action], Dict[Action, float]]
                       ]:
        """Extract a stationary SEFCE for leader-first with correct mixing at both layers.

        Returns (leader_policy, follower_policy) where:
          - leader_policy[s] = {a_L: prob}
          - follower_policy[(s_after_leader, a_L)] = {a_F: prob}
        """
        assert self.levels, "Run solve() first."
        Ustar = self.levels[-1]
        if start_state is None:
            start_state = (tuple(self.mdp.leader_start), tuple(self.mdp.follower_start))

        leader_policy: Dict[StateKey, Dict[Action, float]] = {}
        follower_policy: Dict[StateKey, Dict[Action, float]] = {}
        target_mu: Dict[StateKey, Fraction] = {}

        def select_target_mu(epf: EPF) -> Fraction:
            # leader-optimal vertex (exact Fraction x)
            if not epf.points:
                return Fraction(0, 1)
            p = max(epf.points, key=lambda q: q.leader_payoff)
            return p.follower_payoff

        def dfs(s: StateKey, mu_goal: Optional[Fraction] = None):
            if s in leader_policy:
                return
            epf = Ustar[s]
            if mu_goal is None:
                mu_goal = select_target_mu(epf)
            target_mu[s] = mu_goal

            # Build follower-node EPFs per leader action (replicating backup)
            (L, F) = s
            aLs = self.mdp.get_valid_actions(L)
            alpha: Fraction = self.gamma
            leader_children: List[Tuple[Action, EPF, List[Tuple[Action, EPF, EPF, Tuple[Fraction, Fraction], StateKey]]]] = []
            # store per aL: (aF, curve_pre, curve_trunc, (r1_total, r2_total), s_prime)

            for aL in aLs:
                L2, r1_L2, r2_L2 = self._leader_step(L, aL)
                aFs = self.mdp.get_valid_actions(F)
                child_curves: List[Tuple[Action, EPF, Tuple[Fraction, Fraction], StateKey]] = []
                min_domains: List[Fraction] = []
                for aF in aFs:
                    F2, r2_F2, r1_F2 = self._follower_step(F, aF)
                    s_prime = (L2, F2)
                    cont = Ustar[s_prime]
                    r1_total = r1_L2 + r1_F2
                    r2_total = r2_L2 + r2_F2
                    curve = EPF.transform_with(alpha, r1_total, r2_total, cont,
                                                origin=Origin(aF=aF, aL=aL, s_prime=s_prime,
                                                              r1_total=r1_total, r2_total=r2_total))
                    child_curves.append((aF, curve, (r1_total, r2_total), s_prime))
                    if curve.points:
                        min_domains.append(curve.domain_min())
                tau = max(min_domains) if min_domains else None
                truncated_records: List[Tuple[Action, EPF, EPF, Tuple[Fraction, Fraction], StateKey]] = []
                merged = []
                for (aF, curve, immed, s_prime) in child_curves:
                    trunc = curve.left_truncate(tau) if tau is not None else curve.copy()
                    truncated_records.append((aF, curve, trunc, immed, s_prime))
                    merged.extend(trunc.points)
                follower_env = EPF(merged).upper_concave_envelope()
                leader_children.append((aL, follower_env, truncated_records))

            # Leader envelope across follower-node EPFs
            merged = []
            for (_aL, fe, _recs) in leader_children:
                merged.extend(fe.points)
            leader_env_all = EPF(merged).upper_concave_envelope()

            # Find segment around mu_goal
            pts = leader_env_all.points
            if not pts:
                return
            # If mu_goal outside domain, clamp
            mu_goal = min(max(mu_goal, pts[0].follower_payoff), pts[-1].follower_payoff)
            # Find bracketing vertices
            lo = 0
            while lo + 1 < len(pts) and pts[lo + 1].follower_payoff <= mu_goal:
                lo += 1
            hi = min(lo + 1, len(pts) - 1)
            v0, v1 = pts[lo], pts[hi]
            mu0, mu1 = v0.follower_payoff, v1.follower_payoff

            # Identify leader actions supporting v0 and v1 via origins (preferred)
            aL0 = v0.origin.aL if v0.origin and v0.origin.aL is not None else None
            aL1 = v1.origin.aL if v1.origin and v1.origin.aL is not None else None
            # Fallback via evaluation if origin missing
            def argmax_leader_at(mu_x: Fraction) -> Tuple[Action, EPF, List[Tuple[Action, EPF, EPF, Tuple[Fraction, Fraction], StateKey]]]:
                best = None
                best_val = None
                for (aL, fe, recs) in leader_children:
                    y = fe.evaluate(mu_x)
                    if best_val is None or y > best_val:
                        best_val = y
                        best = (aL, fe, recs)
                return best
            if aL0 is None or aL1 is None:
                aL0, fe0, recs0 = argmax_leader_at(mu0)
                aL1, fe1, recs1 = argmax_leader_at(mu1)
            else:
                # find associated follower-node envs
                fe0 = next(fe for (aL, fe, _recs) in leader_children if aL == aL0)
                fe1 = next(fe for (aL, fe, _recs) in leader_children if aL == aL1)
                recs0 = next(recs for (aL, _fe, recs) in leader_children if aL == aL0)
                recs1 = next(recs for (aL, _fe, recs) in leader_children if aL == aL1)

            # Leader mixing at the leader layer
            leader_mix: Dict[Action, float] = {}
            if mu1 == mu0 or aL0 == aL1:
                leader_mix[aL0] = 1.0
            else:
                theta = float((mu_goal - mu0) / (mu1 - mu0))
                theta = max(0.0, min(1.0, theta))
                leader_mix[aL0] = 1.0 - theta
                leader_mix[aL1] = theta
            leader_policy[s] = leader_mix

            # Follower mixing at follower node(s)
            def follower_mix_for_branch(aL_branch: Action, mu_branch: Fraction,
                                        fe_branch: EPF) -> Tuple[Dict[Action, float], List[Tuple[Action, Fraction, StateKey, Tuple[Fraction, Fraction]]]]:
                # returns mix over aF and list of used edges (aF, mu_parent_at_edge, s_prime, (r1_tot, r2_tot))
                ptsL = fe_branch.points
                if not ptsL:
                    return ({}, [])
                # locate segment bracketing mu_branch
                loL = 0
                while loL + 1 < len(ptsL) and ptsL[loL + 1].follower_payoff <= mu_branch:
                    loL += 1
                hiL = min(loL + 1, len(ptsL) - 1)
                vL, vR = ptsL[loL], ptsL[hiL]
                muL, muR = vL.follower_payoff, vR.follower_payoff
                aF_L = vL.origin.aF if vL.origin and vL.origin.aF is not None else Action.STAY
                aF_R = vR.origin.aF if vR.origin and vR.origin.aF is not None else aF_L
                # mixing weight along the segment
                if muR == muL or aF_L == aF_R:
                    mix = {aF_L: 1.0}
                    used = [(aF_L, muL, vL.origin.s_prime if vL.origin else None,
                             (vL.origin.r1_total, vL.origin.r2_total) if vL.origin else (Fraction(0,1), Fraction(0,1)))]
                    return mix, used
                alphaF = float((mu_branch - muL) / (muR - muL))
                alphaF = max(0.0, min(1.0, alphaF))
                mix = {aF_L: 1.0 - alphaF, aF_R: alphaF}
                used = [
                    (aF_L, muL, vL.origin.s_prime if vL.origin else None,
                     (vL.origin.r1_total, vL.origin.r2_total) if vL.origin else (Fraction(0,1), Fraction(0,1))),
                    (aF_R, muR, vR.origin.s_prime if vR.origin else None,
                     (vR.origin.r1_total, vR.origin.r2_total) if vR.origin else (Fraction(0,1), Fraction(0,1)))
                ]
                return mix, used

            # Apply follower mixing for each leader branch with positive probability
            for (aL_branch, pL) in leader_mix.items():
                if pL <= 0:
                    continue
                mu_branch = mu0 if aL_branch == aL0 else mu1
                fe_branch = fe0 if aL_branch == aL0 else fe1
                f_mix, used_edges = follower_mix_for_branch(aL_branch, mu_branch, fe_branch)

                s_after_leader: StateKey = (self.mdp.apply_action(L, aL_branch), F)
                follower_policy[s_after_leader] = f_mix

                # Recurse into continuations for each used edge (compute μ⁺ via affine inverse)
                for (aF_used, mu_parent_edge, s_prime, (r1_tot, r2_tot)) in used_edges:
                    if s_prime is None:
                        continue
                    mu_child = (mu_parent_edge - r2_tot) / alpha if alpha != 0 else mu_parent_edge
                    dfs(s_prime, mu_child)

        dfs(start_state)
        return leader_policy, follower_policy


class TwoMoveEPFLevelsFollowerFirst(TwoMoveEPFLevels):
    """Follower-first variant: follower acts then leader within each stage.

    Follower node logic (per stage):
      1) For each follower action aF, and each leader response aL, affine-map child s' to leader node.
      2) Take leader-node UCE across those mapped curves to get one EPF per aF.
      3) Compute IC threshold τ = max over aF of domain_min(leader-node EPF).
      4) Truncate each leader-node EPF at τ (with interpolation).
      5) Follower node UCE across the truncated per-aF EPFs.
    """

    # Provenance data structures to retain leader-node EPFs per follower action
    @dataclass
    class LeaderEdgeRecord:
        aL: Action
        s_prime: StateKey
        r1_total: Fraction
        r2_total: Fraction
        curve_pre: EPF
        curve_trunc: EPF

    @dataclass
    class LeaderNodeRecord:
        aF: Optional[Action]
        env_pre: EPF
        env_trunc: EPF
        min_domain: Optional[Fraction]
        components: List['TwoMoveEPFLevelsFollowerFirst.LeaderEdgeRecord']

    @dataclass
    class FollowerFirstStateRecord:
        tau: Optional[Fraction]
        per_follower: List['TwoMoveEPFLevelsFollowerFirst.LeaderNodeRecord']
        follower_env: EPF

    def __init__(self, mdp: ForestCollectionMDP, gamma: float, gamma_max_den: int = 10**6):
        super().__init__(mdp, gamma, gamma_max_den)
        self.node_records_levels: List[Dict[StateKey, TwoMoveEPFLevelsFollowerFirst.FollowerFirstStateRecord]] = []

    def _backup_state_level(self,
                            s: StateKey,
                            alpha: Fraction,
                            U_prev: Optional[Dict[StateKey, EPF]],
                            out_records: Optional[Dict[StateKey, 'TwoMoveEPFLevelsFollowerFirst.FollowerFirstStateRecord']] = None
                            ) -> EPF:
        (L, F) = s
        aFs = self.mdp.get_valid_actions(F)
        per_follower_records: List[TwoMoveEPFLevelsFollowerFirst.LeaderNodeRecord] = []
        per_follower_min_domains: List[Fraction] = []
        leader_envs_pre: List[EPF] = []

        for aF in aFs:
            F2, r2_F2, r1_F2 = self._follower_step(F, aF)
            aLs = self.mdp.get_valid_actions(L)

            # Affine-map each (aF, aL) continuation to leader node
            child_curves_for_aF: List[EPF] = []
            child_records: List[TwoMoveEPFLevelsFollowerFirst.LeaderEdgeRecord] = []
            for aL in aLs:
                L2, r1_L2, r2_L2 = self._leader_step(L, aL)
                s_prime = (L2, F2)
                cont = EPF.singleton(0.0, 0.0) if (alpha == 0 or U_prev is None) else U_prev[s_prime]
                r1_total = r1_F2 + r1_L2
                r2_total = r2_F2 + r2_L2
                curve = EPF.transform_with(alpha, r1_total, r2_total, cont)
                child_curves_for_aF.append(curve)
                child_records.append(TwoMoveEPFLevelsFollowerFirst.LeaderEdgeRecord(
                    aL=aL,
                    s_prime=s_prime,
                    r1_total=r1_total,
                    r2_total=r2_total,
                    curve_pre=curve.copy(),
                    curve_trunc=curve.copy(),
                ))

            # Leader UCE across leader responses (post-affine)
            merged = []
            for c in child_curves_for_aF:
                merged.extend(c.points)
            leader_env_pre = EPF(merged).upper_concave_envelope()
            leader_envs_pre.append(leader_env_pre)
            if leader_env_pre.points:
                per_follower_min_domains.append(leader_env_pre.domain_min())
            per_follower_records.append(TwoMoveEPFLevelsFollowerFirst.LeaderNodeRecord(
                aF=aF,
                env_pre=leader_env_pre.copy(),
                env_trunc=leader_env_pre.copy(),
                min_domain=leader_env_pre.domain_min() if leader_env_pre.points else None,
                components=child_records,
            ))

        # τ at follower node
        tau = max(per_follower_min_domains) if per_follower_min_domains else None

        # Optionally compute per-branch truncations for provenance, but compute follower envelope first
        leader_envs_trunc: List[EPF] = []
        if tau is not None:
            for i, node in enumerate(per_follower_records):
                env_tr = node.env_pre.left_truncate(tau)
                leader_envs_trunc.append(env_tr)
                comps_tr: List[TwoMoveEPFLevelsFollowerFirst.LeaderEdgeRecord] = []
                for comp in node.components:
                    comps_tr.append(TwoMoveEPFLevelsFollowerFirst.LeaderEdgeRecord(
                        aL=comp.aL,
                        s_prime=comp.s_prime,
                        r1_total=comp.r1_total,
                        r2_total=comp.r2_total,
                        curve_pre=comp.curve_pre.copy(),
                        curve_trunc=comp.curve_pre.left_truncate(tau),
                    ))
                per_follower_records[i] = TwoMoveEPFLevelsFollowerFirst.LeaderNodeRecord(
                    aF=node.aF,
                    env_pre=node.env_pre,
                    env_trunc=env_tr,
                    min_domain=node.min_domain,
                    components=comps_tr,
                )
        else:
            leader_envs_trunc = [node.env_pre.copy() for node in per_follower_records]

        # Follower node envelope: take UCE across per-follower leader-node envelopes, then truncate once at τ
        merged_pre = []
        for node in per_follower_records:
            merged_pre.extend(node.env_pre.points)
        follower_env_pre = EPF(merged_pre).upper_concave_envelope()
        follower_env = follower_env_pre.left_truncate(tau) if tau is not None else follower_env_pre

        if out_records is not None:
            out_records[s] = TwoMoveEPFLevelsFollowerFirst.FollowerFirstStateRecord(
                tau=tau,
                per_follower=per_follower_records,
                follower_env=follower_env.copy(),
            )
        return follower_env

    # Override level builders to retain provenance per level
    def build_level1(self) -> Dict[StateKey, EPF]:
        U1: Dict[StateKey, EPF] = {}
        recs: Dict[StateKey, TwoMoveEPFLevelsFollowerFirst.FollowerFirstStateRecord] = {}
        for s in self.states:
            U1[s] = self._backup_state_level(s, alpha=Fraction(0, 1), U_prev=None, out_records=recs)
        self.levels = [U1]
        self.node_records_levels = [recs]
        return U1

    def build_next_level(self) -> Dict[StateKey, EPF]:
        assert self.levels, "Call build_level1() first."
        alpha: Fraction = self.gamma
        U_prev = self.levels[-1]
        U_k: Dict[StateKey, EPF] = {}
        recs: Dict[StateKey, TwoMoveEPFLevelsFollowerFirst.FollowerFirstStateRecord] = {}
        for s in self.states:
            U_k[s] = self._backup_state_level(s, alpha=alpha, U_prev=U_prev, out_records=recs)
        self.levels.append(U_k)
        self.node_records_levels.append(recs)
        return U_k

    # Policy extraction for follower-first using stored leader-node EPFs (with fallback)
    def extract_policy(self,
                       start_state: Optional[StateKey] = None,
                       objective: str = "leader_max") -> Tuple[
                           Dict[StateKey, Dict[Action, float]],
                           Dict[StateKey, Dict[Action, float]]
                       ]:
        assert self.levels, "Run solve() first."
        Ustar = self.levels[-1]
        records = self.node_records_levels[-1] if self.node_records_levels else None
        if start_state is None:
            start_state = (tuple(self.mdp.leader_start), tuple(self.mdp.follower_start))

        follower_policy: Dict[StateKey, Dict[Action, float]] = {}
        leader_after_follower: Dict[StateKey, Dict[Action, float]] = {}

        def select_target_mu(epf: EPF) -> Fraction:
            if not epf.points:
                return Fraction(0, 1)
            p = max(epf.points, key=lambda q: q.leader_payoff)
            return p.follower_payoff

        processed: Dict[StateKey, Fraction] = {}
        alpha: Fraction = self.gamma

        def dfs(s: StateKey, mu_goal: Optional[Fraction] = None):
            if s in processed:
                return
            epf_state = records[s].follower_env if (records is not None and s in records) else Ustar[s]
            if mu_goal is None:
                mu_goal = select_target_mu(epf_state)
            processed[s] = mu_goal

            (L, F) = s

            # Prefer using cached leader-node EPFs if available
            if records is not None and s in records:
                rec_state = records[s]
                ptsFE = rec_state.follower_env.points
                if not ptsFE:
                    return
                mu_goal = min(max(mu_goal, ptsFE[0].follower_payoff), ptsFE[-1].follower_payoff)

                # Follower layer: segment on follower envelope at mu_goal
                loF = 0
                while loF + 1 < len(ptsFE) and ptsFE[loF + 1].follower_payoff <= mu_goal:
                    loF += 1
                hiF = min(loF + 1, len(ptsFE) - 1)
                vF0, vF1 = ptsFE[loF], ptsFE[hiF]
                muF0, muF1 = vF0.follower_payoff, vF1.follower_payoff
                aF0 = vF0.origin.aF if vF0.origin and vF0.origin.aF is not None else Action.STAY
                aF1 = vF1.origin.aF if vF1.origin and vF1.origin.aF is not None else aF0

                follower_mix: Dict[Action, float] = {}
                branches: List[Tuple[Action, Fraction]] = []
                if muF1 == muF0 or aF0 == aF1:
                    follower_mix[aF0] = 1.0
                    branches.append((aF0, mu_goal))
                else:
                    thetaF = float((mu_goal - muF0) / (muF1 - muF0))
                    thetaF = max(0.0, min(1.0, thetaF))
                    follower_mix[aF0] = 1.0 - thetaF
                    follower_mix[aF1] = thetaF
                    branches.append((aF0, muF0))
                    branches.append((aF1, muF1))
                follower_policy[s] = follower_mix

                # Helper to get node for a follower action
                def node_for_aF(aF: Action):
                    for node in rec_state.per_follower:
                        if node.aF == aF:
                            return node
                    return None

                # Leader layer within each follower branch and recursion
                for aF_branch, mu_branch in branches:
                    node_star = node_for_aF(aF_branch)
                    if node_star is None:
                        continue
                    env_star = node_star.env_trunc
                    ptsL = env_star.points
                    if not ptsL:
                        continue
                    lo = 0
                    while lo + 1 < len(ptsL) and ptsL[lo + 1].follower_payoff <= mu_branch:
                        lo += 1
                    hi = min(lo + 1, len(ptsL) - 1)
                    v0, v1 = ptsL[lo], ptsL[hi]
                    mu0, mu1 = v0.follower_payoff, v1.follower_payoff

                    def argmax_leader_for(mu_x: Fraction):
                        best = None
                        best_val = None
                        for comp in node_star.components:
                            y = comp.curve_trunc.evaluate(mu_x)
                            if best_val is None or y > best_val:
                                best_val = y
                                best = comp
                        return best

                    comp0 = argmax_leader_for(mu0)
                    comp1 = argmax_leader_for(mu1)

                    leader_mix: Dict[Action, float] = {}
                    if mu1 == mu0 or (comp0 and comp1 and comp0.aL == comp1.aL):
                        leader_mix[comp0.aL] = 1.0
                    else:
                        theta = float((mu_branch - mu0) / (mu1 - mu0))
                        theta = max(0.0, min(1.0, theta))
                        leader_mix[comp0.aL] = 1.0 - theta
                        leader_mix[comp1.aL] = theta

                    s_after_follower: StateKey = (L, self.mdp.apply_action(F, aF_branch))
                    leader_after_follower[s_after_follower] = leader_mix

                    for aL_used, prob in leader_mix.items():
                        if prob <= 0:
                            continue
                        comp = comp0 if aL_used == comp0.aL else comp1
                        mu_parent = mu0 if aL_used == comp0.aL else mu1
                        mu_child = (mu_parent - comp.r2_total) / alpha if alpha != 0 else mu_parent
                        dfs(comp.s_prime, mu_child)
                return

            # Fallback: reconstruct per-aF envelopes when provenance absent
            aFs = self.mdp.get_valid_actions(F)
            per_follower_envs: List[Tuple[Action, EPF, List[Tuple[Action, EPF, StateKey, Tuple[Fraction, Fraction]]]]] = []
            # records per aF: (aF, leader_env, [(aL, curve_mapped, s_prime, (r1_tot,r2_tot))...])

            for aF in aFs:
                F2, r2_F2, r1_F2 = self._follower_step(F, aF)
                aLs = self.mdp.get_valid_actions(L)
                child_curves = []
                for aL in aLs:
                    L2, r1_L2, r2_L2 = self._leader_step(L, aL)
                    s_prime = (L2, F2)
                    cont = Ustar[s_prime]
                    r1_tot = r1_F2 + r1_L2
                    r2_tot = r2_F2 + r2_L2
                    curve = EPF.transform_with(alpha, r1_tot, r2_tot, cont,
                                                origin=Origin(aF=aF, aL=aL, s_prime=s_prime,
                                                              r1_total=r1_tot, r2_total=r2_tot))
                    child_curves.append((aL, curve, s_prime, (r1_tot, r2_tot)))
                merged = []
                for (_aL, curve, _sp, _imm) in child_curves:
                    merged.extend(curve.points)
                leader_env = EPF(merged).upper_concave_envelope()
                per_follower_envs.append((aF, leader_env, child_curves))

            # τ from leader-node min domains across aF
            min_domains: List[Fraction] = [env.domain_min() for (_aF, env, _recs) in per_follower_envs if env.points]
            tau = max(min_domains) if min_domains else None
            # Truncate per-aF envs and their child edges
            per_follower_envs_trunc: List[Tuple[Action, EPF, List[Tuple[Action, EPF, EPF, StateKey, Tuple[Fraction, Fraction]]]]] = []
            for (aF, env, recs) in per_follower_envs:
                env_t = env.left_truncate(tau) if tau is not None else env
                recs_t = []
                for (aL, curve, s_prime, immed) in recs:
                    recs_t.append((aL, curve, curve.left_truncate(tau) if tau is not None else curve, s_prime, immed))
                per_follower_envs_trunc.append((aF, env_t, recs_t))

            # Follower-node envelope
            merged = []
            for (_aF, env, _recs) in per_follower_envs_trunc:
                merged.extend(env.points)
            follower_env_all = EPF(merged).upper_concave_envelope()

            # Follower layer: segment and mixing across up to two follower actions
            pts = follower_env_all.points
            if not pts:
                return
            mu_goal = min(max(mu_goal, pts[0].follower_payoff), pts[-1].follower_payoff)
            loF = 0
            while loF + 1 < len(pts) and pts[loF + 1].follower_payoff <= mu_goal:
                loF += 1
            hiF = min(loF + 1, len(pts) - 1)
            vF0, vF1 = pts[loF], pts[hiF]
            muF0, muF1 = vF0.follower_payoff, vF1.follower_payoff
            aF0 = vF0.origin.aF if vF0.origin and vF0.origin.aF is not None else Action.STAY
            aF1 = vF1.origin.aF if vF1.origin and vF1.origin.aF is not None else aF0

            follower_mix: Dict[Action, float] = {}
            branches: List[Tuple[Action, Fraction]] = []
            if muF1 == muF0 or aF0 == aF1:
                follower_mix[aF0] = 1.0
                branches.append((aF0, mu_goal))
            else:
                thetaF = float((mu_goal - muF0) / (muF1 - muF0))
                thetaF = max(0.0, min(1.0, thetaF))
                follower_mix[aF0] = 1.0 - thetaF
                follower_mix[aF1] = thetaF
                branches.append((aF0, muF0))
                branches.append((aF1, muF1))
            follower_policy[s] = follower_mix

            # Map aF to its env+recs
            aF_to_env: Dict[Action, Tuple[EPF, List[Tuple[Action, EPF, EPF, StateKey, Tuple[Fraction, Fraction]]]]] = {}
            for (aF, env_t, recs_t) in per_follower_envs_trunc:
                aF_to_env[aF] = (env_t, recs_t)

            # For each branch, leader mixing on leader-node envelope and recurse
            for (aF_branch, mu_branch) in branches:
                env_star, recs_star = aF_to_env[aF_branch]
                ptsL = env_star.points
                if not ptsL:
                    continue
                lo = 0
                while lo + 1 < len(ptsL) and ptsL[lo + 1].follower_payoff <= mu_branch:
                    lo += 1
                hi = min(lo + 1, len(ptsL) - 1)
                v0, v1 = ptsL[lo], ptsL[hi]
                mu0, mu1 = v0.follower_payoff, v1.follower_payoff

                def argmax_leader_for(mu_x: Fraction):
                    best = None
                    best_val = None
                    for (aL, curve_pre, curve_trunc, s_prime, immed) in recs_star:
                        y = curve_trunc.evaluate(mu_x)
                        if best_val is None or y > best_val:
                            best_val = y
                            best = (aL, s_prime, immed)
                    return best

                aL0, s0_prime, imm0 = argmax_leader_for(mu0)
                aL1, s1_prime, imm1 = argmax_leader_for(mu1)

                leader_mix: Dict[Action, float] = {}
                if mu1 == mu0 or aL0 == aL1:
                    leader_mix[aL0] = 1.0
                else:
                    theta = float((mu_branch - mu0) / (mu1 - mu0))
                    theta = max(0.0, min(1.0, theta))
                    leader_mix[aL0] = 1.0 - theta
                    leader_mix[aL1] = theta

                s_after_follower: StateKey = (L, self.mdp.apply_action(F, aF_branch))
                leader_after_follower[s_after_follower] = leader_mix

                for aL_used, prob in leader_mix.items():
                    if prob <= 0:
                        continue
                    if aL_used == aL0:
                        (r1_tot, r2_tot) = imm0
                        mu_parent = mu0
                        s_prime = s0_prime
                    else:
                        (r1_tot, r2_tot) = imm1
                        mu_parent = mu1
                        s_prime = s1_prime
                    mu_child = (mu_parent - r2_tot) / alpha if alpha != 0 else mu_parent
                    dfs(s_prime, mu_child)

        dfs(start_state)
        return follower_policy, leader_after_follower
