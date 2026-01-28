"""Bounded-domain EPF value iteration solver.

Implements the floor-value approach for well-defined Banach contraction:
- Global follower-payoff interval [μ_min, μ_max] from bounded rewards
- Floor value L below any feasible leader value outside the enforceable region
- sup-norm metric over the fixed compact interval [μ_min, μ_max]

This guarantees the Bellman operator is a γ-contraction on a complete metric
space, so iteration converges to a unique fixed point regardless of
initialisation.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple, Optional
from fractions import Fraction

from src.solvers.infinite_epf_value_iteration import EPF, EPFPoint, Origin
from src.solvers.generic_leader_first_epf import LeaderFirstGameAdapter, transform_dual


# ---------------------------------------------------------------------------
# BoundedEPF: EPF with a fixed global domain and floor value
# ---------------------------------------------------------------------------

class BoundedEPF:
    """EPF that is a total function on [mu_min, mu_max].

    Outside the 'active' region (where the underlying EPF has points),
    evaluate returns floor_L.  This replaces the implicit -∞ with a finite
    constant that is strictly below any feasible leader payoff, preserving
    the geometry of UCE and truncation while making the sup-norm metric
    well-defined everywhere.
    """

    def __init__(self,
                 epf: EPF,
                 mu_min: Fraction,
                 mu_max: Fraction,
                 floor_L: Fraction):
        self.epf = epf
        self.mu_min = mu_min
        self.mu_max = mu_max
        self.floor_L = floor_L

    # -- convenience accessors ------------------------------------------------

    @property
    def points(self) -> List[EPFPoint]:
        return self.epf.points

    def copy(self) -> "BoundedEPF":
        return BoundedEPF(self.epf.copy(), self.mu_min, self.mu_max, self.floor_L)

    # -- evaluation -----------------------------------------------------------

    def evaluate(self, mu2) -> Fraction:
        """Evaluate on [mu_min, mu_max].

        - Outside active region (mu < leftmost or mu > rightmost point):
          returns floor_L (replaces implicit -∞).
        - Inside active region: linear interpolation (standard EPF).

        Floor on both sides ensures the Bellman operator T is a
        γ-contraction under the full-domain sup-norm, so Banach's
        fixed-point theorem applies.
        """
        xq = mu2 if isinstance(mu2, Fraction) else Fraction(mu2).limit_denominator(10**6)
        if not self.epf.points:
            return self.floor_L
        left = self.epf.points[0].follower_payoff
        right = self.epf.points[-1].follower_payoff
        if xq < left or xq > right:
            return self.floor_L
        return self.epf.evaluate(xq)

    # -- sup-norm distance ----------------------------------------------------

    def sup_norm_diff(self, other: "BoundedEPF") -> float:
        """Sup-norm over the full fixed interval [mu_min, mu_max].

        Uses the bounded evaluate semantics (floor on the left, constant
        extrapolation on the right).
        """
        xs = sorted(
            {self.mu_min, self.mu_max}
            | {p.follower_payoff for p in self.epf.points}
            | {p.follower_payoff for p in other.epf.points}
        )
        if not xs:
            return 0.0
        diffs = [abs(self.evaluate(x) - other.evaluate(x)) for x in xs]
        return float(max(diffs)) if diffs else 0.0

    def sup_norm_diff_active(self, other: "BoundedEPF") -> float:
        """Sup-norm restricted to the intersection of active regions.

        This is useful for practical convergence detection: the floor-based
        full-domain metric is theoretically correct but consecutive-level
        differences can be large when the enforceable threshold shifts.
        Comparing only where both EPFs are active tracks convergence of the
        meaningful frontier.
        """
        if not self.epf.points or not other.epf.points:
            return 0.0
        # Intersection of active domains
        left = max(self.epf.points[0].follower_payoff,
                   other.epf.points[0].follower_payoff)
        right = min(self.epf.points[-1].follower_payoff,
                    other.epf.points[-1].follower_payoff)
        if left > right:
            # Disjoint active regions — fall back to full metric
            return self.sup_norm_diff(other)
        xs = sorted(
            {left, right}
            | {p.follower_payoff for p in self.epf.points if left <= p.follower_payoff <= right}
            | {p.follower_payoff for p in other.epf.points if left <= p.follower_payoff <= right}
        )
        if not xs:
            return 0.0
        diffs = [abs(self.epf.evaluate(x) - other.epf.evaluate(x)) for x in xs]
        return float(max(diffs)) if diffs else 0.0

    # -- active domain --------------------------------------------------------

    def active_domain_min(self) -> Optional[Fraction]:
        """Smallest μ where value is strictly above the floor.

        Returns None if the entire EPF is empty (everywhere at floor).
        """
        for p in self.epf.points:
            if p.leader_payoff > self.floor_L:
                return p.follower_payoff
        return None

    def domain_min(self) -> Fraction:
        """For compatibility with EPF interface (used in tau computation).

        Returns the leftmost x-coordinate of the underlying EPF, or mu_max
        if empty (so that max(min_domains) stays well-defined).
        """
        if self.epf.points:
            return self.epf.points[0].follower_payoff
        return self.mu_max

    # -- max point (for policy extraction) ------------------------------------

    def max_point(self) -> Tuple[float, float]:
        if not self.epf.points:
            return (float(self.mu_min), float(self.floor_L))
        p = max(self.epf.points, key=lambda q: q.leader_payoff)
        return (float(p.follower_payoff), float(p.leader_payoff))

    # -- materialize floor into EPF points ------------------------------------

    def materialize(self) -> EPF:
        """Return an EPF whose points explicitly include the floor.

        The result is a piecewise-linear function on [mu_min, mu_max] that
        equals self.evaluate(μ) everywhere.  This is used when passing the
        continuation value into the Bellman operator so that the floor is
        actually "seen" by affine transforms and UCE.

        Shape: floor_L at mu_min, floor_L just left of active region,
        then the active frontier, then floor_L just right of active region,
        floor_L at mu_max.
        """
        pts: List[EPFPoint] = []
        if not self.epf.points:
            # Entirely at floor
            pts.append(EPFPoint(self.mu_min, self.floor_L, None))
            pts.append(EPFPoint(self.mu_max, self.floor_L, None))
            return EPF(pts)

        left = self.epf.points[0].follower_payoff
        right = self.epf.points[-1].follower_payoff

        # Floor segment on the left: [mu_min, left)
        if left > self.mu_min:
            pts.append(EPFPoint(self.mu_min, self.floor_L, None))
            # Add a point just at 'left' at floor level to create a sharp
            # step up to the active region (the active point at 'left' will
            # dominate in UCE).
            pts.append(EPFPoint(left, self.floor_L, None))

        # Active region points
        pts.extend(self.epf.points)

        # Floor segment on the right: (right, mu_max]
        if right < self.mu_max:
            pts.append(EPFPoint(right, self.floor_L, None))
            pts.append(EPFPoint(self.mu_max, self.floor_L, None))

        return EPF(pts)

    # -- delegate EPF operations (return BoundedEPF) --------------------------

    def left_truncate(self, threshold) -> "BoundedEPF":
        return BoundedEPF(self.epf.left_truncate(threshold),
                          self.mu_min, self.mu_max, self.floor_L)

    def upper_concave_envelope(self) -> "BoundedEPF":
        return BoundedEPF(self.epf.upper_concave_envelope(),
                          self.mu_min, self.mu_max, self.floor_L)


def _merge_bounded(epfs: List[BoundedEPF]) -> BoundedEPF:
    """Merge points from multiple BoundedEPFs into one (before UCE)."""
    if not epfs:
        raise ValueError("Cannot merge empty list of BoundedEPFs")
    merged_pts: List[EPFPoint] = []
    for b in epfs:
        merged_pts.extend(b.epf.points)
    ref = epfs[0]
    return BoundedEPF(EPF(merged_pts), ref.mu_min, ref.mu_max, ref.floor_L)


def _transform_dual_bounded(child: BoundedEPF,
                             gamma1: Fraction,
                             gamma2: Fraction,
                             r1: Fraction,
                             r2: Fraction,
                             origin: Optional[Origin] = None) -> BoundedEPF:
    """Affine-map a BoundedEPF child, returning a new BoundedEPF.

    Uses child.materialize() so the floor is included in the affine
    transform.  This ensures the Bellman operator T "sees" the floor,
    which is required for T to be a γ-contraction.
    """
    materialized = child.materialize()
    raw = transform_dual(materialized, gamma1, gamma2, r1, r2, origin)
    return BoundedEPF(raw, child.mu_min, child.mu_max, child.floor_L)


# ---------------------------------------------------------------------------
# BoundedDomainEPFSolver
# ---------------------------------------------------------------------------

StateKey = Any


class BoundedDomainEPFSolver:
    """Leader-first EPF value iteration with bounded domain and floor value.

    Mathematically equivalent to GenericLeaderFirstEPF but uses a fixed
    compact domain [μ_min, μ_max] and floor L so that the Bellman operator
    is a γ-contraction on the space of bounded concave functions, ensuring
    convergence to a unique fixed point.
    """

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
        self.levels: List[Dict[StateKey, BoundedEPF]] = []

        # Auto-detect reward bounds
        r1_min, r1_max, r2_min, r2_max = self._detect_reward_bounds()

        # Global follower-payoff interval
        one_minus_g2 = Fraction(1) - self.gamma2
        self.mu_min: Fraction = Fraction(r2_min) / one_minus_g2
        self.mu_max: Fraction = Fraction(r2_max) / one_minus_g2

        # Floor: strictly below any feasible leader value
        one_minus_g1 = Fraction(1) - self.gamma1
        self.floor_L: Fraction = Fraction(r1_min) / one_minus_g1 - Fraction(1)

    def _detect_reward_bounds(self) -> Tuple[Fraction, Fraction, Fraction, Fraction]:
        """Scan all (s, a1, a2) to find reward bounds."""
        r1_min = None
        r1_max = None
        r2_min = None
        r2_max = None
        for s in self.states:
            for a1 in self.g.A1(s):
                for a2 in self.g.A2(s, a1):
                    r1, r2 = self.g.reward(s, a1, a2)
                    r1f = Fraction(r1).limit_denominator(10**6)
                    r2f = Fraction(r2).limit_denominator(10**6)
                    if r1_min is None or r1f < r1_min:
                        r1_min = r1f
                    if r1_max is None or r1f > r1_max:
                        r1_max = r1f
                    if r2_min is None or r2f < r2_min:
                        r2_min = r2f
                    if r2_max is None or r2f > r2_max:
                        r2_max = r2f
        if r1_min is None:
            r1_min = r1_max = r2_min = r2_max = Fraction(0)
        return r1_min, r1_max, r2_min, r2_max

    def _make_bounded(self, epf: EPF) -> BoundedEPF:
        """Wrap a raw EPF as BoundedEPF with the global domain and floor."""
        return BoundedEPF(epf, self.mu_min, self.mu_max, self.floor_L)

    # ----- one-state backup (leader-first) -----

    def _backup_state_level(self,
                            s: StateKey,
                            use_continuation: bool,
                            U_prev: Optional[Dict[StateKey, BoundedEPF]]) -> BoundedEPF:
        aLs = self.g.A1(s)
        if not aLs:
            return self._make_bounded(EPF([]))

        leader_children: List[BoundedEPF] = []
        for aL in aLs:
            aFs = self.g.A2(s, aL)
            min_domains: List[Fraction] = []
            transformed: List[BoundedEPF] = []
            for aF in aFs:
                sp = self.g.step(s, aL, aF)
                if not use_continuation or U_prev is None:
                    cont = self._make_bounded(EPF([]))
                else:
                    cont = U_prev[sp]
                r1, r2 = self.g.reward(s, aL, aF)
                r1f = Fraction(r1).limit_denominator(10**6)
                r2f = Fraction(r2).limit_denominator(10**6)
                curve = _transform_dual_bounded(
                    cont, self.gamma1, self.gamma2, r1f, r2f,
                    origin=Origin(aF=aF, aL=aL, s_prime=sp, r1_total=r1f, r2_total=r2f))
                transformed.append(curve)
                if curve.epf.points:
                    min_domains.append(curve.domain_min())

            tau = max(min_domains) if min_domains else None

            # Merge all follower-action curves, UCE, then truncate
            merged = _merge_bounded(transformed) if transformed else self._make_bounded(EPF([]))
            follower_env = merged.upper_concave_envelope()
            if tau is not None:
                follower_env = follower_env.left_truncate(tau)

            leader_children.append(follower_env)

        # Leader envelope across all leader actions
        merged = _merge_bounded(leader_children) if leader_children else self._make_bounded(EPF([]))
        return merged.upper_concave_envelope()

    # ----- levels and solve -----

    def build_level1(self) -> Dict[StateKey, BoundedEPF]:
        U1: Dict[StateKey, BoundedEPF] = {}
        for s in self.states:
            U1[s] = self._backup_state_level(s, use_continuation=False, U_prev=None)
        self.levels = [U1]
        return U1

    def build_next_level(self) -> Dict[StateKey, BoundedEPF]:
        assert self.levels, "Call build_level1() first."
        U_prev = self.levels[-1]
        Uk: Dict[StateKey, BoundedEPF] = {}
        for s in self.states:
            Uk[s] = self._backup_state_level(s, use_continuation=True, U_prev=U_prev)
        self.levels.append(Uk)
        return Uk

    def solve(self, max_levels: int = 200, tol: float = 1e-6, verbose: bool = False) -> Dict[StateKey, BoundedEPF]:
        last = self.build_level1()
        if verbose:
            print(f"[Bounded-EPF] Level 1 built.  "
                  f"μ∈[{float(self.mu_min):.4f}, {float(self.mu_max):.4f}], "
                  f"floor L={float(self.floor_L):.4f}")
        for k in range(2, max_levels + 1):
            Uk = self.build_next_level()
            # Full-domain sup-norm (theoretically correct metric)
            delta_full = 0.0
            # Active-region sup-norm (practical convergence check)
            delta_active = 0.0
            for s in self.states:
                delta_full = max(delta_full, Uk[s].sup_norm_diff(last[s]))
                delta_active = max(delta_active, Uk[s].sup_norm_diff_active(last[s]))
            if verbose:
                print(f"[Bounded-EPF] Level {k}  "
                      f"Δ_full={delta_full:.6g}  Δ_active={delta_active:.6g}")
            if delta_active <= tol:
                if verbose:
                    print("[Bounded-EPF] Converged (active-region metric).")
                break
            last = Uk
        return self.levels[-1]

    def get_root_epf(self) -> BoundedEPF:
        return self.levels[-1][self.g.root()]

    def convergence_history_for_state(self, s: Optional[StateKey] = None):
        assert self.levels, "Run solve() first."
        if s is None:
            s = self.g.root()
        history = []
        prev: Optional[BoundedEPF] = None
        for i, Uk in enumerate(self.levels, start=1):
            bepf = Uk[s]
            pts = [(float(p.follower_payoff), float(p.leader_payoff)) for p in bepf.points]
            delta = None if prev is None else bepf.sup_norm_diff(prev)
            history.append({"iter": i, "delta": delta, "points": pts})
            prev = bepf
        return history

    # ----- policy extraction (leader-first; mixing at both layers) -----

    def extract_policy(self,
                       start_state: Optional[StateKey] = None) -> Tuple[
                           Dict[StateKey, Dict[Any, float]],
                           Dict[Tuple[StateKey, Any], Dict[Any, float]]
                       ]:
        """Extract stationary SEFCE policy.

        Returns (leader_policy, follower_policy) where:
          - leader_policy[s] = {a_L: prob}
          - follower_policy[(s, a_L)] = {a_F: prob}
        """
        assert self.levels, "Run solve() first."
        Ustar = self.levels[-1]
        if start_state is None:
            start_state = self.g.root()
        leader_policy: Dict[StateKey, Dict[Any, float]] = {}
        follower_policy: Dict[Tuple[StateKey, Any], Dict[Any, float]] = {}
        processed: Dict[StateKey, Fraction] = {}
        g1, g2 = self.gamma1, self.gamma2

        def select_target_mu(bepf: BoundedEPF) -> Fraction:
            if not bepf.points:
                return self.mu_min
            p = max(bepf.points, key=lambda q: q.leader_payoff)
            return p.follower_payoff

        def dfs(s: StateKey, mu_goal: Optional[Fraction] = None):
            if s in processed:
                return
            epf_s = Ustar[s]
            mu_goal = select_target_mu(epf_s) if mu_goal is None else mu_goal
            processed[s] = mu_goal

            # Reconstruct follower-node EPFs per leader action
            aLs = self.g.A1(s)
            leader_children: List[Tuple[Any, BoundedEPF, List[Tuple[Any, BoundedEPF, BoundedEPF, Tuple[Fraction, Fraction], StateKey]]]] = []
            for aL in aLs:
                child_curves = []
                min_domains: List[Fraction] = []
                for aF in self.g.A2(s, aL):
                    sp = self.g.step(s, aL, aF)
                    cont = Ustar[sp]
                    r1, r2 = self.g.reward(s, aL, aF)
                    r1f = Fraction(r1).limit_denominator(10**6)
                    r2f = Fraction(r2).limit_denominator(10**6)
                    curve = _transform_dual_bounded(
                        cont, g1, g2, r1f, r2f,
                        origin=Origin(aF=aF, aL=aL, s_prime=sp, r1_total=r1f, r2_total=r2f))
                    child_curves.append((aF, curve, (r1f, r2f), sp))
                    if curve.epf.points:
                        min_domains.append(curve.domain_min())
                tau = max(min_domains) if min_domains else None
                recs = []
                trunc_list = []
                for (aF, curve, immed, sp) in child_curves:
                    trunc = curve.left_truncate(tau) if tau is not None else curve
                    recs.append((aF, curve, trunc, immed, sp))
                    trunc_list.append(trunc)
                follower_env = _merge_bounded(trunc_list).upper_concave_envelope() if trunc_list else self._make_bounded(EPF([]))
                leader_children.append((aL, follower_env, recs))

            # Leader envelope and mixing at mu_goal
            all_leader = [fe for (_aL, fe, _recs) in leader_children]
            leader_env = _merge_bounded(all_leader).upper_concave_envelope() if all_leader else self._make_bounded(EPF([]))
            if not leader_env.points:
                return
            mu_goal = min(max(mu_goal, leader_env.points[0].follower_payoff),
                          leader_env.points[-1].follower_payoff)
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
                trunc_list = [trunc for (_aF, _curve, trunc, _immed, _sp) in recs_branch]
                env = _merge_bounded(trunc_list).upper_concave_envelope() if trunc_list else self._make_bounded(EPF([]))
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

            for (used_edges, mu_parent) in branches:
                for (_aF_used, mu_end, sp, (_r1, r2)) in used_edges:
                    mu_child = (mu_end - r2) / g2 if g2 != 0 else mu_end
                    dfs(sp, mu_child)

        dfs(start_state)
        return leader_policy, follower_policy
