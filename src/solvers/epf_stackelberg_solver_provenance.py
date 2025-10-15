
from __future__ import annotations
from dataclasses import dataclass
from typing import List, Tuple, Dict, Iterable, Optional, Hashable, Any
import math

State = Hashable
Action = Hashable

# =========================
# EPF primitives
# =========================

@dataclass(frozen=True)
class EPFPoint:
    mu2: float   # follower payoff at current state (x-axis)
    v1: float    # leader payoff at current state (y-axis)

class EPF:
    """Piecewise-linear concave frontier U_s: mu2 -> v1."""
    def __init__(self, points: List[EPFPoint] | None = None):
        ps = sorted(points or [], key=lambda p: (p.mu2, p.v1))
        # Deduplicate by mu2 keeping the best v1
        compact: Dict[float, float] = {}
        for p in ps:
            compact[p.mu2] = max(compact.get(p.mu2, -float("inf")), p.v1)
        self.points: List[EPFPoint] = [EPFPoint(mu2, v1) for mu2, v1 in sorted(compact.items())]
        self.points = self.upper_concave_envelope(self.points)

    def copy(self) -> "EPF":
        return EPF([EPFPoint(p.mu2, p.v1) for p in self.points])

    @staticmethod
    def upper_concave_envelope(points: List[EPFPoint]) -> List[EPFPoint]:
        if len(points) <= 2:
            return points
        S: List[EPFPoint] = []
        for p in points:
            S.append(p)
            while len(S) >= 3:
                x1, y1 = S[-3].mu2, S[-3].v1
                x2, y2 = S[-2].mu2, S[-2].v1
                x3, y3 = S[-1].mu2, S[-1].v1
                s12 = (y2 - y1) / (x2 - x1 + 1e-18)
                s23 = (y3 - y2) / (x3 - x2 + 1e-18)
                if s12 < s23 - 1e-12:
                    S.pop(-2)
                else:
                    break
        return S

    def is_empty(self) -> bool:
        return len(self.points) == 0

    def domain(self) -> Tuple[float, float]:
        if not self.points:
            return (float("inf"), -float("inf"))
        return (self.points[0].mu2, self.points[-1].mu2)

    def min_mu2(self) -> float:
        return self.domain()[0]

    def max_mu2(self) -> float:
        return self.domain()[1]

    def eval(self, mu2: float) -> float:
        """Interpolate leader payoff at follower utility mu2; -inf if outside domain."""
        if self.is_empty():
            return -float("inf")
        lo, hi = self.domain()
        if mu2 < lo - 1e-12 or mu2 > hi + 1e-12:
            return -float("inf")
        if abs(mu2 - lo) <= 1e-12:
            return self.points[0].v1
        if abs(mu2 - hi) <= 1e-12:
            return self.points[-1].v1
        pts = self.points
        L, R = 0, len(pts) - 1
        while L + 1 < R:
            M = (L + R) // 2
            if pts[M].mu2 <= mu2:
                L = M
            else:
                R = M
        x1, y1 = pts[L].mu2, pts[L].v1
        x2, y2 = pts[R].mu2, pts[R].v1
        t = (mu2 - x1) / (x2 - x1 + 1e-18)
        return (1 - t) * y1 + t * y2

    def left_truncate(self, mu2_threshold: float) -> "EPF":
        """Keep only region mu2 >= threshold; include the boundary point by interpolation."""
        if self.is_empty():
            return EPF([])
        lo, hi = self.domain()
        if mu2_threshold <= lo + 1e-12:
            return self.copy()
        if mu2_threshold > hi + 1e-12:
            return EPF([])
        pts = self.points
        new_points: List[EPFPoint] = []
        v1_at_th = self.eval(mu2_threshold)
        new_points.append(EPFPoint(mu2_threshold, v1_at_th))
        for p in pts:
            if p.mu2 > mu2_threshold + 1e-12:
                new_points.append(p)
        return EPF(new_points)

    def prune_max_knots(self, k: int) -> "EPF":
        """Limit to at most k knots by uniform subsampling over mu2, then concave envelope."""
        if len(self.points) <= k:
            return self
        lo, hi = self.domain()
        if not (lo < hi):
            self.points = self.points[:1]
            return self
        step = (hi - lo) / (k - 1)
        new_pts = []
        for i in range(k):
            mu = lo + i * step
            v1 = self.eval(mu)
            if math.isfinite(v1):
                new_pts.append(EPFPoint(mu, v1))
        self.points = self.upper_concave_envelope(new_pts)
        return self


def epf_add_discount(child: EPF, r1: float, r2: float, gamma: float) -> EPF:
    """Map child EPF over mu2_child to current-state EPF over v2 (mu2_current)."""
    if child.is_empty():
        return EPF([])
    pts: List[EPFPoint] = []
    for p in child.points:
        v2 = (1.0 - gamma) * r2 + gamma * p.mu2
        v1 = (1.0 - gamma) * r1 + gamma * p.v1
        pts.append(EPFPoint(v2, v1))
    return EPF(pts)


# =========================
# Environment interface
# =========================

class StackelbergEnv:
    def states(self) -> Iterable[State]: ...
    def is_terminal(self, s: State) -> bool: ...
    def leader_actions(self, s: State) -> Iterable[Action]: ...
    def follower_actions(self, s: State, a1: Action) -> Iterable[Action]: ...
    def step(self, s: State, a1: Action, a2: Action) -> Tuple[State, float, float]: ...
    # returns (s', r1, r2)


# =========================
# Solver with EPFs + provenance on-demand
# =========================

class MarkovEPFSolver:
    def __init__(self, env: StackelbergEnv, gamma: float = 0.95, tol: float = 1e-5, max_iters: int = 50, max_knots: int = 64):
        assert 0 < gamma < 1
        self.env = env
        self.gamma = gamma
        self.tol = tol
        self.max_iters = max_iters
        self.max_knots = max_knots
        self.S = list(env.states())
        self.U: Dict[State, EPF] = {s: EPF([]) for s in self.S}

    # ---------- core operator pieces ----------
    def _beta_threshold(self, s: State, a1: Action, a2_star: Action) -> float:
        """Minimum continuation promise that keeps follower from deviating at (s,a1,a2*)."""
        s2_star, r1_star, r2_star = self.env.step(s, a1, a2_star)  # r1_star,r2_star unused except r2_star in formula
        max_dev = -float("inf")
        for a2_dev in self.env.follower_actions(s, a1):
            s_dev, r1_dev, r2_dev = self.env.step(s, a1, a2_dev)
            U_dev = self.U[s_dev]
            mu2_min = U_dev.min_mu2() if not U_dev.is_empty() else -float("inf")
            candidate = (1.0 - self.gamma) * r2_dev + self.gamma * mu2_min
            if candidate > max_dev:
                max_dev = candidate
        rhs = (max_dev - (1.0 - self.gamma) * r2_star) / self.gamma
        return rhs

    def _backup_branch(self, s: State, a1: Action, a2: Action) -> EPF:
        s_next, r1, r2 = self.env.step(s, a1, a2)
        child = self.U[s_next]
        beta = self._beta_threshold(s, a1, a2)
        truncated = child.left_truncate(beta)
        e = epf_add_discount(truncated, r1=r1, r2=r2, gamma=self.gamma)
        e.prune_max_knots(self.max_knots)
        return e

    def _merge(self, epfs: List[EPF]) -> EPF:
        points: List[EPFPoint] = []
        for e in epfs:
            points.extend(e.points)
        e = EPF(points)
        e.prune_max_knots(self.max_knots)
        return e

    def _distance(self, U_old: Dict[State, EPF], U_new: Dict[State, EPF]) -> float:
        """Sup-norm distance sampled at all knots of both EPFs per state."""
        worst = 0.0
        for s in self.S:
            A = U_old[s].points
            B = U_new[s].points
            mu_grid = sorted({p.mu2 for p in A} | {p.mu2 for p in B})
            if not mu_grid:
                continue
            for mu in mu_grid:
                v_old = U_old[s].eval(mu)
                v_new = U_new[s].eval(mu)
                if math.isfinite(v_old) or math.isfinite(v_new):
                    diff = abs((v_old if math.isfinite(v_old) else 0.0) - (v_new if math.isfinite(v_new) else 0.0))
                    worst = max(worst, diff)
        return worst

    # ---------- main iteration ----------
    def run(self) -> Dict[State, EPF]:
        # Init with one-step payoffs (ignoring IC)
        U0: Dict[State, EPF] = {}
        for s in self.S:
            if self.env.is_terminal(s):
                U0[s] = EPF([])
                continue
            pts: List[EPFPoint] = []
            for a1 in self.env.leader_actions(s):
                for a2 in self.env.follower_actions(s, a1):
                    s_next, r1, r2 = self.env.step(s, a1, a2)
                    v2 = (1.0 - self.gamma) * r2
                    v1 = (1.0 - self.gamma) * r1
                    pts.append(EPFPoint(v2, v1))
            U0[s] = EPF(pts).prune_max_knots(self.max_knots)
        self.U = U0

        for _ in range(self.max_iters):
            U_old = {s: self.U[s].copy() for s in self.S}
            for s in self.S:
                if self.env.is_terminal(s):
                    self.U[s] = EPF([])
                    continue
                branches: List[EPF] = []
                for a1 in self.env.leader_actions(s):
                    for a2 in self.env.follower_actions(s, a1):
                        branches.append(self._backup_branch(s, a1, a2))
                self.U[s] = self._merge(branches)
            if self._distance(U_old, self.U) < self.tol:
                break
        return self.U

    # ---------- on-demand provenance/explanation ----------
    def explain_point(self, s: State, mu2_target: float, tol: float = 1e-8) -> Optional[Dict[str, Any]]:
        """Explain which (a1,a2) branch realizes the frontier value at mu2_target.
        Returns a dict with keys: a1, a2, beta, child_state, child_mu2, r1, r2, v1_child, v1_here.
        """
        epf = self.U[s]
        v1_star = epf.eval(mu2_target)
        if not math.isfinite(v1_star):
            return None
        best = None
        best_v1 = -float("inf")
        for a1 in self.env.leader_actions(s):
            for a2 in self.env.follower_actions(s, a1):
                s_next, r1, r2 = self.env.step(s, a1, a2)
                beta = self._beta_threshold(s, a1, a2)
                # invert the affine map: mu2_child = (mu2_now - (1-gamma) r2) / gamma
                mu2_child = (mu2_target - (1.0 - self.gamma) * r2) / self.gamma
                child = self.U[s_next].left_truncate(beta)
                if child.is_empty():
                    continue
                lo, hi = child.domain()
                if mu2_child < lo - 1e-10 or mu2_child > hi + 1e-10:
                    continue
                v1_child = child.eval(mu2_child)
                v1_here = (1.0 - self.gamma) * r1 + self.gamma * v1_child
                if v1_here > best_v1 + 1e-10:
                    best_v1 = v1_here
                    best = dict(a1=a1, a2=a2, beta=beta, child_state=s_next, child_mu2=mu2_child,
                                r1=r1, r2=r2, v1_child=v1_child, v1_here=v1_here)
        if best is None:
            return None
        if abs(best["v1_here"] - v1_star) > max(tol, 1e-6):
            best["note"] = "closest-branch (approx)"
        else:
            best["note"] = "on-frontier"
        return best

    def reconstruct_policy(self, s0: State, mu2_target: float, max_depth: int = 50, tol: float = 1e-8) -> List[Dict[str, Any]]:
        """Greedy recursive reconstruction of a policy path that attains the frontier point at mu2_target.
        Returns a list of explanation dicts per step. Stops at terminals or after max_depth steps.
        """
        traj: List[Dict[str, Any]] = []
        s = s0
        mu2 = mu2_target
        for _ in range(max_depth):
            if self.env.is_terminal(s):
                break
            info = self.explain_point(s, mu2, tol=tol)
            if info is None:
                break
            traj.append(dict(state=s, mu2=mu2, **info))
            # Move to child
            s = info["child_state"]
            mu2 = info["child_mu2"]
        return traj


# =========================
# Tiny toy environment demo
# =========================

class ToyEnv(StackelbergEnv):
    def __init__(self):
        self.S = ["S", "T"]
        self.a1 = {"S": ["A", "B"], "T": ["done"]}
        self.a2 = {("S", "A"): ["x", "y"], ("S", "B"): ["x", "y"], ("T", "done"): ["ok"]}
        self.r = {}
        # A-x Pareto-ish; A-y hurts leader; B-y hurts follower
        self.r[("S","A","x")] = (1.0, 1.0)
        self.r[("S","A","y")] = (0.2, 1.0)
        self.r[("S","B","x")] = (0.2, 0.2)
        self.r[("S","B","y")] = (0.2, -0.1)
        self.r[("T","done","ok")] = (0.0, 0.0)

    def states(self) -> Iterable[State]:
        return self.S

    def is_terminal(self, s: State) -> bool:
        return s == "T"

    def leader_actions(self, s: State) -> Iterable[Action]:
        return self.a1[s]

    def follower_actions(self, s: State, a1: Action) -> Iterable[Action]:
        return self.a2[(s, a1)]

    def step(self, s: State, a1: Action, a2: Action) -> Tuple[State, float, float]:
        r1, r2 = self.r[(s, a1, a2)]
        s_next = "S" if s == "S" else "T"
        return s_next, r1, r2


def _demo():
    env = ToyEnv()
    solver = MarkovEPFSolver(env, gamma=0.95, tol=1e-5, max_iters=40, max_knots=32)
    U = solver.run()
    s0 = "S"
    mu2s = [p.mu2 for p in U[s0].points]
    mu2_star = mu2s[min(len(mu2s)-1, len(mu2s)//2)]
    traj = solver.reconstruct_policy(s0, mu2_star, max_depth=10)
    print("EPF points at S:", [(round(p.mu2,3), round(p.v1,3)) for p in U[s0].points[:8]], "...")
    print("Explain path from mu2 =", round(mu2_star,3))
    for t, step in enumerate(traj):
        print(f"  t={t}  state={step['state']}  mu2={step['mu2']:.3f}  a1={step['a1']}  a2={step['a2']}  beta={step['beta']:.3f}  note={step['note']}")

if __name__ == "__main__":
    _demo()
