"""
EPF-SEFCE Solver (exactly matching your memo)
--------------------------------------------

A pluggable solver for two-player, infinite-horizon discounted Stackelberg (leader–follower)
Markov/extensive-form games via Enforceable Payoff Frontiers (EPFs), implementing the operator
T from your file:

1) Big-𝐀 affine map on BOTH axes:  (µ, u) = ((1-γ) r2 + γ µ⁺, (1-γ) r1 + γ u⁺)
2) Post-affine UCE per edge
3) β-IC truncation at t = L(s,a1) with interpolation at the cut, where
   L(s,a1) = max_{a2} [(1-γ) r2(s,a1,a2) + γ µ_min(f(s,a1,a2))],  β(s,a1,a2) = [L(s,a1) - (1-γ) r2(s,a1,a2)]/γ
4) Follower envelope (fixed a1) across truncated edges
5) Leader envelope across a1

We run outer-to-fixed-point iteration from an outer bound U⊤ and extract policies using the two-stage
tight-edge recipe (leader envelope then follower envelope) as in your memo.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Dict, List, Sequence, Tuple
import numpy as np
import math

# -----------------------------
# Piecewise-linear EPF utilities
# -----------------------------

@dataclass
class EPF:
    xs: np.ndarray  # follower payoff grid (sorted)
    ys: np.ndarray  # leader payoff values

    def domain(self) -> Tuple[float, float]:
        return float(self.xs[0]), float(self.xs[-1])

    def eval(self, mu2: float) -> float:
        x0, x1 = self.domain()
        if mu2 < x0 or mu2 > x1:
            return float('-inf')
        i = np.searchsorted(self.xs, mu2)
        if i == 0:
            return float(self.ys[0])
        if i == len(self.xs):
            return float(self.ys[-1])
        xL, xR = self.xs[i-1], self.xs[i]
        yL, yR = self.ys[i-1], self.ys[i]
        if xR == xL:
            return float(max(yL, yR))
        t = (mu2 - xL) / (xR - xL)
        return float((1 - t) * yL + t * yR)

    def left_truncate(self, tmin: float) -> 'EPF':
        xmin, xmax = self.domain()
        if tmin <= xmin:
            return self
        if tmin >= xmax:
            return EPF(np.array([tmin, tmin], float), np.array([-np.inf, -np.inf], float))
        i = np.searchsorted(self.xs, tmin)
        if i < len(self.xs) and np.isclose(self.xs[i], tmin):
            xs = self.xs[i:]
            ys = self.ys[i:]
        else:
            xL, xR = self.xs[i-1], self.xs[i]
            yL, yR = self.ys[i-1], self.ys[i]
            yT = yL if np.isclose(xL, xR) else yL + (yR - yL) * (tmin - xL) / (xR - xL)
            xs = np.concatenate([[tmin], self.xs[i:]])
            ys = np.concatenate([[yT], self.ys[i:]])
        return EPF(xs, ys)

    @staticmethod
    def concave_envelope(epfs: Sequence['EPF']) -> 'EPF':
        pts = []
        for e in epfs:
            if len(e.xs) == 0 or not np.isfinite(e.ys).any():
                continue
            for x, y in zip(e.xs, e.ys):
                if np.isfinite(y):
                    pts.append((float(x), float(y)))
        if not pts:
            return EPF(np.array([0.0, 0.0]), np.array([-np.inf, -np.inf]))
        pts.sort(key=lambda p: (p[0], p[1]))
        def cross(o, a, b):
            return (a[0]-o[0])*(b[1]-o[1]) - (a[1]-o[1])*(b[0]-o[0])
        upper = []
        for p in pts:
            while len(upper) >= 2 and cross(upper[-2], upper[-1], p) >= 0:
                upper.pop()
            upper.append(p)
        xs = np.array([p[0] for p in upper], float)
        ys = np.array([p[1] for p in upper], float)
        ux, idx = np.unique(xs, return_index=True)
        xs = xs[np.sort(idx)]
        ys = ys[np.sort(idx)]
        return EPF(xs, ys)

# -----------------------------
# Stackelberg game adapter (a1 then a2)
# -----------------------------

class GameAdapter:
    def gamma(self) -> float: ...
    def states(self) -> List[Any]: ...                  # enumerate states you want to solve
    def root(self) -> Any: ...
    def is_terminal(self, s: Any) -> bool: ...
    def A1(self, s: Any) -> List[Any]: ...              # leader actions
    def A2(self, s: Any, a1: Any) -> List[Any]: ...     # follower actions given a1
    def step(self, s: Any, a1: Any, a2: Any) -> Any: ...
    def payoff(self, s: Any) -> Tuple[float, float]: ...# (r1, r2) for terminals
    def reward(self, s: Any, a1: Any, a2: Any) -> Tuple[float, float]: ...
    def V2_grim(self, s: Any) -> float: ...             # outer lower bound µ_min
    def V2_alt(self, s: Any) -> float: ...              # outer upper bound µ_max
    def R1_bound(self, s: Any) -> Tuple[float, float]: ... # per-period r1 bounds (min,max)
    def state_key(self, s: Any) -> Any: return s

# -----------------------------
# Concrete adapter for your ForestCollectionMDP (forest_game.py)
# -----------------------------

try:
    # Import from local project path if available in the runtime
    from src.forest_game import ForestCollectionMDP, GameState, Action
except Exception:
    ForestCollectionMDP = None
    GameState = None
    Action = None

class ForestStackelbergAdapter(GameAdapter):
    """Wraps ForestCollectionMDP into the (a1 then a2) Stackelberg interface expected by the solver.

    One *period* here is: leader moves once (a1), follower moves once (a2), then we transition.
    Rewards r1, r2 are the **sum collected in both half-steps** of the period.
    """
    def __init__(self, mdp: 'ForestCollectionMDP', gamma: float = 0.95, enumerate_states: bool = True):
        self.mdp = mdp
        self._gamma = float(gamma)
        self._states: List[Any] = []
        if enumerate_states:
            self._enumerate_reachable_states()
        # Precompute per-cell maxima
        self._max_wood = int(np.max(self.mdp.forest_map[:, :, 0]))
        self._max_fruit = int(np.max(self.mdp.forest_map[:, :, 1]))

    # --- Stackelberg API ---
    def gamma(self) -> float:
        return self._gamma

    def root(self):
        s0 = self.mdp.get_initial_state(leader_starts=True)
        assert s0.is_leader_turn(), "Root must be leader's turn for the adapter."
        return s0

    def is_terminal(self, s) -> bool:
        return s.is_terminal()

    def A1(self, s) -> List[Any]:
        assert s.is_leader_turn(), "A1 queried when not leader's turn."
        return self.mdp.get_current_player_valid_actions(s)

    def A2(self, s, a1) -> List[Any]:
        # After applying a1 we will be at follower's turn; list follower actions there.
        s_after_leader = self.mdp.transition(s, a1)
        assert s_after_leader.is_follower_turn() or s_after_leader.is_terminal()
        return self.mdp.get_current_player_valid_actions(s_after_leader)

    def step(self, s, a1, a2):
        # Apply leader then follower; return the state after follower (which is leader's turn again unless terminal)
        s1 = self.mdp.transition(s, a1)
        if s1.is_terminal():
            return s1
        s2 = self.mdp.transition(s1, a2)
        return s2

    def payoff(self, s) -> Tuple[float, float]:
        # Terminal total payoffs (already accumulated in state)
        return (self.mdp.get_leader_reward(s), self.mdp.get_follower_reward(s))

    def reward(self, s, a1, a2) -> Tuple[float, float]:
        # Period reward = wood from leader move + wood from follower move, and similarly for fruit
        # Simulate both transitions but without mutating original state
        s1 = self.mdp.transition(s, a1)
        if s1.is_terminal():
            # Reward equals the delta from s to s1 (end of game in the leader half-step)
            r1 = self.mdp.get_leader_reward(s1) - self.mdp.get_leader_reward(s)
            r2 = self.mdp.get_follower_reward(s1) - self.mdp.get_follower_reward(s)
            return (r1, r2)
        s2 = self.mdp.transition(s1, a2)
        r1 = self.mdp.get_leader_reward(s2) - self.mdp.get_leader_reward(s)
        r2 = self.mdp.get_follower_reward(s2) - self.mdp.get_follower_reward(s)
        return (r1, r2)

    def V2_grim(self, s) -> float:
        # Follower cannot get negative fruit; lower bound 0
        return 0.0

    def V2_alt(self, s) -> float:
        # Upper bound: follower can at most harvest max fruit per move for its remaining moves.
        # Follower acts once per period; remaining follower moves is s.follower_steps_left.
        n = int(s.follower_steps_left)
        g = self._gamma
        if n <= 0:
            return 0.0
        if g < 1.0:
            return float(self._max_fruit * (1 - g**n) / (1 - g))
        else:
            return float(self._max_fruit * n)

    def R1_bound(self, s) -> Tuple[float, float]:
        # Per-period leader reward is at most sum of two wood pickups (leader+follower moves)
        return (0.0, float(2 * self._max_wood))

    def state_key(self, s):
        return s.to_key()

    # --- enumeration of reachable states from root (for fixed-point computation) ---
    def states(self) -> List[Any]:
        return self._states

    def _enumerate_reachable_states(self):
        start = self.mdp.get_initial_state(leader_starts=True)
        from collections import deque
        Q = deque([start])
        seen = {start.to_key()}
        S = [start]
        while Q:
            s = Q.popleft()
            if s.is_terminal():
                continue
            if s.is_leader_turn():
                A = self.mdp.get_current_player_valid_actions(s)
                for a1 in A:
                    s1 = self.mdp.transition(s, a1)
                    if s1.to_key() not in seen:
                        seen.add(s1.to_key())
                        Q.append(s1)
                        S.append(s1)
                    if s1.is_terminal():
                        continue
                    A2 = self.mdp.get_current_player_valid_actions(s1)
                    for a2 in A2:
                        s2 = self.mdp.transition(s1, a2)
                        if s2.to_key() not in seen:
                            seen.add(s2.to_key())
                            Q.append(s2)
                            S.append(s2)
        # Keep only leader-turn states as period-starts; terminals included for completeness
        self._states = [s for s in S if s.is_leader_turn() or s.is_terminal()]

# -----------------------------
# EPF ops: affine (big-𝐀), UCE, truncation
# -----------------------------

def affine_map(epf: EPF, gamma1: float, gamma2: float, r1: float, r2: float) -> EPF:
    """Affine image of child EPF with potentially unequal discounts.
    x = (1-γ2) r2 + γ2 x',   y = (1-γ1) r1 + γ1 y'
    """
    xs = (1 - gamma2) * r2 + gamma2 * epf.xs
    ys = (1 - gamma1) * r1 + gamma1 * epf.ys
    return EPF(xs, ys)

def uce(epfs: Sequence[EPF]) -> EPF:
    return EPF.concave_envelope(epfs)

def truncate_ic(epf: EPF, t: float) -> EPF:
    return epf.left_truncate(t)

# -----------------------------
# Bellman operator T and fixed-point solver
# -----------------------------

class InfiniteSEFCESolver:
    def __init__(self, game: GameAdapter, gamma1: float = None, gamma2: float = None):
        """SEFCE solver with optional unequal discounts.

        If gamma1/gamma2 are provided, they override game.gamma() for leader/follower axes respectively.
        Otherwise, both axes use game.gamma().
        """
        self.g = game
        g = game.gamma()
        self.gamma1 = float(gamma1) if gamma1 is not None else float(g)
        self.gamma2 = float(gamma2) if gamma2 is not None else float(g)
        self.U: Dict[Any, EPF] = {}

    def init_outer_bound(self):
        for s in self.g.states():
            if self.g.is_terminal(s):
                r1, r2 = self.g.payoff(s)
                self.U[s] = EPF(np.array([r2, r2], float), np.array([r1, r1], float))
            else:
                vmin, vmax = self.g.V2_grim(s), self.g.V2_alt(s)
                r1_min, r1_max = self.g.R1_bound(s)
                Umax = r1_max / max(1e-9, (1 - self.gamma1))
                self.U[s] = EPF(np.array([vmin, vmax], float), np.array([Umax, Umax], float))

    def T(self, Uin: Dict[Any, EPF]) -> Dict[Any, EPF]:
        Uout: Dict[Any, EPF] = {}
        g1, g2 = self.gamma1, self.gamma2
        for s in self.g.states():
            if self.g.is_terminal(s):
                Uout[s] = Uin[s]
                continue
            # Step 1: L(s,a1)
            L: Dict[Any, float] = {}
            for a1 in self.g.A1(s):
                vals: List[float] = []
                for a2 in self.g.A2(s, a1):
                    sp = self.g.step(s, a1, a2)
                    mu_min = Uin[sp].domain()[0]
                    r1, r2 = self.g.reward(s, a1, a2)
                    vals.append((1 - g2) * r2 + g2 * mu_min)
                L[a1] = max(vals) if vals else -float('inf')
            # Steps 2–4: edges → affine → UCE (per-edge) → truncate at t=L(s,a1) → follower envelope
            Ua1_list: List[EPF] = []
            for a1 in self.g.A1(s):
                parts: List[EPF] = []
                t = L[a1]
                for a2 in self.g.A2(s, a1):
                    sp = self.g.step(s, a1, a2)
                    r1, r2 = self.g.reward(s, a1, a2)
                    aff = affine_map(Uin[sp], g1, g2, r1, r2)
                    aff_uc = uce([aff])
                    tr = truncate_ic(aff_uc, t)
                    parts.append(tr)
                if parts:
                    Ua1_list.append(uce(parts))
            # Step 5: leader envelope
            Uout[s] = uce(Ua1_list) if Ua1_list else Uin[s]
        return Uout

    def solve(self, max_iter: int = 200, tol: float = 1e-6) -> Dict[Any, EPF]:
        if not self.U:
            self.init_outer_bound()
        Uprev = self.U
        for k in range(max_iter):
            Unext = self.T(Uprev)
            # crude convergence on knot union
            delta = 0.0
            for s in self.g.states():
                xs = np.unique(np.concatenate([Uprev[s].xs, Unext[s].xs]))
                if len(xs) == 0:
                    continue
                diff = np.max([abs(Uprev[s].eval(x) - Unext[s].eval(x)) for x in xs])
                delta = max(delta, diff)
            self.U = Unext
            Uprev = Unext
            if delta <= tol:
                break
        return self.U

    # ---------------------
    # Policy extraction (two-stage tight-edge recipe)
    # ---------------------
    def extract_policy(self, s: Any, mu2: float):
        Us = self.U[s]
        target = Us.eval(mu2)
        # build follower-level envelopes per a1
        Ua1 = {}
        L = {}
        g1, g2 = self.gamma1, self.gamma2
        for a1 in self.g.A1(s):
            vals = []
            for a2 in self.g.A2(s,a1):
                sp = self.g.step(s,a1,a2)
                mu_min = self.U[sp].domain()[0]
                r1,r2 = self.g.reward(s,a1,a2)
                vals.append((1 - g2)*r2 + g2*mu_min)
            if not vals:
                continue
            L[a1] = max(vals)
            parts = []
            for a2 in self.g.A2(s,a1):
                sp = self.g.step(s,a1,a2)
                r1,r2 = self.g.reward(s,a1,a2)
                tr = truncate_ic(affine_map(self.U[sp], g1, g2, r1, r2), L[a1])
                parts.append(tr)
            Ua1[a1] = uce(parts)
        # choose up to two a1 to hit Us(mu2)
        ranked = sorted(Ua1.items(), key=lambda kv: -kv[1].eval(mu2))
        if not ranked:
            return {}, {}, {}
        a1_star = ranked[0][0]
        if len(ranked) >= 2:
            a1_alt = ranked[1][0]
            y1, y2 = Ua1[a1_star].eval(mu2), Ua1[a1_alt].eval(mu2)
            if abs(y1 - y2) > 1e-12:
                theta = (target - y2) / (y1 - y2)
                theta = float(max(0.0, min(1.0, theta)))
                pi1 = {a1_star: theta, a1_alt: 1 - theta}
            else:
                pi1 = {a1_star: 1.0}
        else:
            pi1 = {a1_star: 1.0}
        # follower stage for each chosen a1
        pi2 = {}         # probabilities for (a1,a2)
        cont_mu = {}     # continuation µ2+ for each tight edge
        for a1, w1 in pi1.items():
            pieces = []
            for a2 in self.g.A2(s,a1):
                sp = self.g.step(s,a1,a2)
                r1,r2 = self.g.reward(s,a1,a2)
                tr = truncate_ic(affine_map(self.U[sp], g1, g2, r1, r2), L[a1])
                pieces.append((a2,tr,sp,r1,r2))
            # pick up to two a2 whose truncated values match the follower envelope at µ2
            env = Ua1[a1]
            ytar = env.eval(mu2)
            vals = [(a2,tr.eval(mu2)) for a2,tr,_,_,_ in pieces if np.isfinite(tr.eval(mu2))]
            if not vals:
                continue
            vals.sort(key=lambda x: -x[1])
            a2_star, y1 = vals[0]
            if len(vals) >= 2:
                a2_alt, y2 = vals[1]
                if abs(y1 - y2) > 1e-12:
                    alpha = (ytar - y2) / (y1 - y2)
                    alpha = float(max(0.0, min(1.0, alpha)))
                    pi2[(a1,a2_star)] = alpha * w1
                    pi2[(a1,a2_alt)] = (1 - alpha) * w1
                else:
                    pi2[(a1,a2_star)] = w1
            else:
                pi2[(a1,a2_star)] = w1
            # continuation mapping (big-𝐀 inverse)
            for a2,tr,sp,r1,r2 in pieces:
                if (a1,a2) in pi2:
                    mu_plus = (mu2 - (1 - g2) * r2) / g2
                    cont_mu[(a1,a2)] = mu_plus
        return pi1, pi2, cont_mu

# ----------------------------------
# Adapter for array-defined 2-state game
# ----------------------------------

class ArrayGameAdapter(GameAdapter):
    """Generic leader-first adapter for tensor-defined Markov game.

    Q[s,a1,a2,s'] is a (possibly deterministic) transition kernel.
    r1[s,a1,a2], r2[s,a1,a2] are one-step rewards for leader/follower.
    root_state is the start state id.
    """
    def __init__(self, Q: np.ndarray, r1: np.ndarray, r2: np.ndarray, root_state: int = 0, gamma_default: float = 0.95):
        assert Q.ndim == 4, "Q must be (S,A1,A2,S)"
        S, A1n, A2n, S2 = Q.shape
        assert S == S2
        assert r1.shape == (S, A1n, A2n)
        assert r2.shape == (S, A1n, A2n)
        self.Q = Q
        self.r1 = r1
        self.r2 = r2
        self.S = S
        self.A1n = A1n
        self.A2n = A2n
        self._root = int(root_state)
        self._gamma = float(gamma_default)
        # simple bounds
        self._r1_min = float(np.min(r1))
        self._r1_max = float(np.max(r1))
        self._r2_min = float(np.min(r2))
        self._r2_max = float(np.max(r2))

    def gamma(self) -> float:
        return self._gamma
    def states(self) -> List[int]:
        return list(range(self.S))
    def root(self) -> int:
        return self._root
    def is_terminal(self, s: int) -> bool:
        # Treat all states as non-terminal; absorbing handled by Q
        return False
    def A1(self, s: int) -> List[int]:
        return list(range(self.A1n))
    def A2(self, s: int, a1: int) -> List[int]:
        return list(range(self.A2n))
    def step(self, s: int, a1: int, a2: int) -> int:
        probs = self.Q[s, a1, a2]
        # assume deterministic transitions or pick argmax
        return int(np.argmax(probs))
    def payoff(self, s: int) -> Tuple[float, float]:
        return (0.0, 0.0)
    def reward(self, s: int, a1: int, a2: int) -> Tuple[float, float]:
        return float(self.r1[s, a1, a2]), float(self.r2[s, a1, a2])
    def V2_grim(self, s: int) -> float:
        return float(self._r2_min) / max(1e-9, (1 - self._gamma))
    def V2_alt(self, s: int) -> float:
        return float(self._r2_max) / max(1e-9, (1 - self._gamma))
    def R1_bound(self, s: int) -> Tuple[float, float]:
        return (float(self._r1_min), float(self._r1_max))
    def state_key(self, s: int) -> int:
        return s
