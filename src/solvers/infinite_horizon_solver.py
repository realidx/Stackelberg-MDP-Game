"""
Infinite Horizon Extension of your Forest EPF Solver
This implements the correct Bellman equation and includes policy extraction with caching.
"""
import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass

from src.forest_game import Action, ForestCollectionMDP
from src.solvers.forest_epf_solver import EPF, EPFPoint


@dataclass(frozen=True)
class InfiniteGameState:
    leader_pos: Tuple[int, int]
    follower_pos: Tuple[int, int]
    turn: bool
    def to_key(self): return (self.leader_pos, self.follower_pos, self.turn)
    def is_leader_turn(self): return self.turn

class InfiniteForestMDP:
    # ... (content of this class is unchanged)
    def __init__(self, finite_mdp):
        self.width, self.height = finite_mdp.width, finite_mdp.height
        self.forest_map = finite_mdp.forest_map
        self.leader_start, self.follower_start = finite_mdp.leader_start, finite_mdp.follower_start
        self.leader_starts_first = finite_mdp.leader_starts_first

    def get_initial_state(self):
        return InfiniteGameState(self.leader_start, self.follower_start, self.leader_starts_first)

    def get_valid_actions(self, pos):
        x, y = pos; actions = [Action.STAY]
        if x > 0: actions.append(Action.LEFT)
        if x < self.width - 1: actions.append(Action.RIGHT)
        if y > 0: actions.append(Action.DOWN)
        if y < self.height - 1: actions.append(Action.UP)
        return actions

    def apply_action(self, pos, action):
        dx, dy = action.value
        return max(0, min(self.width - 1, pos[0] + dx)), max(0, min(self.height - 1, pos[1] + dy))

    def get_rewards(self, pos):
        return int(self.forest_map[pos[0], pos[1], 0]), int(self.forest_map[pos[0], pos[1], 1])

    def transition(self, state, action):
        if state.is_leader_turn():
            new_pos = self.apply_action(state.leader_pos, action)
            return InfiniteGameState(new_pos, state.follower_pos, turn=False)
        else:
            new_pos = self.apply_action(state.follower_pos, action)
            return InfiniteGameState(state.leader_pos, new_pos, turn=True)


@dataclass
class LineSegment:
    p1: EPFPoint; p2: EPFPoint
    def contains_point(self, point: EPFPoint, tol=1e-6):
        v12_f, v12_l = self.p2.follower_payoff - self.p1.follower_payoff, self.p2.leader_payoff - self.p1.leader_payoff
        v1p_f, v1p_l = point.follower_payoff - self.p1.follower_payoff, point.leader_payoff - self.p1.leader_payoff
        if abs(v12_f * v1p_l - v12_l * v1p_f) > tol: return False
        dot = v1p_f * v12_f + v1p_l * v12_l
        if dot < -tol: return False
        len_sq = v12_f**2 + v12_l**2
        if dot > len_sq + tol: return False
        return True

class InfiniteForestEPFSolver:
    def __init__(self, mdp: InfiniteForestMDP, discount_factor: float = 0.9,
                 max_iterations: int = 100, convergence_threshold: float = 1e-4):
        self.mdp = mdp
        self.gamma = discount_factor
        self.max_iterations = max_iterations
        self.convergence_threshold = convergence_threshold
        self.state_epfs: Dict[InfiniteGameState, EPF] = {}
        self.iterations = 0
        self.convergence_history = []
        self.epf_point_history = []

    def solve(self) -> Dict:
        states = self._get_all_states()
        print(f"INFINITE HORIZON EPF SOLVER (γ = {self.gamma})")
        print(f"Found {len(states)} unique states.")
        for state in states: self.state_epfs[state] = EPF([EPFPoint(0.0, 0.0)])
        converged = self._value_iteration(states)

        root_epf = self.state_epfs[self.mdp.get_initial_state()]
        optimal_follower_payoff, optimal_leader_payoff = root_epf.get_maximum_point()
        return {'root_epf': root_epf, 'optimal_leader_payoff': optimal_leader_payoff, 'optimal_follower_payoff': optimal_follower_payoff,
                'converged': converged, 'iterations': self.iterations}

    def _get_all_states(self) -> List[InfiniteGameState]:
        states = []
        for l_x in range(self.mdp.width):
            for l_y in range(self.mdp.height):
                for f_x in range(self.mdp.width):
                    for f_y in range(self.mdp.height):
                        states.append(InfiniteGameState((l_x, l_y), (f_x, f_y), turn=True))
                        states.append(InfiniteGameState((l_x, l_y), (f_x, f_y), turn=False))
        return states

    def _value_iteration(self, states: List[InfiniteGameState]) -> bool:
        root_state = self.mdp.get_initial_state()
        for i in range(self.max_iterations):
            self.iterations = i + 1
            max_change = 0.0
            old_epfs = {state: epf.points[:] for state, epf in self.state_epfs.items()}

            for state in states:
                self._update_state_epf(state)

            for state in states:
                change = self._epf_distance(EPF(old_epfs.get(state, [])), self.state_epfs[state])
                max_change = max(max_change, change)

            self.convergence_history.append(max_change)
            if root_state in self.state_epfs:
                self.epf_point_history.append(len(self.state_epfs[root_state].points))

            if max_change < self.convergence_threshold:
                print(f"✓ Converged after {self.iterations} iterations.")
                return True

        print(f"✗ Did not converge after {self.max_iterations} iterations.")
        return False

    def _update_state_epf(self, state: InfiniteGameState):
        if state.is_leader_turn(): self._update_leader_node_epf(state)
        else: self._update_follower_node_epf(state)

    def _update_leader_node_epf(self, state: InfiniteGameState):
        possible_outcomes = []
        for action in self.mdp.get_valid_actions(state.leader_pos):
            next_state = self.mdp.transition(state, action)
            wood, fruit = self.mdp.get_rewards(next_state.leader_pos)
            future_epf = self.state_epfs[next_state]

            for point in future_epf.points:
                # --- CHANGE: Attach the source EPF to the new point ---
                new_point = EPFPoint(
                    follower_payoff=fruit + self.gamma * point.follower_payoff,
                    leader_payoff=wood + self.gamma * point.leader_payoff,
                    source_epf=future_epf  # Pass the reference up
                )
                possible_outcomes.append(new_point)

        if possible_outcomes:
            new_epf = EPF(possible_outcomes).upper_concave_envelope()
            self.state_epfs[state] = new_epf.simplify()

    def _update_follower_node_epf(self, state: InfiniteGameState):
        action_epfs = {}
        for action in self.mdp.get_valid_actions(state.follower_pos):
            next_state = self.mdp.transition(state, action)
            wood, fruit = self.mdp.get_rewards(next_state.follower_pos)
            future_epf_points = self.state_epfs[next_state].points
            action_epfs[action] = EPF([EPFPoint(
                fruit + self.gamma * p.follower_payoff,
                wood + self.gamma * p.leader_payoff
            ) for p in future_epf_points])

        follower_best_outcomes = {
            action: max((p.follower_payoff for p in epf.points), default=float('-inf'))
            for action, epf in action_epfs.items()
        }

        all_enforceable_points = []
        for action, epf in action_epfs.items():
            other_actions = [a for a in follower_best_outcomes if a != action]
            threat_payoff = max((follower_best_outcomes[a] for a in other_actions), default=float('-inf'))
            truncated_epf = epf.truncate(threat_payoff)
            all_enforceable_points.extend(truncated_epf.points)

        if all_enforceable_points:
            new_epf = EPF(all_enforceable_points).upper_concave_envelope()
            self.state_epfs[state] = new_epf.simplify()
        else:
            self.state_epfs[state] = EPF()

    def _epf_distance(self, epf1: EPF, epf2: EPF) -> float:
        _, max_leader1 = epf1.get_maximum_point()
        _, max_leader2 = epf2.get_maximum_point()
        return abs(max_leader1 - max_leader2)

    def extract_policy(self, state: InfiniteGameState) -> dict[Action, float] | dict[Action | None, float]:
        """
        Extract a (possibly mixed) policy using one-step lookahead.
        Rebuilds the follower-truncation at the current leader state to
        recover the boundary interpolation points, enabling stable mixing.
        """
        def points_close(a: EPFPoint, b: EPFPoint, tol: float = 1e-4) -> bool:
            return (abs(a.follower_payoff - b.follower_payoff) <= tol and
                    abs(a.leader_payoff - b.leader_payoff) <= tol)

        def segment_projection_alpha_and_distance(p1: EPFPoint, p2: EPFPoint, t: EPFPoint):
            x1, y1 = p1.follower_payoff, p1.leader_payoff
            x2, y2 = p2.follower_payoff, p2.leader_payoff
            xt, yt = t.follower_payoff, t.leader_payoff
            vx, vy = x2 - x1, y2 - y1
            wx, wy = xt - x1, yt - y1
            vv = vx * vx + vy * vy
            if vv < 1e-12:
                dx, dy = xt - x1, yt - y1
                return 0.0, dx * dx + dy * dy
            alpha = (wx * vx + wy * vy) / vv
            alpha_c = max(0.0, min(1.0, alpha))
            projx, projy = x1 + alpha_c * vx, y1 + alpha_c * vy
            dx, dy = xt - projx, yt - projy
            return alpha_c, dx * dx + dy * dy

        if state.is_leader_turn():
            state_epf = self.state_epfs.get(state)
            if not state_epf or not state_epf.points:
                return {Action.STAY: 1.0}

            tf, tl = state_epf.get_maximum_point()
            target = EPFPoint(tf, tl)

            # Build shifted EPF points per action
            action_points_raw: Dict[Action, List[EPFPoint]] = {}
            for action in self.mdp.get_valid_actions(state.leader_pos):
                next_state = self.mdp.transition(state, action)
                wood, fruit = self.mdp.get_rewards(next_state.leader_pos)
                future_epf = self.state_epfs.get(next_state)
                if not future_epf or not future_epf.points:
                    continue
                pts = [EPFPoint(fruit + self.gamma * p.follower_payoff,
                                wood + self.gamma * p.leader_payoff)
                       for p in future_epf.points]
                pts.sort(key=lambda p: p.follower_payoff)
                action_points_raw[action] = pts

            if not action_points_raw:
                return {Action.STAY: 1.0}

            # Follower best payoff per action
            mu2_best = {a: max((p.follower_payoff for p in pts), default=float('-inf'))
                        for a, pts in action_points_raw.items()}

            # Rebuild truncated sets with boundary interpolation
            action_points_trunc: Dict[Action, List[EPFPoint]] = {}
            for a, pts in action_points_raw.items():
                others = [x for x in action_points_raw if x != a]
                threat = max((mu2_best[x] for x in others), default=float('-inf'))
                kept = [p for p in pts if p.follower_payoff >= threat - 1e-12]
                lefts = [p for p in pts if p.follower_payoff < threat - 1e-12]
                rights = [p for p in pts if p.follower_payoff >= threat - 1e-12]
                if lefts and rights:
                    rl = max(lefts, key=lambda p: p.follower_payoff)
                    lr = min(rights, key=lambda p: p.follower_payoff)
                    if abs(lr.follower_payoff - rl.follower_payoff) > 1e-12:
                        t = (threat - rl.follower_payoff) / (lr.follower_payoff - rl.follower_payoff)
                        inter_u1 = rl.leader_payoff + t * (lr.leader_payoff - rl.leader_payoff)
                        kept.insert(0, EPFPoint(threat, inter_u1))
                action_points_trunc[a] = kept

            # Pure match
            for a, pts in action_points_trunc.items():
                if any(points_close(p, target, tol=1e-4) for p in pts):
                    return {a: 1.0}

            # Segment match across actions
            best = None  # (dist2, a1, a2, alpha)
            actions = list(action_points_trunc.keys())
            for i in range(len(actions)):
                for j in range(i + 1, len(actions)):
                    a1, a2 = actions[i], actions[j]
                    for p1 in action_points_trunc[a1]:
                        for p2 in action_points_trunc[a2]:
                            alpha, dist2 = segment_projection_alpha_and_distance(p1, p2, target)
                            if best is None or dist2 < best[0]:
                                best = (dist2, a1, a2, alpha)

            if best is not None:
                dist2, a1, a2, alpha = best
                if dist2 <= 1e-3:
                    w1, w2 = 1.0 - alpha, alpha
                    s = max(1e-12, w1 + w2)
                    w1n, w2n = max(0.0, min(1.0, w1 / s)), max(0.0, min(1.0, w2 / s))
                    tot = max(1e-12, w1n + w2n)
                    return {a1: w1n / tot, a2: w2n / tot}

            # Fallback: closest pure
            print("fallback")
            best_action, best_dist = None, float('ixnf')
            for a, pts in action_points_trunc.items():
                for p in pts:
                    d = (p.follower_payoff - target.follower_payoff) ** 2 + \
                        (p.leader_payoff - target.leader_payoff) ** 2
                    if d < best_dist:
                        best_dist, best_action = d, a
            return {best_action or Action.STAY: 1.0}

        # Follower: best respond by maximizing follower payoff
        best_action, best_val = None, float('-inf')
        for action in self.mdp.get_valid_actions(state.follower_pos):
            next_state = self.mdp.transition(state, action)
            _, fruit = self.mdp.get_rewards(next_state.follower_pos)
            future_epf = self.state_epfs.get(next_state)
            if not future_epf or not future_epf.points:
                continue
            best_future = max(future_epf.points, key=lambda p: p.follower_payoff)
            val = fruit + self.gamma * best_future.follower_payoff
            if val > best_val:
                best_val, best_action = val, action
        return {best_action: 1.0} if best_action else {Action.STAY: 1.0}
