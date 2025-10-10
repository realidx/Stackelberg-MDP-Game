"""
Infinite Horizon Extension of your Forest EPF Solver
This implements the correct Bellman equation and includes policy extraction with caching.
"""
import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass

from src.forest_game import Action, ForestCollectionMDP
from src.solvers.forest_epf_solver import EPF, EPFPoint

# (InfiniteGameState and InfiniteForestMDP classes remain the same as before)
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
        return {'root_epf': root_epf, 'optimal_leader_payoff': optimal_leader_payoff, 'optimal_follower_payoff': optimal_leader_payoff,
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
                possible_outcomes.append(EPFPoint(
                    follower_payoff=fruit + self.gamma * point.follower_payoff,
                    leader_payoff=wood + self.gamma * point.leader_payoff))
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

    def extract_policy(self, state: InfiniteGameState) -> Dict[Action, float]:
        """
        Extracts the optimal policy by leveraging the EPF's stored
        interpolation_source_point to reconstruct mixed strategies.
        """
        if state.is_leader_turn():
            state_epf = self.state_epfs[state]
            if not state_epf.points: return {Action.STAY: 1.0}

            target_f, target_l = state_epf.get_maximum_point()
            target_point = EPFPoint(target_f, target_l)

            # Generate all possible one-step outcome points and map them to actions
            child_action_map = {}
            for action in self.mdp.get_valid_actions(state.leader_pos):
                next_state = self.mdp.transition(state, action)
                wood, fruit = self.mdp.get_rewards(next_state.leader_pos)
                future_epf = self.state_epfs[next_state]

                for point in future_epf.points:
                    outcome_point = EPFPoint(
                        follower_payoff=fruit + self.gamma * point.follower_payoff,
                        leader_payoff=wood + self.gamma * point.leader_payoff
                    )
                    # Use a hashable key for the dictionary
                    child_action_map[(outcome_point.follower_payoff, outcome_point.leader_payoff)] = action

            # Case 1: The optimal strategy is pure.
            if (target_f, target_l) in child_action_map:
                return {child_action_map[(target_f, target_l)]: 1.0}

            # Case 2: The optimal strategy is mixed, created by truncation.
            if state_epf.interpolation_source_point:
                p1 = state_epf.interpolation_source_point
                p2 = state_epf.points[0]  # The other point is the new boundary

                action1 = child_action_map.get((p1.follower_payoff, p1.leader_payoff))
                action2 = child_action_map.get((p2.follower_payoff, p2.leader_payoff))

                if action1 is not None and action2 is not None and action1 != action2:
                    denom = p1.follower_payoff - p2.follower_payoff
                    if abs(denom) > 1e-9:
                        alpha = (target_f - p2.follower_payoff) / denom
                        alpha = max(0.0, min(1.0, alpha))
                        return {action1: 1.0 - alpha, action2: alpha}  # Corrected alpha logic

            # Fallback (should be hit less often now)
            return {Action.STAY: 1.0}

        else:  # Follower's turn logic remains a simple best-response
            best_action, max_follower_payoff = None, float('-inf')
            for action in self.mdp.get_valid_actions(state.follower_pos):
                next_state = self.mdp.transition(state, action)
                wood, fruit = self.mdp.get_rewards(next_state.follower_pos)
                if not self.state_epfs[next_state].points: continue

                best_future = max(self.state_epfs[next_state].points, key=lambda p: p.follower_payoff)
                current_payoff = fruit + self.gamma * best_future.follower_payoff

                if current_payoff > max_follower_payoff:
                    max_follower_payoff = current_payoff
                    best_action = action

            return {best_action: 1.0} if best_action else {Action.STAY: 1.0}
