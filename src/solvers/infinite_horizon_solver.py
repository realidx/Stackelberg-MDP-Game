"""
Infinite Horizon Extension of your Forest EPF Solver
This implements the correct Bellman equation with a discount factor and left-truncation for the follower.
"""

import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass

from src.forest_game import ForestCollectionMDP, Action
from src.solvers.forest_epf_solver import EPF, EPFPoint

@dataclass(frozen=True)
class InfiniteGameState:
    leader_pos: Tuple[int, int]
    follower_pos: Tuple[int, int]
    turn: bool  # True for Leader, False for Follower

    def to_key(self) -> Tuple:
        return (self.leader_pos, self.follower_pos, self.turn)

    def is_leader_turn(self) -> bool:
        return self.turn is True

class InfiniteForestMDP:
    """A wrapper for the ForestCollectionMDP to handle infinite horizon logic."""
    def __init__(self, finite_mdp: ForestCollectionMDP):
        self.width, self.height = finite_mdp.width, finite_mdp.height
        self.forest_map = finite_mdp.forest_map
        self.leader_start, self.follower_start = finite_mdp.leader_start, finite_mdp.follower_start
        self.leader_starts_first = finite_mdp.leader_starts_first

    def get_initial_state(self) -> InfiniteGameState:
        return InfiniteGameState(self.leader_start, self.follower_start, self.leader_starts_first)

    def get_valid_actions(self, pos: Tuple[int, int]) -> List[Action]:
        x, y = pos
        actions = [Action.STAY]
        if x > 0: actions.append(Action.LEFT)
        if x < self.width - 1: actions.append(Action.RIGHT)
        if y > 0: actions.append(Action.DOWN)
        if y < self.height - 1: actions.append(Action.UP)
        return actions

    def apply_action(self, pos: Tuple[int, int], action: Action) -> Tuple[int, int]:
        dx, dy = action.value
        return max(0, min(self.width - 1, pos[0] + dx)), max(0, min(self.height - 1, pos[1] + dy))

    def get_rewards(self, pos: Tuple[int, int]) -> Tuple[int, int]:
        return int(self.forest_map[pos[0], pos[1], 0]), int(self.forest_map[pos[0], pos[1], 1])

    def transition(self, state: InfiniteGameState, action: Action) -> InfiniteGameState:
        if state.is_leader_turn():
            new_pos = self.apply_action(state.leader_pos, action)
            return InfiniteGameState(new_pos, state.follower_pos, turn=False)
        else:
            new_pos = self.apply_action(state.follower_pos, action)
            return InfiniteGameState(state.leader_pos, new_pos, turn=True)

class InfiniteForestEPFSolver:
    """Infinite horizon solver using value iteration with correct SEFCE Bellman updates."""

    def __init__(self, mdp: InfiniteForestMDP, discount_factor: float = 0.9,
                 max_iterations: int = 100, convergence_threshold: float = 1e-4):
        self.mdp = mdp
        self.gamma = discount_factor
        self.max_iterations = max_iterations
        self.convergence_threshold = convergence_threshold
        self.state_epfs: Dict[InfiniteGameState, EPF] = {}
        self.iterations = 0

    def solve(self) -> Dict:
        states = self._get_all_states()
        print(f"INFINITE HORIZON EPF SOLVER (γ = {self.gamma})")
        print(f"Found {len(states)} unique states.")

        for state in states:
            self.state_epfs[state] = EPF([EPFPoint(0.0, 0.0)])

        converged = self._value_iteration(states)

        root_epf = self.state_epfs[self.mdp.get_initial_state()]
        optimal_follower_payoff, optimal_leader_payoff = root_epf.get_maximum_point()

        return {'root_epf': root_epf, 'optimal_leader_payoff': optimal_leader_payoff,
                'optimal_follower_payoff': optimal_follower_payoff, 'converged': converged, 'iterations': self.iterations}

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
        for i in range(self.max_iterations):
            self.iterations = i + 1
            max_change = 0.0
            old_epfs = {state: epf.points[:] for state, epf in self.state_epfs.items()}

            for state in states:
                self._update_state_epf(state)

            for state in states:
                change = self._epf_distance(EPF(old_epfs.get(state, [])), self.state_epfs[state])
                max_change = max(max_change, change)

            if max_change < self.convergence_threshold:
                print(f"✓ Converged after {self.iterations} iterations.")
                return True

        print(f"✗ Did not converge after {self.max_iterations} iterations.")
        return False

    def _update_state_epf(self, state: InfiniteGameState):
        if state.is_leader_turn():
            self._update_leader_node_epf(state)
        else:
            self._update_follower_node_epf(state)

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
            self.state_epfs[state] = EPF(possible_outcomes).upper_concave_envelope()

    def _update_follower_node_epf(self, state: InfiniteGameState):
        action_epfs = {}
        for action in self.mdp.get_valid_actions(state.follower_pos):
            next_state = self.mdp.transition(state, action)
            wood, fruit = self.mdp.get_rewards(next_state.follower_pos)
            future_epf_points = self.state_epfs[next_state].points

            action_epfs[action] = EPF([EPFPoint(
                follower_payoff=fruit + self.gamma * p.follower_payoff,
                leader_payoff=wood + self.gamma * p.leader_payoff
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
            self.state_epfs[state] = EPF(all_enforceable_points).upper_concave_envelope()
            # self.state_epfs[state] = new_epf.simplify()  # <-- ADD THIS LINE
        else: # If no points are enforceable, the EPF is empty
            self.state_epfs[state] = EPF()

    def _epf_distance(self, epf1: EPF, epf2: EPF) -> float:
        _, max_leader1 = epf1.get_maximum_point()
        _, max_leader2 = epf2.get_maximum_point()
        return abs(max_leader1 - max_leader2)