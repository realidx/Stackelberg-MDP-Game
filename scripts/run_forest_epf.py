# scripts/run_forest_epf.py
from collections import deque
from pathlib import Path
import sys

import numpy as np

# Ensure project root (which contains `src/`) is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.forest_game import ForestCollectionMDP, GameState, Action
from src.solvers.stackelberg_epf_solver import StackelbergEnv, MarkovEPFSolver
from src.visualizer import visualize_epf


class ForestStackelbergEnv(StackelbergEnv):
    def __init__(self, game: ForestCollectionMDP):
        self.game = game
        self.initial_state = game.get_initial_state(leader_starts=True)
        if not self.initial_state.is_leader_turn():
            raise ValueError("EPF solver assumes the leader acts first.")
        self._states = {self.initial_state.to_key(): self.initial_state}
        self._enumerate_states()

    def states(self):
        return list(self._states.keys())

    def is_terminal(self, key):
        return self._states[key].is_terminal()

    def leader_actions(self, key):
        state = self._states[key]
        if state.is_terminal() or not state.is_leader_turn():
            return [Action.STAY]
        return self.game.get_current_player_valid_actions(state)

    def follower_actions(self, key, leader_action):
        leader_state = self.game.transition(self._states[key], leader_action)
        if leader_state.is_terminal() or not leader_state.is_follower_turn():
            return [Action.STAY]
        return self.game.get_current_player_valid_actions(leader_state)

    def step(self, key, leader_action, follower_action):
        state = self._states[key]
        after_leader = self.game.transition(state, leader_action)

        if after_leader.is_terminal() or not after_leader.is_follower_turn():
            final_state = after_leader
        else:
            final_state = self.game.transition(after_leader, follower_action)

        r1 = final_state.leader_total_wood - state.leader_total_wood
        r2 = final_state.follower_total_fruit - state.follower_total_fruit

        next_key = final_state.to_key()
        return next_key, float(r1), float(r2)

    def _enumerate_states(self) -> None:
        queue = deque([self.initial_state])

        while queue:
            current = queue.popleft()
            if current.is_terminal():
                continue

            cur_key = current.to_key()
            for a1 in self.leader_actions(cur_key):
                for a2 in self.follower_actions(cur_key, a1):
                    nxt_key, _, _ = self.step(cur_key, a1, a2)
                    if nxt_key not in self._states:
                        nxt_state = GameState.from_key(nxt_key)
                        self._states[nxt_key] = nxt_state
                        queue.append(nxt_state)


def build_test_map() -> np.ndarray:
    """Return a fixed 3×3 forest with varied wood/fruit payoffs."""
    return np.array(
        [
            [[6, 1], [4, 7], [2, 9]],
            [[3, 8], [10, 0], [1, 6]],
            [[7, 3], [0, 5], [8, 2]],
        ],
        dtype=int,
    )


def main():
    forest_map = build_test_map()
    game = ForestCollectionMDP(
        grid_size=(3, 3),
        forest_map=forest_map,
        leader_start=(0, 0),
        follower_start=(2, 2),
        max_steps_leader=0,
        max_steps_follower=0,
        leader_starts_first=True,
    )

    initial_state = game.get_initial_state()
    # game.visualize_forest(initial_state, title_suffix="(3x3 test map)")

    env = ForestStackelbergEnv(game)
    solver = MarkovEPFSolver(env, gamma=0.95, max_knots=64, max_iters=50)
    epf_by_state = solver.run()

    root_key = env.initial_state.to_key()
    root_epf = epf_by_state[root_key].points
    print(f"EPF for initial state (found {len(root_epf)} knots):")
    epf_points = []
    for p in root_epf:
        print(f" follower payoff {p.mu2:.2f} → leader payoff {p.v1:.2f}")
        epf_points.append((p.mu2, p.v1))

    visualize_epf(epf_points)


if __name__ == "__main__":
    main()
