"""
Infinite Horizon Forest Game Adapter for Generic EPF Solver

This adapter creates a TRUE infinite horizon version of the forest game where:
- States only track player positions (no step counters)
- Game continues indefinitely with discount factor controlling effective horizon
- After collecting resources, players stay in the same cell (stationary game)
"""

from typing import List, Tuple, Any
from dataclasses import dataclass
import numpy as np

from src.forest_game import Action
from src.solvers.generic_leader_first_epf import LeaderFirstGameAdapter


@dataclass(frozen=True)
class InfiniteForestState:
    """
    State for infinite horizon forest game.
    Only tracks positions, not steps (since game is infinite).
    """
    leader_pos: Tuple[int, int]
    follower_pos: Tuple[int, int]

    def __str__(self):
        return f"L{self.leader_pos}_F{self.follower_pos}"


class InfiniteForestGameAdapter(LeaderFirstGameAdapter):
    """
    Infinite horizon forest game adapter.

    In this version:
    - Players start at (0, 0)
    - Each stage: leader moves, then follower moves
    - Players collect resources when they enter a cell
    - Game continues indefinitely (controlled by discount factor)
    - State space is just grid positions (width × height)²

    Parameters:
    -----------
    forest_map : np.ndarray
        3D array of shape (width, height, 2) where forest_map[x, y] = [wood, fruit]
    leader_start : Tuple[int, int]
        Leader starting position
    follower_start : Tuple[int, int]
        Follower starting position
    """

    def __init__(self,
                 forest_map: np.ndarray,
                 leader_start: Tuple[int, int] = (0, 0),
                 follower_start: Tuple[int, int] = (0, 0)):

        assert forest_map.ndim == 3 and forest_map.shape[2] == 2, \
            "forest_map must be shape (width, height, 2)"

        self.forest_map = forest_map
        self.width, self.height = forest_map.shape[0], forest_map.shape[1]
        self.leader_start = leader_start
        self.follower_start = follower_start

        # Enumerate all possible position combinations
        self._all_states = self._enumerate_all_states()
        self._root_state = InfiniteForestState(leader_start, follower_start)

    def _enumerate_all_states(self) -> List[InfiniteForestState]:
        """Enumerate all possible states (all position combinations)."""
        states = []
        for lx in range(self.width):
            for ly in range(self.height):
                for fx in range(self.width):
                    for fy in range(self.height):
                        states.append(InfiniteForestState((lx, ly), (fx, fy)))
        return states

    def _get_valid_actions(self, pos: Tuple[int, int]) -> List[Action]:
        """Get valid actions from a position."""
        x, y = pos
        valid_actions = [Action.STAY]

        if x > 0:
            valid_actions.append(Action.LEFT)
        if x < self.width - 1:
            valid_actions.append(Action.RIGHT)
        if y > 0:
            valid_actions.append(Action.DOWN)
        if y < self.height - 1:
            valid_actions.append(Action.UP)

        return valid_actions

    def _apply_action(self, pos: Tuple[int, int], action: Action) -> Tuple[int, int]:
        """Apply an action to a position, returning new position."""
        dx, dy = action.value
        new_x = max(0, min(self.width - 1, pos[0] + dx))
        new_y = max(0, min(self.height - 1, pos[1] + dy))
        return new_x, new_y

    def _get_cell_resources(self, pos: Tuple[int, int]) -> Tuple[int, int]:
        """Get (wood, fruit) resources at a position."""
        x, y = pos
        return int(self.forest_map[x, y, 0]), int(self.forest_map[x, y, 1])

    # ========== LeaderFirstGameAdapter Interface ==========

    def states(self) -> List[Any]:
        """Return all states (all position combinations)."""
        return self._all_states

    def root(self) -> Any:
        """Return the initial state."""
        return self._root_state

    def A1(self, s: Any) -> List[Any]:
        """Leader actions available at state s."""
        state: InfiniteForestState = s
        return self._get_valid_actions(state.leader_pos)

    def A2(self, s: Any, a1: Any) -> List[Any]:
        """Follower actions available after leader chooses a1."""
        state: InfiniteForestState = s
        # Follower actions depend on their current position
        # (Leader's action doesn't affect follower's available actions in this game)
        return self._get_valid_actions(state.follower_pos)

    def step(self, s: Any, a1: Any, a2: Any) -> Any:
        """Transition function: both players move."""
        state: InfiniteForestState = s
        leader_action: Action = a1
        follower_action: Action = a2

        # Apply actions
        new_leader_pos = self._apply_action(state.leader_pos, leader_action)
        new_follower_pos = self._apply_action(state.follower_pos, follower_action)

        return InfiniteForestState(new_leader_pos, new_follower_pos)

    def reward(self, s: Any, a1: Any, a2: Any) -> Tuple[float, float]:
        """
        Compute stage rewards: (leader_reward, follower_reward).

        IMPORTANT: This must match infinite_epf_value_iteration.py semantics:
        - When leader moves to a cell, BOTH players collect resources there
        - When follower moves to a cell, BOTH players collect resources there
        - Total stage reward = sum of resources collected at both positions

        This means:
        - Leader gets: wood_at_leader_new_pos + wood_at_follower_new_pos
        - Follower gets: fruit_at_leader_new_pos + fruit_at_follower_new_pos
        """
        state: InfiniteForestState = s
        leader_action: Action = a1
        follower_action: Action = a2

        # Leader moves first
        new_leader_pos = self._apply_action(state.leader_pos, leader_action)
        wood_at_L2, fruit_at_L2 = self._get_cell_resources(new_leader_pos)

        # Follower moves second
        new_follower_pos = self._apply_action(state.follower_pos, follower_action)
        wood_at_F2, fruit_at_F2 = self._get_cell_resources(new_follower_pos)

        # Both players collect at both positions (matches infinite_epf_value_iteration.py)
        leader_total_reward = wood_at_L2 + wood_at_F2
        follower_total_reward = fruit_at_L2 + fruit_at_F2

        return (float(leader_total_reward), float(follower_total_reward))

    # ========== Helper Methods ==========

    def print_forest_map(self):
        """Print the forest map."""
        print("\nForest Map (Wood, Fruit):")
        print("=" * 40)
        for y in range(self.height - 1, -1, -1):
            row_str = f"y={y}: "
            for x in range(self.width):
                wood, fruit = self._get_cell_resources((x, y))
                row_str += f"({wood:2d},{fruit:2d}) "
            print(row_str)
        print("    " + "".join([f" x={x}   " for x in range(self.width)]))
        print("=" * 40)

    def print_state_info(self, s: Any):
        """Print information about a state."""
        state: InfiniteForestState = s
        print(f"State: {state}")
        wood_L, fruit_L = self._get_cell_resources(state.leader_pos)
        wood_F, fruit_F = self._get_cell_resources(state.follower_pos)
        print(f"  Leader at {state.leader_pos}: Wood={wood_L}, Fruit={fruit_L}")
        print(f"  Follower at {state.follower_pos}: Wood={wood_F}, Fruit={fruit_F}")


def create_infinite_forest_from_quickstart() -> InfiniteForestGameAdapter:
    """
    Create the infinite horizon forest game with the map from quick_start.ipynb.

    Forest map:
        [[5, 2], [3, 8], [7, 1]]
        [[2, 9], [8, 3], [4, 6]]
        [[6, 1], [1, 7], [9, 4]]
    """
    forest_map = np.array([
        [[5, 2], [3, 8], [7, 1]],
        [[2, 9], [8, 3], [4, 6]],
        [[6, 1], [1, 7], [9, 4]]
    ])

    return InfiniteForestGameAdapter(
        forest_map=forest_map,
        leader_start=(0, 0),
        follower_start=(0, 0)
    )


if __name__ == "__main__":
    print("=" * 80)
    print("Infinite Horizon Forest Game Adapter Demo")
    print("=" * 80)

    adapter = create_infinite_forest_from_quickstart()

    print(f"\nGrid size: {adapter.width} × {adapter.height}")
    print(f"Total states (position combinations): {len(adapter.states())}")
    print(f"Root state: {adapter.root()}")

    adapter.print_forest_map()

    # Test adapter interface
    root = adapter.root()
    print(f"\nTesting adapter at root state:")
    adapter.print_state_info(root)

    print(f"\nLeader actions: {adapter.A1(root)}")

    # Test a transition
    a1 = Action.RIGHT
    a2 = Action.UP
    print(f"\nLeader chooses: {a1}")
    print(f"Follower chooses: {a2}")

    reward = adapter.reward(root, a1, a2)
    print(f"Stage reward: Leader (wood)={reward[0]}, Follower (fruit)={reward[1]}")

    next_state = adapter.step(root, a1, a2)
    print(f"\nNext state:")
    adapter.print_state_info(next_state)

    print("\n" + "=" * 80)
    print("Adapter test completed successfully!")
    print("=" * 80)
