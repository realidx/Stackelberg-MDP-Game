"""
Forest Game Adapter for Generic EPF Solver

This adapter wraps the ForestCollectionMDP to work with the GenericLeaderFirstEPF solver.

The adapter converts the alternating-turn forest game into the leader-first two-move stage
format required by the generic solver:
- Each "stage" consists of: leader moves -> follower observes and responds
- States track positions and steps remaining (not cumulative rewards, which are stage rewards)
- Rewards are per-stage payoffs (resources collected in that two-move stage)
"""

from typing import List, Tuple, Any, Optional
from dataclasses import dataclass

from src.forest_game import ForestCollectionMDP, GameState, Action
from src.solvers.generic_leader_first_epf import LeaderFirstGameAdapter


@dataclass(frozen=True)
class ForestStateKey:
    """
    Minimal state representation for the forest game.

    For the generic solver, we only need to track:
    - Player positions
    - Steps remaining for each player

    We DON'T track cumulative rewards because those are returned as stage rewards.
    """
    leader_pos: Tuple[int, int]
    follower_pos: Tuple[int, int]
    leader_steps_left: int
    follower_steps_left: int

    def __str__(self):
        return f"L{self.leader_pos}_F{self.follower_pos}_LS{self.leader_steps_left}_FS{self.follower_steps_left}"


class ForestGameAdapter(LeaderFirstGameAdapter):
    """
    Adapter for ForestCollectionMDP to work with GenericLeaderFirstEPF solver.

    This adapter implements leader-first two-move stages:
    1. Leader chooses action a1 (moves and collects wood)
    2. Follower observes a1 and chooses action a2 (moves and collects fruit)
    3. State transitions to new positions with decremented step counts
    4. Stage reward = (wood_collected, fruit_collected) in this two-move stage

    Parameters:
    -----------
    forest_game : ForestCollectionMDP
        The underlying forest collection game
    enumerate_all_states : bool
        If True, enumerate all reachable states upfront (can be expensive for large games)
        If False, only enumerate states on-demand during solving
    """

    def __init__(self,
                 forest_game: ForestCollectionMDP,
                 enumerate_all_states: bool = False):
        self.game = forest_game
        self._root_state_key = self._to_state_key(forest_game.get_initial_state(leader_starts=True))

        if enumerate_all_states:
            self._all_states = self._enumerate_reachable_states()
        else:
            self._all_states = None

    def _to_state_key(self, game_state: GameState) -> ForestStateKey:
        """Convert GameState to minimal ForestStateKey."""
        return ForestStateKey(
            leader_pos=game_state.leader_pos,
            follower_pos=game_state.follower_pos,
            leader_steps_left=game_state.leader_steps_left,
            follower_steps_left=game_state.follower_steps_left
        )

    def _to_game_state(self, state_key: ForestStateKey, turn: bool = True) -> GameState:
        """Convert ForestStateKey back to GameState for game logic."""
        return GameState(
            leader_pos=state_key.leader_pos,
            follower_pos=state_key.follower_pos,
            leader_steps_left=state_key.leader_steps_left,
            follower_steps_left=state_key.follower_steps_left,
            leader_total_wood=0,  # Not tracked in state key
            follower_total_fruit=0,  # Not tracked in state key
            turn=turn
        )

    def _enumerate_reachable_states(self) -> List[ForestStateKey]:
        """
        Enumerate all reachable states from the root.
        Warning: This can be expensive for large grids or many steps.
        """
        visited = set()
        queue = [self._root_state_key]
        visited.add(self._root_state_key)
        states = [self._root_state_key]

        while queue:
            s = queue.pop(0)

            # Try all leader actions
            for a1 in self.A1(s):
                # Try all follower actions
                for a2 in self.A2(s, a1):
                    s_next = self.step(s, a1, a2)

                    if s_next not in visited:
                        visited.add(s_next)
                        queue.append(s_next)
                        states.append(s_next)

        return states

    # ========== LeaderFirstGameAdapter Interface ==========

    def states(self) -> List[Any]:
        """Return all states in the game."""
        if self._all_states is not None:
            return self._all_states
        else:
            # If not pre-enumerated, enumerate on demand
            # (Cached after first call)
            self._all_states = self._enumerate_reachable_states()
            return self._all_states

    def root(self) -> Any:
        """Return the initial state."""
        return self._root_state_key

    def A1(self, s: Any) -> List[Any]:
        """
        Leader actions available at state s.

        Returns list of Actions (UP, DOWN, LEFT, RIGHT, STAY).
        """
        state_key: ForestStateKey = s

        # If leader has no steps left, they can only STAY (pass)
        if state_key.leader_steps_left <= 0:
            return [Action.STAY]

        # Otherwise, get valid actions based on position
        game_state = self._to_game_state(state_key, turn=True)
        return self.game.get_valid_actions(game_state.leader_pos)

    def A2(self, s: Any, a1: Any) -> List[Any]:
        """
        Follower actions available after leader chooses a1 at state s.

        Returns list of Actions (UP, DOWN, LEFT, RIGHT, STAY).
        """
        state_key: ForestStateKey = s
        leader_action: Action = a1

        # Apply leader's action to get intermediate state
        game_state = self._to_game_state(state_key, turn=True)
        intermediate_state = self.game.transition(game_state, leader_action)

        # If follower has no steps left, they can only STAY (pass)
        if intermediate_state.follower_steps_left <= 0:
            return [Action.STAY]

        # Otherwise, get valid actions based on follower's position
        return self.game.get_valid_actions(intermediate_state.follower_pos)

    def step(self, s: Any, a1: Any, a2: Any) -> Any:
        """
        Transition function: apply leader action a1, then follower action a2.

        Returns the successor state key.
        """
        state_key: ForestStateKey = s
        leader_action: Action = a1
        follower_action: Action = a2

        # Convert to GameState and apply transitions
        game_state = self._to_game_state(state_key, turn=True)

        # Leader moves
        after_leader = self.game.transition(game_state, leader_action)

        # Follower moves
        after_follower = self.game.transition(after_leader, follower_action)

        # Convert back to state key
        return self._to_state_key(after_follower)

    def reward(self, s: Any, a1: Any, a2: Any) -> Tuple[float, float]:
        """
        Compute stage rewards: (leader_reward, follower_reward).

        Returns the resources collected during this two-move stage:
        - leader_reward = wood collected by leader during their move
        - follower_reward = fruit collected by follower during their move

        Note: We ignore cross-collection (leader doesn't collect fruit, follower doesn't collect wood)
        """
        state_key: ForestStateKey = s
        leader_action: Action = a1
        follower_action: Action = a2

        # Apply leader action
        game_state = self._to_game_state(state_key, turn=True)
        after_leader = self.game.transition(game_state, leader_action)

        # Leader's reward: wood collected at their new position
        leader_reward = float(after_leader.leader_total_wood - game_state.leader_total_wood)

        # Apply follower action
        after_follower = self.game.transition(after_leader, follower_action)

        # Follower's reward: fruit collected at their new position
        follower_reward = float(after_follower.follower_total_fruit - after_leader.follower_total_fruit)

        return (leader_reward, follower_reward)

    # ========== Helper Methods ==========

    def print_state_info(self, s: Any):
        """Print information about a state for debugging."""
        state_key: ForestStateKey = s
        print(f"State: {state_key}")
        print(f"  Leader at {state_key.leader_pos}, {state_key.leader_steps_left} steps left")
        print(f"  Follower at {state_key.follower_pos}, {state_key.follower_steps_left} steps left")

        # Show resources at current positions
        wood_L, fruit_L = self.game.get_cell_rewards(state_key.leader_pos)
        wood_F, fruit_F = self.game.get_cell_rewards(state_key.follower_pos)
        print(f"  Leader's cell: Wood={wood_L}, Fruit={fruit_L}")
        print(f"  Follower's cell: Wood={wood_F}, Fruit={fruit_F}")


def create_simple_forest_game(grid_size: Tuple[int, int] = (3, 3),
                               max_steps: int = 3) -> ForestGameAdapter:
    """
    Create a simple forest game for testing.

    Parameters:
    -----------
    grid_size : Tuple[int, int]
        Size of the forest grid (width, height)
    max_steps : int
        Maximum steps for both leader and follower

    Returns:
    --------
    ForestGameAdapter
        Adapter wrapping the forest game
    """
    forest_game = ForestCollectionMDP(
        grid_size=grid_size,
        leader_start=(0, 0),
        follower_start=(0, 0),
        max_steps_leader=max_steps,
        max_steps_follower=max_steps,
        leader_starts_first=True
    )

    return ForestGameAdapter(forest_game, enumerate_all_states=True)


if __name__ == "__main__":
    print("=" * 80)
    print("Forest Game Adapter Demo")
    print("=" * 80)

    # Create a small forest game
    adapter = create_simple_forest_game(grid_size=(2, 2), max_steps=2)

    print(f"\nNumber of reachable states: {len(adapter.states())}")
    print(f"Root state: {adapter.root()}")

    # Test adapter interface
    root = adapter.root()
    adapter.print_state_info(root)

    print(f"\nLeader actions at root: {adapter.A1(root)}")

    # Test a transition
    a1 = Action.RIGHT
    print(f"\nLeader chooses: {a1}")
    print(f"Follower actions after leader={a1}: {adapter.A2(root, a1)}")

    a2 = Action.UP
    print(f"Follower chooses: {a2}")

    reward = adapter.reward(root, a1, a2)
    print(f"Stage reward: Leader={reward[0]}, Follower={reward[1]}")

    next_state = adapter.step(root, a1, a2)
    print(f"\nNext state after (a1={a1}, a2={a2}):")
    adapter.print_state_info(next_state)

    print("\n" + "=" * 80)
    print("Adapter interface test completed successfully!")
    print("=" * 80)
