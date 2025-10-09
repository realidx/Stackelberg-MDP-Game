import numpy as np
from typing import Tuple, List, Dict, Optional, Set
from dataclasses import dataclass
from enum import Enum
import matplotlib.pyplot as plt


class Action(Enum):
    UP = (0, 1)
    DOWN = (0, -1)
    LEFT = (-1, 0)
    RIGHT = (1, 0)
    STAY = (0, 0)


@dataclass
class Cell:
    wood: int
    fruit: int

    def __repr__(self):
        return f"Cell(W:{self.wood}, F:{self.fruit})"


@dataclass(frozen=True)
class GameState:
    leader_pos: Tuple[int, int]
    follower_pos: Tuple[int, int]
    leader_steps_left: int
    follower_steps_left: int
    leader_total_wood: int = 0
    follower_total_fruit: int = 0
    turn: Optional[bool] = None  # True = leader's turn, False = follower's turn, None = simultaneous

    def is_terminal(self) -> bool:
        """Game ends when both players have no steps left"""
        return self.leader_steps_left <= 0 and self.follower_steps_left <= 0

    def is_leader_turn(self) -> bool:
        return self.turn is True

    def is_follower_turn(self) -> bool:
        return self.turn is False

    def get_current_player_pos(self) -> Tuple[int, int]:
        if self.is_leader_turn():
            return self.leader_pos
        elif self.is_follower_turn():
            return self.follower_pos
        else:
            raise ValueError("Cannot determine current player position in simultaneous game")

    def get_current_player_steps_left(self) -> int:
        if self.is_leader_turn():
            return self.leader_steps_left
        elif self.is_follower_turn():
            return self.follower_steps_left
        else:
            raise ValueError("Cannot determine current player steps in simultaneous game")

    def to_key(self) -> Tuple:
        return (self.leader_pos, self.follower_pos,
                self.leader_steps_left, self.follower_steps_left,
                self.leader_total_wood, self.follower_total_fruit, self.turn)

    @classmethod
    def from_key(cls, key: Tuple):
        """Create GameState from a key tuple"""
        return cls(
            leader_pos=key[0],
            follower_pos=key[1],
            leader_steps_left=key[2],
            follower_steps_left=key[3],
            leader_total_wood=key[4],
            follower_total_fruit=key[5],
            turn=key[6]
        )


class ForestCollectionMDP:
    """
    Turn-based Stackelberg MDP for forest resource collection game

    Leader wants wood, follower wants fruit.
    Players alternate turns in a sequential game structure.
    Leader can commit to threat strategies that punish uncooperative followers.
    """

    def __init__(self,
                 grid_size: Tuple[int, int],
                 forest_map: Optional[np.ndarray] = None,
                 leader_start: Tuple[int, int] = (0, 0),
                 follower_start: Tuple[int, int] = (0, 0),
                 max_steps_leader: int = 10,
                 max_steps_follower: int = 10,
                 leader_starts_first: bool = True):

        self.width, self.height = grid_size
        self.leader_start = leader_start
        self.follower_start = follower_start
        self.max_steps_leader = max_steps_leader
        self.max_steps_follower = max_steps_follower
        self.leader_starts_first = leader_starts_first

        if forest_map is not None:
            assert forest_map.shape == (self.width, self.height,
                                        2), "Forest map should be (width, height, 2) for wood and fruit"
            self.forest_map = forest_map
        else:
            self.forest_map = self._generate_random_forest()

    def _generate_random_forest(self) -> np.ndarray:
        """Generate a random forest with wood and fruit distributions"""
        np.random.seed(20)  # For reproducibility
        forest = np.zeros((self.width, self.height, 2), dtype=int)

        # Generate wood (leader's resource)
        forest[:, :, 0] = np.random.randint(0, 10, (self.width, self.height))

        # Generate fruit (follower's resource) - sometimes inversely correlated with wood
        forest[:, :, 1] = np.random.randint(0, 10, (self.width, self.height))

        # Create some high-value cells for both resources
        for _ in range(3):
            x, y = np.random.randint(0, self.width), np.random.randint(0, self.height)
            forest[x, y, 0] = np.random.randint(15, 25)  # High wood

        for _ in range(3):
            x, y = np.random.randint(0, self.width), np.random.randint(0, self.height)
            forest[x, y, 1] = np.random.randint(15, 25)  # High fruit

        # Create some conflict areas (high wood, low fruit) and (low wood, high fruit)
        for _ in range(2):
            x, y = np.random.randint(0, self.width), np.random.randint(0, self.height)
            forest[x, y, 0] = np.random.randint(12, 20)  # High wood
            forest[x, y, 1] = np.random.randint(0, 3)  # Low fruit

        for _ in range(2):
            x, y = np.random.randint(0, self.width), np.random.randint(0, self.height)
            forest[x, y, 0] = np.random.randint(0, 3)  # Low wood
            forest[x, y, 1] = np.random.randint(12, 20)  # High fruit

        return forest

    def get_initial_state(self, leader_starts: Optional[bool] = None) -> GameState:
        if leader_starts is None:
            leader_starts = self.leader_starts_first

        return GameState(
            leader_pos=self.leader_start,
            follower_pos=self.follower_start,
            leader_steps_left=self.max_steps_leader,
            follower_steps_left=self.max_steps_follower,
            turn=leader_starts  # True = leader's turn, False = follower's turn
        )

    def get_valid_actions(self, pos: Tuple[int, int]) -> List[Action]:
        x, y = pos
        valid_actions = [Action.STAY]

        if x > 0: valid_actions.append(Action.LEFT)
        if x < self.width - 1: valid_actions.append(Action.RIGHT)
        if y > 0: valid_actions.append(Action.DOWN)
        if y < self.height - 1: valid_actions.append(Action.UP)

        return valid_actions

    def is_valid_action(self, state: GameState, action: Action) -> bool:
        """Check if an action is valid in the given state"""
        if state.is_terminal():
            return False
        
        current_pos = state.get_current_player_pos()
        valid_actions = self.get_valid_actions(current_pos)
        return action in valid_actions

    def apply_action(self, pos: Tuple[int, int], action: Action) -> Tuple[int, int]:
        dx, dy = action.value
        new_x = max(0, min(self.width - 1, pos[0] + dx))
        new_y = max(0, min(self.height - 1, pos[1] + dy))
        return new_x, new_y

    def get_cell_rewards(self, pos: Tuple[int, int]) -> Tuple[int, int]:
        x, y = pos
        return int(self.forest_map[x, y, 0]), int(self.forest_map[x, y, 1])

    def transition(self, state: GameState, action: Action) -> GameState:
        if state.is_terminal():
            return state

        if state.turn is None:
            raise ValueError("Cannot transition: turn is not defined (use sequential mode)")

        if state.is_leader_turn():
            # Leader's turn
            if state.leader_steps_left <= 0:
                # Leader has no steps left, skip to follower
                return GameState(
                    leader_pos=state.leader_pos,
                    follower_pos=state.follower_pos,
                    leader_steps_left=state.leader_steps_left,
                    follower_steps_left=state.follower_steps_left,
                    leader_total_wood=state.leader_total_wood,
                    follower_total_fruit=state.follower_total_fruit,
                    turn=False  # Switch to follower
                )

            new_leader_pos = self.apply_action(state.leader_pos, action)
            leader_wood, fruits = self.get_cell_rewards(new_leader_pos)

            new_state = GameState(
                leader_pos=new_leader_pos,
                follower_pos=state.follower_pos,
                leader_steps_left=state.leader_steps_left - 1,
                follower_steps_left=state.follower_steps_left,
                leader_total_wood=state.leader_total_wood + leader_wood,
                follower_total_fruit=state.follower_total_fruit + fruits,
                turn=False  # Switch to follower's turn
            )

        else:
            # Follower's turn
            if state.follower_steps_left <= 0:
                # Follower has no steps left, skip to leader
                return GameState(
                    leader_pos=state.leader_pos,
                    follower_pos=state.follower_pos,
                    leader_steps_left=state.leader_steps_left,
                    follower_steps_left=state.follower_steps_left,
                    leader_total_wood=state.leader_total_wood,
                    follower_total_fruit=state.follower_total_fruit,
                    turn=True  # Switch to leader
                )

            new_follower_pos = self.apply_action(state.follower_pos, action)
            woods, follower_fruit = self.get_cell_rewards(new_follower_pos)

            new_state = GameState(
                leader_pos=state.leader_pos,
                follower_pos=new_follower_pos,
                leader_steps_left=state.leader_steps_left,
                follower_steps_left=state.follower_steps_left - 1,
                leader_total_wood=state.leader_total_wood + woods,
                follower_total_fruit=state.follower_total_fruit + follower_fruit,
                turn=True  # Switch to leader's turn
            )

        return new_state

    def get_leader_reward(self, state: GameState) -> float:
        """Leader's reward is total wood collected"""
        return float(state.leader_total_wood)

    def get_follower_reward(self, state: GameState) -> float:
        """Follower's reward is total fruit collected"""
        return float(state.follower_total_fruit)

    def get_current_player_valid_actions(self, state: GameState) -> List[Action]:
        if state.is_terminal():
            return []

        # *** CORRECTED LOGIC ***
        # If a player has no steps, their only action is to STAY (pass the turn)
        if state.get_current_player_steps_left() <= 0:
            return [Action.STAY]

        return self.get_valid_actions(state.get_current_player_pos())

    def visualize_forest(self, state: Optional[GameState] = None,
                         show_players: bool = True, title_suffix: str = ""):
        """Visualize the forest map with optional player positions"""
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        # Wood distribution
        wood_map = self.forest_map[:, :, 0].T
        im1 = axes[0].imshow(wood_map, cmap='YlOrBr', origin='lower')
        axes[0].set_title(f'Wood Distribution (Leader Resource) {title_suffix}')
        axes[0].set_xlabel('X coordinate')
        axes[0].set_ylabel('Y coordinate')

        # Add text annotations for wood values
        for i in range(self.width):
            for j in range(self.height):
                axes[0].text(i, j, f'{wood_map[j, i]:.0f}',
                             ha='center', va='center', fontsize=8,
                             color='white' if wood_map[j, i] > 10 else 'black')

        plt.colorbar(im1, ax=axes[0])

        # Fruit distribution
        fruit_map = self.forest_map[:, :, 1].T
        im2 = axes[1].imshow(fruit_map, cmap='Reds', origin='lower')
        axes[1].set_title(f'Fruit Distribution (Follower Resource) {title_suffix}')
        axes[1].set_xlabel('X coordinate')
        axes[1].set_ylabel('Y coordinate')

        # Add text annotations for fruit values
        for i in range(self.width):
            for j in range(self.height):
                axes[1].text(i, j, f'{fruit_map[j, i]:.0f}',
                             ha='center', va='center', fontsize=8,
                             color='white' if fruit_map[j, i] > 10 else 'black')

        plt.colorbar(im2, ax=axes[1])

        # Show player positions if provided
        if show_players:
            if state is not None:
                # Current positions
                axes[0].plot(state.leader_pos[0], state.leader_pos[1], 'bo',
                             markersize=12, label=f'Leader (Turn: {state.is_leader_turn()})')
                axes[1].plot(state.follower_pos[0], state.follower_pos[1], 'go',
                             markersize=12, label=f'Follower (Turn: {state.is_follower_turn()})')

                # Show whose turn it is with special marker
                if state.is_leader_turn():
                    axes[0].plot(state.leader_pos[0], state.leader_pos[1], 'y*',
                                 markersize=20, label='Current Player')
                elif state.is_follower_turn():
                    axes[1].plot(state.follower_pos[0], state.follower_pos[1], 'y*',
                                 markersize=20, label='Current Player')
            else:
                # Starting positions
                axes[0].plot(self.leader_start[0], self.leader_start[1], 'bo',
                             markersize=10, label='Leader Start')
                axes[1].plot(self.follower_start[0], self.follower_start[1], 'go',
                             markersize=10, label='Follower Start')

        axes[0].legend()
        axes[1].legend()
        plt.tight_layout()
        plt.show()