"""
Enforceable Payoff Frontier (EPF) Solver for Forest Collection Game

This implements the SEFCE algorithm using EPFs as described in the Function Approximation paper.
Key features:
1. Computes piecewise linear concave EPFs for each game state
2. Handles mixed strategies (at most 2 children per node)
3. Implements left truncation for incentive compatibility
4. Supports both pure and mixed commitment strategies
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, field
import matplotlib.pyplot as plt
import os

from src.forest_game import ForestCollectionMDP, GameState, Action

@dataclass
class EPFPoint:
    follower_payoff: float
    leader_payoff: float
    source_epf: Optional['EPF'] = None
    def __repr__(self):
        return f"({self.follower_payoff:.2f}, {self.leader_payoff:.2f})"
    # Use a tuple for hashing/equality to ignore the source_epf reference
    def __eq__(self, other):
        return (isinstance(other, EPFPoint) and
                self.follower_payoff == other.follower_payoff and
                self.leader_payoff == other.leader_payoff)
    def __hash__(self):
        return hash((self.follower_payoff, self.leader_payoff))
    def __lt__(self, other):
        return self.follower_payoff < other.follower_payoff


class EPF:
    def __init__(self, points: List[EPFPoint] = None):
        self.points = sorted(points or [], key=lambda p: p.follower_payoff)
        self.left_truncate_threshold = float('-inf')
        self.interpolation_source_point: Optional[EPFPoint] = None

    def truncate(self, threshold: float) -> 'EPF':
        """
        Truncates the EPF. If interpolation occurs, it stores the
        unenforceable point that was used to create the new boundary point.
        """
        if not self.points or threshold == float('-inf'):
            return EPF(self.points.copy())

        left_points = [p for p in self.points if p.follower_payoff < threshold]
        right_points = [p for p in self.points if p.follower_payoff >= threshold]

        if not right_points:
            return EPF()  # No enforceable outcomes, return an empty EPF.

        truncated_points = right_points
        interpolation_source = None

        if left_points:
            # This is the point that will be truncated but is needed for interpolation
            rightmost_left = max(left_points, key=lambda p: p.follower_payoff)
            leftmost_right = min(right_points, key=lambda p: p.follower_payoff)

            if rightmost_left.follower_payoff != leftmost_right.follower_payoff:
                # Ensure t is within [0, 1] to handle floating point inaccuracies
                t = (threshold - rightmost_left.follower_payoff) / (
                            leftmost_right.follower_payoff - rightmost_left.follower_payoff)
                if 0 <= t <= 1:
                    interpolated_leader_payoff = rightmost_left.leader_payoff + t * (
                                leftmost_right.leader_payoff - rightmost_left.leader_payoff)

                    # This is the new boundary point of the enforceable set
                    interpolated_point = EPFPoint(threshold, interpolated_leader_payoff)
                    truncated_points.insert(0, interpolated_point)

                    # --- YOUR KEY INSIGHT: STORE THE SOURCE POINT ---
                    interpolation_source = rightmost_left

        new_epf = EPF(truncated_points)
        new_epf.interpolation_source_point = interpolation_source
        return new_epf

    def get_maximum_point(self) -> Tuple[float, float]:
        if not self.points:
            return (0.0, 0.0)
        # The check against left_truncate_threshold is only for internal use during calculation.
        # For visualization of a final EPF, we just find the max point.
        max_point = max(self.points, key=lambda p: p.leader_payoff)
        return (max_point.follower_payoff, max_point.leader_payoff)

    def upper_concave_envelope(self) -> 'EPF':
        """Compute upper concave envelope and correctly propagate interpolation sources."""
        if len(self.points) <= 1:
            new_epf = EPF(self.points.copy())
            # If the envelope is just one point, check if it came from an interpolated source
            if len(self.points) == 1 and self.points[0].source_epf:
                new_epf.interpolation_source_point = self.points[0].source_epf.interpolation_source_point
            return new_epf

        # Build a dictionary to handle duplicate follower payoffs, keeping the best leader payoff
        points_dict = {}
        for p in self.points:
            if p.follower_payoff not in points_dict or p.leader_payoff > points_dict[p.follower_payoff].leader_payoff:
                points_dict[p.follower_payoff] = p

        unique_points = sorted(points_dict.values())

        if len(unique_points) <= 1:
            # Re-check after unique filtering
            new_epf = EPF(unique_points)
            if len(unique_points) == 1 and unique_points[0].source_epf:
                new_epf.interpolation_source_point = unique_points[0].source_epf.interpolation_source_point
            return new_epf

        envelope_points = [unique_points[0]]
        for i in range(1, len(unique_points)):
            current_point = unique_points[i]
            while len(envelope_points) >= 2:
                if self._violates_concavity(envelope_points[-2], envelope_points[-1], current_point):
                    envelope_points.pop()
                else:
                    break
            envelope_points.append(current_point)

        new_epf = EPF(envelope_points)
        # Check if the optimal point of the new envelope came from a truncated EPF
        if new_epf.points:
            _, max_leader_payoff = new_epf.get_maximum_point()
            for p in new_epf.points:
                if p.leader_payoff == max_leader_payoff and p.source_epf:
                    new_epf.interpolation_source_point = p.source_epf.interpolation_source_point
                    break
        return new_epf

    def _violates_concavity(self, p1: EPFPoint, p2: EPFPoint, p3: EPFPoint) -> bool:
        if p3.follower_payoff == p1.follower_payoff: return False
        t = (p2.follower_payoff - p1.follower_payoff) / (p3.follower_payoff - p1.follower_payoff)
        expected = p1.leader_payoff + t * (p3.leader_payoff - p1.leader_payoff)
        return p2.leader_payoff < expected - 1e-9

    def simplify(self, tolerance: float = 1e-9) -> 'EPF':
        """
        Removes redundant co-linear points from the EPF, keeping only the vertices.
        """
        if len(self.points) <= 2:
            return EPF(self.points.copy())

        simplified_points = [self.points[0]]
        for i in range(1, len(self.points) - 1):
            p1, p2, p3 = self.points[i - 1], self.points[i], self.points[i + 1]
            cross_product = (p2.leader_payoff - p1.leader_payoff) * (p3.follower_payoff - p2.follower_payoff) - \
                            (p3.leader_payoff - p2.leader_payoff) * (p2.follower_payoff - p1.follower_payoff)
            if abs(cross_product) > tolerance:
                simplified_points.append(p2)
        simplified_points.append(self.points[-1])
        return EPF(simplified_points)


@dataclass
class GameNode:
    state: GameState
    player: int
    node_id: str
    children: Dict[Action, 'GameNode'] = field(default_factory=dict)
    parent: Optional['GameNode'] = None
    epf: Optional[EPF] = None
    is_terminal: bool = False

    def add_child(self, action: Action, child: 'GameNode'):
        self.children[action] = child
        child.parent = self

class ForestEPFSolver:
    def __init__(self, mdp: ForestCollectionMDP, max_depth: int = 15):
        self.mdp = mdp
        self.max_depth = max_depth
        self.game_tree = None
        self.state_to_node = {}
        self.node_counter = 0

    def solve(self, initial_state: GameState) -> Tuple[float, float, List[Action]]:
        print("Building game tree...")
        self.game_tree = self._build_tree(initial_state, 0)
        print(f"Game tree built with {self.node_counter} nodes.")

        print("Computing EPFs (Phase 1)...")
        self._compute_epfs(self.game_tree)

        # (Strategy extraction is simplified and not the focus of the bug)
        mu2_opt, u1_opt = self.game_tree.epf.get_maximum_point()
        print(f"Optimal solution: Leader={u1_opt:.2f}, Follower={mu2_opt:.2f}")
        return u1_opt, mu2_opt, []

    def _build_tree(self, state: GameState, depth: int) -> GameNode:
        state_key = state.to_key()
        is_terminal = state.is_terminal() or depth >= self.max_depth
        if not is_terminal and state_key in self.state_to_node: return self.state_to_node[state_key]

        current_player = 0 if state.is_leader_turn() else 1
        node_id = f"node_{self.node_counter}"; self.node_counter += 1
        node = GameNode(state=state, player=current_player, node_id=node_id, is_terminal=is_terminal)
        if not is_terminal: self.state_to_node[state_key] = node

        if is_terminal:
            node.epf = EPF([EPFPoint(self.mdp.get_follower_reward(state), self.mdp.get_leader_reward(state))])
            return node

        valid_actions = self.mdp.get_current_player_valid_actions(state)
        for action in valid_actions:
            child = self._build_tree(self.mdp.transition(state, action), depth + 1)
            node.add_child(action, child)
        return node

    def _compute_epfs(self, node: GameNode):
        if node.is_terminal: return
        for child in node.children.values(): self._compute_epfs(child)
        if node.player == 0: node.epf = self._compute_leader_epf(node)
        else: node.epf = self._compute_follower_epf(node)

    @staticmethod
    def _compute_leader_epf(node: GameNode) -> EPF:
        if not node.children: return EPF()
        all_points = [p for child in node.children.values() if child.epf for p in child.epf.points]
        return EPF(all_points).upper_concave_envelope()

    @staticmethod
    def _compute_follower_epf(node: GameNode) -> EPF:
        # Follower node: take UCE across follower actions first, then apply truncation
        if not node.children:
            return EPF()

        # Collect child EPFs for each follower action
        children_epfs = {action: child.epf for action, child in node.children.items() if child.epf}
        if not children_epfs:
            return EPF()

        # Step 1: Upper concave envelope across follower actions (no truncation yet)
        merged_points = []
        for epf in children_epfs.values():
            merged_points.extend(epf.points)
        follower_env = EPF(merged_points).upper_concave_envelope()

        # Step 2: Compute a single IC threshold = max over follower actions of their minimal follower payoff
        min_utils = [
            min((p.follower_payoff for p in epf.points), default=float('-inf'))
            for epf in children_epfs.values()
        ]
        tau = max(min_utils) if min_utils else float('-inf')

        # Step 3: Truncate the follower envelope at the IC threshold
        return follower_env.truncate(tau)

    def visualize_epf(self, node: GameNode, title: str = "EPF", save_path: Optional[str] = None):
        if not node or not node.epf or not node.epf.points: return
        fig, ax = plt.subplots(figsize=(10, 6))

        points = node.epf.points
        ax.plot([p.follower_payoff for p in points], [p.leader_payoff for p in points], 'b-o', label='EPF Segment')

        ax.set_xlabel('Follower Payoff (μ)'); ax.set_ylabel('Leader Payoff (u)'); ax.set_title(title); ax.grid(True)

        mu2_opt, u1_opt = node.epf.get_maximum_point()
        ax.plot(mu2_opt, u1_opt, 'ro', markersize=12, label=f'Optimal: ({u1_opt:.2f}, {mu2_opt:.2f})')
        ax.legend()

        if save_path: plt.savefig(save_path); plt.close(fig)
        else: plt.show()

    def visualize_and_save_all_epfs(self, output_folder: str = "epf_visualizations"):
        if not self.game_tree: print("No game tree built."); return
        os.makedirs(output_folder, exist_ok=True)
        print(f"Saving EPF visualizations to '{output_folder}/'...")
        self._recursive_save_epf(self.game_tree, output_folder, 0)
        print("Finished saving visualizations.")

    def _recursive_save_epf(self, node: GameNode, folder: str, depth: int):
        if not node: return

        # Visualize the current node's EPF *before* recursing
        player = "Leader" if node.player == 0 else "Follower"
        term = "_Terminal" if node.is_terminal else ""
        title = f"EPF for {node.node_id} | Depth: {depth} | Player: {player}{term}"
        fname = f"depth-{depth}_{player.lower()}{term.lower()}_{node.node_id}.png"
        self.visualize_epf(node, title=title, save_path=os.path.join(folder, fname))

        for child in node.children.values():
            self._recursive_save_epf(child, folder, depth + 1)
