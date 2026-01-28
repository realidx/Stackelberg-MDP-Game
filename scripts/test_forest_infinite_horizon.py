"""
Test script for Infinite Horizon Forest Game with Generic EPF Solver

This script:
1. Creates a 3x3 forest game with the specific forest map from quick_start.ipynb
2. Uses infinite horizon (no step limits - players can move forever)
3. Solves it using the GenericLeaderFirstEPF solver with discount factors
4. Visualizes the EPF and convergence
"""

import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.forest_game import ForestCollectionMDP
from src.forest_game_adapter import ForestGameAdapter
from src.solvers.generic_leader_first_epf import GenericLeaderFirstEPF


def create_infinite_horizon_forest_game() -> ForestGameAdapter:
    """
    Create the infinite horizon forest game with the specific map from quick_start.ipynb.

    Forest map:
        [[5, 2], [3, 8], [7, 1]]
        [[2, 9], [8, 3], [4, 6]]
        [[6, 1], [1, 7], [9, 4]]

    Where each cell is [wood, fruit].

    For infinite horizon: set max_steps to a large number (effectively unlimited).
    The discount factor γ will control the effective horizon.
    """

    # Define the forest map from quick_start.ipynb
    forest_map = np.array([
        [[5, 2], [3, 8], [7, 1]],
        [[2, 9], [8, 3], [4, 6]],
        [[6, 1], [1, 7], [9, 4]]
    ])

    # For infinite horizon, we use a large step limit
    # The discount factor will control the effective horizon
    max_steps = 1000  # Effectively infinite

    forest_game = ForestCollectionMDP(
        grid_size=(3, 3),
        forest_map=forest_map,
        leader_start=(0, 0),
        follower_start=(0, 0),
        max_steps_leader=max_steps,
        max_steps_follower=max_steps,
        leader_starts_first=True
    )

    # Don't enumerate all states upfront (too many for infinite horizon)
    return ForestGameAdapter(forest_game, enumerate_all_states=False)


def test_infinite_horizon_forest(
        gamma1: float = 0.9,
        gamma2: float = 0.9,
        max_levels: int = 200,
        tol: float = 1e-9,
        verbose: bool = True):
    """
    Test the generic EPF solver on the infinite horizon forest game.

    Parameters:
    -----------
    gamma1 : float
        Discount factor for leader (wood collector)
    gamma2 : float
        Discount factor for follower (fruit collector)
    max_levels : int
        Maximum iterations for value iteration
    tol : float
        Convergence tolerance
    verbose : bool
        Print detailed output
    """

    print("=" * 80)
    print("Testing Generic EPF Solver on Infinite Horizon Forest Game")
    print("=" * 80)

    # Create the forest game adapter
    print(f"\nCreating infinite horizon forest game:")
    print(f"  Grid size: 3×3")
    print(f"  Max steps: ∞ (effectively unlimited)")

    adapter = create_infinite_horizon_forest_game()

    # Visualize the forest map
    print(f"\nForest map (from quick_start.ipynb):")
    print(f"  Format: (Wood, Fruit) at each cell")
    print()
    for y in range(2, -1, -1):  # Top to bottom
        row_str = f"  y={y}: "
        for x in range(3):
            wood, fruit = adapter.game.get_cell_rewards((x, y))
            row_str += f"({wood:2d},{fruit:2d}) "
        print(row_str)
    print(f"       " + "".join([f" x={x}   " for x in range(3)]))

    print(f"\n  Starting position: (0, 0)")
    wood_start, fruit_start = adapter.game.get_cell_rewards((0, 0))
    print(f"  Starting cell resources: Wood={wood_start}, Fruit={fruit_start}")

    # Create and run the generic solver
    print("\n" + "=" * 80)
    print("Running Generic EPF Solver")
    print("=" * 80)
    print(f"Discount factors: γ1 (leader/wood) = {gamma1}, γ2 (follower/fruit) = {gamma2}")
    print(f"Max iterations: {max_levels}")
    print(f"Convergence tolerance: {tol}")
    print()

    solver = GenericLeaderFirstEPF(
        game=adapter,
        gamma1=gamma1,
        gamma2=gamma2,
        max_den=10**6
    )

    # Solve
    print("Starting value iteration...")
    U_star = solver.solve(max_levels=max_levels, tol=tol, verbose=verbose)

    # Get EPF at root
    root_epf = solver.get_root_epf()

    print(f"\n{'=' * 80}")
    print("EPF Solution at Root State")
    print("=" * 80)
    print(f"Number of points on EPF: {len(root_epf.points)}")

    if len(root_epf.points) <= 20:
        print(f"\nAll EPF Points (follower_payoff, leader_payoff):")
        for i, pt in enumerate(root_epf.points):
            print(f"  Point {i:2d}: Follower={float(pt.follower_payoff):10.4f}, Leader={float(pt.leader_payoff):10.4f}")
    else:
        print(f"\nShowing first 10 and last 10 EPF points:")
        for i in range(min(10, len(root_epf.points))):
            pt = root_epf.points[i]
            print(f"  Point {i:2d}: Follower={float(pt.follower_payoff):10.4f}, Leader={float(pt.leader_payoff):10.4f}")
        if len(root_epf.points) > 20:
            print("  ...")
        for i in range(max(10, len(root_epf.points) - 10), len(root_epf.points)):
            pt = root_epf.points[i]
            print(f"  Point {i:2d}: Follower={float(pt.follower_payoff):10.4f}, Leader={float(pt.leader_payoff):10.4f}")

    # Find the leader-optimal point
    if root_epf.points:
        best_pt = max(root_epf.points, key=lambda p: p.leader_payoff)
        print(f"\n{'=' * 40}")
        print("Leader-optimal point (Stackelberg equilibrium):")
        print(f"  Follower payoff (fruit): {float(best_pt.follower_payoff):10.4f}")
        print(f"  Leader payoff (wood):    {float(best_pt.leader_payoff):10.4f}")
        print("=" * 40)

        # Find the follower-optimal point
        follower_best = max(root_epf.points, key=lambda p: p.follower_payoff)
        print(f"\nFollower-optimal point on EPF:")
        print(f"  Follower payoff (fruit): {float(follower_best.follower_payoff):10.4f}")
        print(f"  Leader payoff (wood):    {float(follower_best.leader_payoff):10.4f}")

        # EPF range
        min_follower = root_epf.points[0]
        max_follower = root_epf.points[-1]
        print(f"\nEPF domain:")
        print(f"  Follower payoff range: [{float(min_follower.follower_payoff):.4f}, {float(max_follower.follower_payoff):.4f}]")
        print(f"  Leader payoff range:   [{float(min_follower.leader_payoff):.4f}, {float(max_follower.leader_payoff):.4f}]")

    # Extract policy
    print(f"\n{'=' * 80}")
    print("Extracted Policies at Root")
    print("=" * 80)

    leader_policy, follower_policy = solver.extract_policy()

    root_state = adapter.root()
    if root_state in leader_policy:
        print(f"\nLeader Policy at root (starting position):")
        for action, prob in sorted(leader_policy[root_state].items(), key=lambda x: -x[1]):
            if prob > 0.001:  # Only show non-negligible probabilities
                print(f"  {action}: {prob:.6f}")

        print(f"\nFollower Policy at root (given leader actions):")
        count = 0
        for (state, leader_action), follower_probs in follower_policy.items():
            if state == root_state:
                print(f"  Given leader chooses {leader_action}:")
                for follower_action, prob in sorted(follower_probs.items(), key=lambda x: -x[1]):
                    if prob > 0.001:  # Only show non-negligible probabilities
                        print(f"    {follower_action}: {prob:.6f}")
                count += 1
                if count >= 5:  # Limit output
                    print("    ...")
                    break

    # Convergence history
    print(f"\n{'=' * 80}")
    print("Convergence History")
    print("=" * 80)

    history = solver.convergence_history_for_state(root_state)
    print(f"\nNumber of iterations: {len(history)}")
    if history[-1]['delta'] is not None:
        print(f"Final convergence delta: {history[-1]['delta']:.2e}")

    print(f"\nFirst 5 iterations:")
    for record in history[:5]:
        delta_str = f"{record['delta']:.2e}" if record['delta'] is not None else "N/A"
        print(f"  Iteration {record['iter']:3d}: Δ = {delta_str:>10s}, Points = {len(record['points']):3d}")

    if len(history) > 10:
        print("  ...")

    print(f"\nLast 5 iterations:")
    for record in history[-5:]:
        delta_str = f"{record['delta']:.2e}" if record['delta'] is not None else "N/A"
        print(f"  Iteration {record['iter']:3d}: Δ = {delta_str:>10s}, Points = {len(record['points']):3d}")

    return solver, adapter, history


def visualize_infinite_horizon_epf(solver, adapter, save_path: str = None):
    """Visualize the EPF for the infinite horizon forest game."""
    print(f"\n{'=' * 80}")
    print("Visualizing Infinite Horizon Forest EPF")
    print("=" * 80)

    root_state = adapter.root()
    history = solver.convergence_history_for_state(root_state)

    # Create figure with 3 subplots
    fig = plt.figure(figsize=(18, 5))

    # Plot 1: Final EPF
    ax1 = plt.subplot(1, 3, 1)
    final_points = history[-1]['points']
    if final_points:
        x = [p[0] for p in final_points]
        y = [p[1] for p in final_points]
        ax1.plot(x, y, 'bo-', linewidth=2, markersize=4, label=f"EPF (Iter {history[-1]['iter']})")

        # Highlight extremes
        if len(x) > 1:
            ax1.plot(x[0], y[0], 'gs', markersize=10, label=f"Min Follower", zorder=5)
            ax1.plot(x[-1], y[-1], 'rs', markersize=10, label=f"Max Follower", zorder=5)

            # Leader optimal
            max_leader_idx = y.index(max(y))
            ax1.plot(x[max_leader_idx], y[max_leader_idx], 'md', markersize=12,
                    label=f"Leader Optimal", zorder=5)

    ax1.set_xlabel("Follower Payoff (Fruit)", fontsize=11)
    ax1.set_ylabel("Leader Payoff (Wood)", fontsize=11)
    ax1.set_title("Final EPF - Infinite Horizon Forest Game", fontsize=12, fontweight='bold')
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.3)

    # Plot 2: EPF Convergence (every 10th iteration)
    ax2 = plt.subplot(1, 3, 2)
    step = max(1, len(history) // 10)
    for i, record in enumerate(history[::step]):
        points = record['points']
        if points:
            x = [p[0] for p in points]
            y = [p[1] for p in points]
            alpha = 0.3 + 0.5 * (i / max(1, len(history[::step]) - 1))
            ax2.plot(x, y, 'o-', alpha=alpha, linewidth=1, markersize=3,
                    label=f"Iter {record['iter']}")

    # Highlight final
    if final_points:
        x = [p[0] for p in final_points]
        y = [p[1] for p in final_points]
        ax2.plot(x, y, 'ro-', linewidth=2, markersize=5, label=f"Final (Iter {history[-1]['iter']})")

    ax2.set_xlabel("Follower Payoff (Fruit)", fontsize=11)
    ax2.set_ylabel("Leader Payoff (Wood)", fontsize=11)
    ax2.set_title("EPF Convergence Over Iterations", fontsize=12, fontweight='bold')
    ax2.legend(fontsize=7, ncol=2)
    ax2.grid(True, alpha=0.3)

    # Plot 3: Convergence delta
    ax3 = plt.subplot(1, 3, 3)
    iterations = [r['iter'] for r in history if r['delta'] is not None]
    deltas = [r['delta'] for r in history if r['delta'] is not None]

    if deltas:
        ax3.semilogy(iterations, deltas, 'b-o', markersize=4, linewidth=1.5)
        ax3.set_xlabel("Iteration", fontsize=11)
        ax3.set_ylabel("Max Δ (sup-norm)", fontsize=11)
        ax3.set_title("Convergence Rate", fontsize=12, fontweight='bold')
        ax3.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved EPF plot to: {save_path}")
    else:
        plt.show()

    return fig


if __name__ == "__main__":
    print("=" * 80)
    print("INFINITE HORIZON FOREST GAME WITH GENERIC EPF SOLVER")
    print("=" * 80)
    print("\nUsing the forest map from quick_start.ipynb:")
    print("  [[5, 2], [3, 8], [7, 1]]")
    print("  [[2, 9], [8, 3], [4, 6]]")
    print("  [[6, 1], [1, 7], [9, 4]]")
    print("\nFormat: [wood, fruit] at each cell")
    print("=" * 80)

    # Test with discount factors
    solver, adapter, history = test_infinite_horizon_forest(
        gamma1=0.9,   # Leader discount factor
        gamma2=0.9,   # Follower discount factor
        max_levels=200,
        tol=1e-9,
        verbose=True
    )

    # Visualize
    output_path = Path(__file__).parent.parent / "forest_infinite_horizon_epf.png"
    visualize_infinite_horizon_epf(solver, adapter, save_path=str(output_path))

    print("\n" + "=" * 80)
    print("Test completed successfully!")
    print("=" * 80)
