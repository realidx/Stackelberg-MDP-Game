"""
Test script for Forest Game with Generic EPF Solver

This script:
1. Creates a small forest game using the ForestGameAdapter
2. Solves it using the GenericLeaderFirstEPF solver
3. Extracts and visualizes the solution
4. Compares with the specialized forest_epf_solver if available
"""

import sys
from pathlib import Path
import matplotlib.pyplot as plt

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.forest_game_adapter import create_simple_forest_game
from src.solvers.generic_leader_first_epf import GenericLeaderFirstEPF


def test_forest_game_with_generic_solver(
        grid_size: tuple = (3, 3),
        max_steps: int = 3,
        gamma1: float = 0.9,
        gamma2: float = 0.9,
        verbose: bool = True):
    """
    Test the generic EPF solver on the forest game.

    Parameters:
    -----------
    grid_size : tuple
        Size of the forest grid (width, height)
    max_steps : int
        Maximum steps for both players
    gamma1 : float
        Discount factor for leader
    gamma2 : float
        Discount factor for follower
    verbose : bool
        Print detailed output
    """

    print("=" * 80)
    print("Testing Generic EPF Solver on Forest Game")
    print("=" * 80)

    # Create the forest game adapter
    print(f"\nCreating forest game:")
    print(f"  Grid size: {grid_size}")
    print(f"  Max steps: {max_steps}")

    adapter = create_simple_forest_game(grid_size=grid_size, max_steps=max_steps)

    num_states = len(adapter.states())
    print(f"  Reachable states: {num_states}")

    # Visualize the forest map
    print(f"\nForest map:")
    print(f"  (Wood, Fruit) at each cell:")
    for y in range(grid_size[1] - 1, -1, -1):  # Top to bottom
        row_str = f"  y={y}: "
        for x in range(grid_size[0]):
            wood, fruit = adapter.game.get_cell_rewards((x, y))
            row_str += f"({wood:2d},{fruit:2d}) "
        print(row_str)
    print(f"       " + "".join([f" x={x}   " for x in range(grid_size[0])]))

    # Create and run the generic solver
    print("\n" + "=" * 80)
    print("Running Generic EPF Solver")
    print("=" * 80)
    print(f"Discount factors: γ1 (leader) = {gamma1}, γ2 (follower) = {gamma2}")

    solver = GenericLeaderFirstEPF(
        game=adapter,
        gamma1=gamma1,
        gamma2=gamma2,
        max_den=10**6
    )

    # Solve
    U_star = solver.solve(max_levels=100, tol=1e-9, verbose=verbose)

    # Get EPF at root
    root_epf = solver.get_root_epf()

    print(f"\n{'=' * 80}")
    print("EPF Solution at Root State")
    print("=" * 80)
    print(f"Number of points on EPF: {len(root_epf.points)}")

    if len(root_epf.points) <= 20:
        print(f"\nEPF Points (follower_payoff, leader_payoff):")
        for i, pt in enumerate(root_epf.points):
            print(f"  Point {i:2d}: ({float(pt.follower_payoff):8.3f}, {float(pt.leader_payoff):8.3f})")
    else:
        print(f"\nShowing first 10 and last 10 EPF points:")
        for i in range(10):
            pt = root_epf.points[i]
            print(f"  Point {i:2d}: ({float(pt.follower_payoff):8.3f}, {float(pt.leader_payoff):8.3f})")
        print("  ...")
        for i in range(len(root_epf.points) - 10, len(root_epf.points)):
            pt = root_epf.points[i]
            print(f"  Point {i:2d}: ({float(pt.follower_payoff):8.3f}, {float(pt.leader_payoff):8.3f})")

    # Find the leader-optimal point
    if root_epf.points:
        best_pt = max(root_epf.points, key=lambda p: p.leader_payoff)
        print(f"\nLeader-optimal point:")
        print(f"  Follower payoff: {float(best_pt.follower_payoff):.3f}")
        print(f"  Leader payoff: {float(best_pt.leader_payoff):.3f}")

        # Find the follower-optimal point
        follower_best = max(root_epf.points, key=lambda p: p.follower_payoff)
        print(f"\nFollower-optimal point (best for follower on EPF):")
        print(f"  Follower payoff: {float(follower_best.follower_payoff):.3f}")
        print(f"  Leader payoff: {float(follower_best.leader_payoff):.3f}")

    # Extract policy
    print(f"\n{'=' * 80}")
    print("Extracted Policies at Root")
    print("=" * 80)

    leader_policy, follower_policy = solver.extract_policy()

    root_state = adapter.root()
    if root_state in leader_policy:
        print(f"\nLeader Policy at root {root_state}:")
        for action, prob in sorted(leader_policy[root_state].items(), key=lambda x: -x[1]):
            print(f"  {action}: {prob:.4f}")

        print(f"\nFollower Policy at root (given leader actions):")
        for (state, leader_action), follower_probs in follower_policy.items():
            if state == root_state:
                print(f"  Given leader chooses {leader_action}:")
                for follower_action, prob in sorted(follower_probs.items(), key=lambda x: -x[1]):
                    print(f"    {follower_action}: {prob:.4f}")

    # Convergence history
    print(f"\n{'=' * 80}")
    print("Convergence History")
    print("=" * 80)

    history = solver.convergence_history_for_state(root_state)
    print(f"\nNumber of iterations: {len(history)}")
    if history[-1]['delta'] is not None:
        print(f"Final convergence delta: {history[-1]['delta']:.2e}")

    print(f"\nLast 5 iterations:")
    for record in history[-5:]:
        delta_str = f"{record['delta']:.2e}" if record['delta'] is not None else "N/A"
        print(f"  Iteration {record['iter']:3d}: Δ = {delta_str:>10s}, Points = {len(record['points']):3d}")

    return solver, adapter, history


def visualize_forest_epf(solver, adapter, save_path: str = None):
    """Visualize the EPF for the forest game."""
    print(f"\n{'=' * 80}")
    print("Visualizing Forest Game EPF")
    print("=" * 80)

    root_state = adapter.root()
    history = solver.convergence_history_for_state(root_state)

    # Create figure with 2 subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Plot 1: Final EPF
    final_points = history[-1]['points']
    if final_points:
        x = [p[0] for p in final_points]
        y = [p[1] for p in final_points]
        ax1.plot(x, y, 'bo-', linewidth=2, markersize=6, label=f"EPF (Iter {history[-1]['iter']})")

        # Highlight extremes
        if len(x) > 1:
            ax1.plot(x[0], y[0], 'gs', markersize=10, label=f"Min Follower: ({x[0]:.1f}, {y[0]:.1f})")
            ax1.plot(x[-1], y[-1], 'rs', markersize=10, label=f"Max Follower: ({x[-1]:.1f}, {y[-1]:.1f})")

            # Leader optimal
            max_leader_idx = y.index(max(y))
            ax1.plot(x[max_leader_idx], y[max_leader_idx], 'md', markersize=10,
                    label=f"Leader Optimal: ({x[max_leader_idx]:.1f}, {y[max_leader_idx]:.1f})")

    ax1.set_xlabel("Follower Payoff (Fruit)")
    ax1.set_ylabel("Leader Payoff (Wood)")
    ax1.set_title("Final EPF for Forest Game")
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.3)

    # Plot 2: Convergence delta
    iterations = [r['iter'] for r in history if r['delta'] is not None]
    deltas = [r['delta'] for r in history if r['delta'] is not None]

    if deltas:
        ax2.semilogy(iterations, deltas, 'b-o', markersize=4)
        ax2.set_xlabel("Iteration")
        ax2.set_ylabel("Max Δ (sup-norm)")
        ax2.set_title("Convergence Rate")
        ax2.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved EPF plot to: {save_path}")
    else:
        plt.show()

    return fig


if __name__ == "__main__":
    # Test with a small forest game
    print("Testing Forest Game with Generic EPF Solver")
    print("=" * 80)

    solver, adapter, history = test_forest_game_with_generic_solver(
        grid_size=(3, 3),
        max_steps=2,
        gamma1=0.9,
        gamma2=0.9,
        verbose=True
    )

    # Visualize
    output_path = Path(__file__).parent.parent / "forest_generic_solver_epf.png"
    visualize_forest_epf(solver, adapter, save_path=str(output_path))

    print("\n" + "=" * 80)
    print("Test completed successfully!")
    print("=" * 80)
