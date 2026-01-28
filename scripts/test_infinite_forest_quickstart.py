"""
Test Infinite Horizon Forest Game with Quick Start Map

Uses the forest map from quick_start.ipynb:
    [[5, 2], [3, 8], [7, 1]]
    [[2, 9], [8, 3], [4, 6]]
    [[6, 1], [1, 7], [9, 4]]

This is a TRUE infinite horizon game:
- Only 81 states (9×9 position combinations for 3×3 grid)
- No step counters
- Discount factor controls effective horizon
"""

import sys
from pathlib import Path
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.forest_game_infinite_adapter import create_infinite_forest_from_quickstart
from src.solvers.generic_leader_first_epf import GenericLeaderFirstEPF


def main(gamma1: float = 0.9, gamma2: float = 0.9, max_levels: int = 200):
    """Run the infinite horizon forest game solver."""

    print("=" * 80)
    print("INFINITE HORIZON FOREST GAME - Quick Start Map")
    print("=" * 80)

    # Create adapter
    adapter = create_infinite_forest_from_quickstart()
    adapter.print_forest_map()

    print(f"\nGame properties:")
    print(f"  Grid size: {adapter.width} × {adapter.height}")
    print(f"  State space size: {len(adapter.states())} states")
    print(f"  Starting position: {adapter.root()}")

    # Create solver
    print(f"\n{'=' * 80}")
    print("Running Generic EPF Solver")
    print("=" * 80)
    print(f"Discount factors: γ1={gamma1}, γ2={gamma2}")
    print(f"Max iterations: {max_levels}")
    print()

    solver = GenericLeaderFirstEPF(
        game=adapter,
        gamma1=gamma1,
        gamma2=gamma2,
        max_den=10**6
    )

    # Solve
    U_star = solver.solve(max_levels=max_levels, tol=1e-9, verbose=True)

    # Get EPF at root
    root_epf = solver.get_root_epf()

    print(f"\n{'=' * 80}")
    print("EPF SOLUTION AT ROOT STATE")
    print("=" * 80)
    print(f"Number of points on EPF: {len(root_epf.points)}")

    if len(root_epf.points) <= 30:
        print(f"\nAll EPF Points:")
        for i, pt in enumerate(root_epf.points):
            print(f"  {i:2d}: Follower={float(pt.follower_payoff):8.3f}, Leader={float(pt.leader_payoff):8.3f}")
    else:
        print(f"\nFirst 15 EPF points:")
        for i in range(15):
            pt = root_epf.points[i]
            print(f"  {i:2d}: Follower={float(pt.follower_payoff):8.3f}, Leader={float(pt.leader_payoff):8.3f}")
        print("  ...")
        print(f"Last 15 EPF points:")
        for i in range(len(root_epf.points) - 15, len(root_epf.points)):
            pt = root_epf.points[i]
            print(f"  {i:2d}: Follower={float(pt.follower_payoff):8.3f}, Leader={float(pt.leader_payoff):8.3f}")

    # Key points
    if root_epf.points:
        best_leader = max(root_epf.points, key=lambda p: p.leader_payoff)
        best_follower = max(root_epf.points, key=lambda p: p.follower_payoff)

        print(f"\n{'=' * 60}")
        print("KEY EQUILIBRIUM POINTS")
        print("=" * 60)
        print(f"\nLeader-Optimal (Stackelberg Equilibrium):")
        print(f"  Wood (Leader):  {float(best_leader.leader_payoff):10.4f}")
        print(f"  Fruit (Follower): {float(best_leader.follower_payoff):10.4f}")

        print(f"\nFollower-Optimal (on EPF):")
        print(f"  Wood (Leader):  {float(best_follower.leader_payoff):10.4f}")
        print(f"  Fruit (Follower): {float(best_follower.follower_payoff):10.4f}")

        print(f"\nEPF Domain:")
        min_pt, max_pt = root_epf.points[0], root_epf.points[-1]
        print(f"  Follower range: [{float(min_pt.follower_payoff):.2f}, {float(max_pt.follower_payoff):.2f}]")
        print(f"  Leader range:   [{float(min_pt.leader_payoff):.2f}, {float(max_pt.leader_payoff):.2f}]")

    # Extract policies
    print(f"\n{'=' * 80}")
    print("OPTIMAL POLICIES")
    print("=" * 80)

    leader_policy, follower_policy = solver.extract_policy()
    root = adapter.root()

    if root in leader_policy:
        print(f"\nLeader policy at start:")
        for action, prob in sorted(leader_policy[root].items(), key=lambda x: -x[1]):
            if prob > 0.0001:
                print(f"  {action}: {prob:.6f}")

        print(f"\nFollower policy at start (top 3 leader actions):")
        shown = 0
        for (state, leader_action), follower_probs in follower_policy.items():
            if state == root and shown < 3:
                print(f"  If leader chooses {leader_action}:")
                for follower_action, prob in sorted(follower_probs.items(), key=lambda x: -x[1])[:3]:
                    if prob > 0.0001:
                        print(f"    {follower_action}: {prob:.6f}")
                shown += 1

    # Convergence
    print(f"\n{'=' * 80}")
    print("CONVERGENCE")
    print("=" * 80)

    history = solver.convergence_history_for_state(root)
    print(f"Iterations: {len(history)}")
    if history[-1]['delta']:
        print(f"Final delta: {history[-1]['delta']:.2e}")

    print(f"\nLast 10 iterations:")
    for rec in history[-10:]:
        delta_str = f"{rec['delta']:.2e}" if rec['delta'] else "N/A"
        print(f"  Iter {rec['iter']:3d}: Δ={delta_str:>10s}, Points={len(rec['points']):3d}")

    # Visualize
    visualize(solver, adapter)

    return solver, adapter


def visualize(solver, adapter):
    """Create visualization."""
    root = adapter.root()
    history = solver.convergence_history_for_state(root)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Plot 1: Final EPF
    ax = axes[0]
    final = history[-1]['points']
    if final:
        x = [p[0] for p in final]
        y = [p[1] for p in final]
        ax.plot(x, y, 'bo-', linewidth=2, markersize=4)

        # Highlight key points
        max_leader_idx = y.index(max(y))
        ax.plot(x[max_leader_idx], y[max_leader_idx], 'rd', markersize=12,
                label=f'Leader Opt: ({x[max_leader_idx]:.1f}, {y[max_leader_idx]:.1f})')
        ax.plot(x[-1], y[-1], 'gs', markersize=10,
                label=f'Follower Opt: ({x[-1]:.1f}, {y[-1]:.1f})')

    ax.set_xlabel('Follower Payoff (Fruit)', fontsize=12)
    ax.set_ylabel('Leader Payoff (Wood)', fontsize=12)
    ax.set_title('Final EPF', fontsize=13, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Plot 2: EPF evolution
    ax = axes[1]
    step = max(1, len(history) // 8)
    for i, rec in enumerate(history[::step]):
        pts = rec['points']
        if pts:
            x = [p[0] for p in pts]
            y = [p[1] for p in pts]
            alpha = 0.3 + 0.6 * (i / len(history[::step]))
            ax.plot(x, y, 'o-', alpha=alpha, linewidth=1, markersize=2)

    if final:
        x = [p[0] for p in final]
        y = [p[1] for p in final]
        ax.plot(x, y, 'r-', linewidth=2.5, label=f'Final (iter {history[-1]["iter"]})')

    ax.set_xlabel('Follower Payoff (Fruit)', fontsize=12)
    ax.set_ylabel('Leader Payoff (Wood)', fontsize=12)
    ax.set_title('EPF Convergence', fontsize=13, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Plot 3: Convergence rate
    ax = axes[2]
    iters = [r['iter'] for r in history if r['delta']]
    deltas = [r['delta'] for r in history if r['delta']]
    if deltas:
        ax.semilogy(iters, deltas, 'b-o', markersize=4, linewidth=1.5)
        ax.set_xlabel('Iteration', fontsize=12)
        ax.set_ylabel('Max Δ', fontsize=12)
        ax.set_title('Convergence Rate', fontsize=13, fontweight='bold')
        ax.grid(True, alpha=0.3)

    plt.tight_layout()

    output_path = Path(__file__).parent.parent / "forest_infinite_quickstart_epf.png"
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"\n{'=' * 80}")
    print(f"Saved plot: {output_path}")
    print("=" * 80)


if __name__ == "__main__":
    solver, adapter = main(gamma1=0.9, gamma2=0.9, max_levels=200)
    print("\n✓ Test completed successfully!")
