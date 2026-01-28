"""
Test Generic EPF Solver with Discount Factor 0.5

This script tests the convergence behavior when γ = 0.5
to investigate the reported weird convergence behavior where
the distance between updates remains unchanged.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.forest_game_infinite_adapter import create_infinite_forest_from_quickstart
from src.solvers.generic_leader_first_epf import GenericLeaderFirstEPF


def main():
    print("=" * 80)
    print("Testing Generic EPF Solver with Discount Factor γ = 0.5")
    print("=" * 80)

    # Create adapter
    adapter = create_infinite_forest_from_quickstart()
    adapter.print_forest_map()

    print(f"\nGame properties:")
    print(f"  Grid size: {adapter.width} × {adapter.height}")
    print(f"  State space size: {len(adapter.states())} states")
    print(f"  Starting position: {adapter.root()}")

    # Test with γ = 0.5
    gamma = 0.5
    print(f"\n{'=' * 80}")
    print(f"Running Generic EPF Solver with γ = {gamma}")
    print("=" * 80)

    solver = GenericLeaderFirstEPF(
        game=adapter,
        gamma1=gamma,
        gamma2=gamma,
        max_den=10**6
    )

    # Solve with verbose output to see convergence
    U_star = solver.solve(max_levels=200, tol=1e-9, verbose=True)

    # Get EPF at root
    root_epf = solver.get_root_epf()

    print(f"\n{'=' * 80}")
    print("RESULTS")
    print("=" * 80)
    print(f"Number of points on EPF: {len(root_epf.points)}")

    if len(root_epf.points) <= 20:
        print(f"\nAll EPF Points:")
        for i, pt in enumerate(root_epf.points):
            print(f"  {i:2d}: Follower={float(pt.follower_payoff):8.3f}, Leader={float(pt.leader_payoff):8.3f}")

    # Best points
    if root_epf.points:
        best_leader = max(root_epf.points, key=lambda p: p.leader_payoff)
        best_follower = max(root_epf.points, key=lambda p: p.follower_payoff)

        print(f"\nLeader-optimal: Follower={float(best_leader.follower_payoff):.3f}, Leader={float(best_leader.leader_payoff):.3f}")
        print(f"Follower-optimal: Follower={float(best_follower.follower_payoff):.3f}, Leader={float(best_follower.leader_payoff):.3f}")

    # Analyze convergence history
    print(f"\n{'=' * 80}")
    print("CONVERGENCE ANALYSIS")
    print("=" * 80)

    history = solver.convergence_history_for_state(adapter.root())

    print(f"\nTotal iterations: {len(history)}")

    # Check for constant deltas
    deltas_with_iter = [(rec['iter'], rec['delta']) for rec in history if rec['delta'] is not None]

    if len(deltas_with_iter) > 1:
        # Look for patterns where delta stays constant
        print(f"\nFirst 30 iterations:")
        for i, (iter_num, delta) in enumerate(deltas_with_iter[:30]):
            print(f"  Iteration {iter_num:3d}: Δ = {delta:.10e}")

        if len(deltas_with_iter) > 60:
            print(f"\n... (skipping middle iterations) ...\n")
            print(f"Last 30 iterations:")
            for iter_num, delta in deltas_with_iter[-30:]:
                print(f"  Iteration {iter_num:3d}: Δ = {delta:.10e}")
        elif len(deltas_with_iter) > 30:
            print(f"\nRemaining iterations:")
            for iter_num, delta in deltas_with_iter[30:]:
                print(f"  Iteration {iter_num:3d}: Δ = {delta:.10e}")

        # Check if deltas are constant or decreasing by constant factor
        print(f"\n{'=' * 60}")
        print("Analyzing delta pattern:")
        print("=" * 60)

        if len(deltas_with_iter) >= 10:
            # Check ratios between consecutive deltas
            ratios = []
            for i in range(1, min(20, len(deltas_with_iter))):
                if deltas_with_iter[i-1][1] > 0:
                    ratio = deltas_with_iter[i][1] / deltas_with_iter[i-1][1]
                    ratios.append(ratio)

            if ratios:
                avg_ratio = sum(ratios) / len(ratios)
                min_ratio = min(ratios)
                max_ratio = max(ratios)

                print(f"\nRatio of consecutive deltas (Δ_k / Δ_(k-1)):")
                print(f"  Average ratio: {avg_ratio:.6f}")
                print(f"  Min ratio: {min_ratio:.6f}")
                print(f"  Max ratio: {max_ratio:.6f}")
                print(f"  Expected for geometric convergence with γ={gamma}: {gamma:.6f}")

                if abs(avg_ratio - gamma) < 0.01:
                    print(f"\n✓ Convergence rate matches discount factor γ={gamma}")
                    print(f"  This is EXPECTED behavior: Δ_k ≈ γ × Δ_(k-1)")
                elif abs(avg_ratio - 1.0) < 0.01:
                    print(f"\n⚠️  WARNING: Convergence rate ≈ 1.0 (very slow!)")
                    print(f"  Deltas are NOT decreasing significantly.")
                else:
                    print(f"\n? Convergence rate: {avg_ratio:.6f}")

                # Show first few ratios
                print(f"\nFirst 15 ratios:")
                for i, ratio in enumerate(ratios[:15], start=2):
                    print(f"  Iter {i:3d}: Δ_{i}/Δ_{i-1} = {ratio:.8f}")

    print("\n" + "=" * 80)
    print("Test completed!")
    print("=" * 80)


if __name__ == "__main__":
    main()
