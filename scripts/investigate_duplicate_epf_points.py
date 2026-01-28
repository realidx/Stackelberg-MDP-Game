"""
Investigate duplicate EPF points in the generic solver

This script compares how the two solvers handle duplicate points
in their upper_concave_envelope implementations.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.forest_game_infinite_adapter import create_infinite_forest_from_quickstart
from src.solvers.generic_leader_first_epf import GenericLeaderFirstEPF
from src.solvers.infinite_epf_value_iteration import TwoMoveEPFLevels
from src.forest_game import ForestCollectionMDP
import numpy as np


def main():
    print("=" * 80)
    print("Investigating Duplicate EPF Points")
    print("=" * 80)

    forest_map = np.array([
        [[5, 2], [3, 8], [7, 1]],
        [[2, 9], [8, 3], [4, 6]],
        [[6, 1], [1, 7], [9, 4]]
    ])

    gamma = 0.5

    # Test with generic solver
    print("\n" + "=" * 80)
    print("Generic Solver EPF Analysis")
    print("=" * 80)

    adapter = create_infinite_forest_from_quickstart()
    solver_generic = GenericLeaderFirstEPF(game=adapter, gamma1=gamma, gamma2=gamma)
    U_generic = solver_generic.solve(max_levels=200, tol=1e-9, verbose=False)
    root_epf_generic = solver_generic.get_root_epf()

    print(f"\nRoot EPF: {len(root_epf_generic.points)} points")
    print("All points:")
    for i, pt in enumerate(root_epf_generic.points):
        print(f"  {i}: follower={float(pt.follower_payoff):10.6f}, leader={float(pt.leader_payoff):10.6f}")

    # Check for duplicates
    print("\nChecking for duplicate x-coordinates:")
    x_values = [float(pt.follower_payoff) for pt in root_epf_generic.points]
    from collections import Counter
    x_counts = Counter(x_values)

    duplicates = {x: count for x, count in x_counts.items() if count > 1}
    if duplicates:
        print(f"  Found duplicates:")
        for x, count in duplicates.items():
            print(f"    x={x:.6f} appears {count} times")
            # Show all points with this x
            for i, pt in enumerate(root_epf_generic.points):
                if abs(float(pt.follower_payoff) - x) < 1e-9:
                    print(f"      Point {i}: ({float(pt.follower_payoff):.10f}, {float(pt.leader_payoff):.10f})")
    else:
        print("  No duplicates found!")

    # Test with reference solver
    print("\n" + "=" * 80)
    print("Reference Solver (TwoMoveEPFLevels) EPF Analysis")
    print("=" * 80)

    mdp = ForestCollectionMDP(
        grid_size=(3, 3),
        forest_map=forest_map,
        leader_start=(0, 0),
        follower_start=(0, 0),
        max_steps_leader=1000,
        max_steps_follower=1000,
        leader_starts_first=True
    )

    solver_ref = TwoMoveEPFLevels(mdp, gamma=gamma)
    iters_ref, U_ref = solver_ref.solve(max_levels=200, tol=1e-9, verbose=False)
    root_key = ((0, 0), (0, 0))
    root_epf_ref = U_ref[root_key]

    print(f"\nRoot EPF: {len(root_epf_ref.points)} points")
    print("All points:")
    for i, pt in enumerate(root_epf_ref.points):
        print(f"  {i}: follower={float(pt.follower_payoff):10.6f}, leader={float(pt.leader_payoff):10.6f}")

    # Check for duplicates
    print("\nChecking for duplicate x-coordinates:")
    x_values_ref = [float(pt.follower_payoff) for pt in root_epf_ref.points]
    x_counts_ref = Counter(x_values_ref)

    duplicates_ref = {x: count for x, count in x_counts_ref.items() if count > 1}
    if duplicates_ref:
        print(f"  Found duplicates:")
        for x, count in duplicates_ref.items():
            print(f"    x={x:.6f} appears {count} times")
    else:
        print("  No duplicates found!")

    # Compare the upper_concave_envelope implementations
    print("\n" + "=" * 80)
    print("Comparing upper_concave_envelope Implementations")
    print("=" * 80)

    print("\nGeneric Solver (from infinite_epf_value_iteration.py):")
    print("  File: src/solvers/infinite_epf_value_iteration.py")
    print("  Lines: 117-137")

    print("\nReference Solver (same file):")
    print("  File: src/solvers/infinite_epf_value_iteration.py")
    print("  Lines: 117-137")

    print("\nThey use the SAME implementation!")

    # Let's manually check the upper_concave_envelope logic
    print("\n" + "=" * 80)
    print("Manual Test: Create EPF with duplicates")
    print("=" * 80)

    from src.solvers.infinite_epf_value_iteration import EPF, EPFPoint
    from fractions import Fraction

    # Create test EPF with duplicate x-coordinates
    test_points = [
        EPFPoint(Fraction(10), Fraction(5)),
        EPFPoint(Fraction(20), Fraction(10)),
        EPFPoint(Fraction(20), Fraction(8)),   # Duplicate x, lower y
        EPFPoint(Fraction(30), Fraction(12)),
    ]

    print("\nInput points (before UCE):")
    for i, pt in enumerate(test_points):
        print(f"  {i}: ({float(pt.follower_payoff)}, {float(pt.leader_payoff)})")

    test_epf = EPF(test_points)
    print(f"\nAfter EPF construction and UCE: {len(test_epf.points)} points")
    for i, pt in enumerate(test_epf.points):
        print(f"  {i}: ({float(pt.follower_payoff)}, {float(pt.leader_payoff)})")

    # Now test with exact duplicates
    print("\n" + "=" * 80)
    print("Test with EXACT duplicates (same x, same y)")
    print("=" * 80)

    test_points2 = [
        EPFPoint(Fraction(10), Fraction(5)),
        EPFPoint(Fraction(20), Fraction(10)),
        EPFPoint(Fraction(20), Fraction(10)),   # Exact duplicate
        EPFPoint(Fraction(30), Fraction(12)),
    ]

    print("\nInput points:")
    for i, pt in enumerate(test_points2):
        print(f"  {i}: ({float(pt.follower_payoff)}, {float(pt.leader_payoff)})")

    test_epf2 = EPF(test_points2)
    print(f"\nAfter EPF construction and UCE: {len(test_epf2.points)} points")
    for i, pt in enumerate(test_epf2.points):
        print(f"  {i}: ({float(pt.follower_payoff)}, {float(pt.leader_payoff)})")

    # Investigate the actual duplicates in generic solver
    print("\n" + "=" * 80)
    print("Root Cause Analysis")
    print("=" * 80)

    print("\nThe duplicate points at x=31.0 in generic solver:")
    dup_points = [(i, pt) for i, pt in enumerate(root_epf_generic.points)
                  if abs(float(pt.follower_payoff) - 31.0) < 0.01]

    for idx, pt in dup_points:
        print(f"  Point {idx}:")
        print(f"    Follower (x): {float(pt.follower_payoff):.15f}")
        print(f"    Leader (y):   {float(pt.leader_payoff):.15f}")
        print(f"    Fraction x:   {pt.follower_payoff}")
        print(f"    Fraction y:   {pt.leader_payoff}")

    if len(dup_points) > 1:
        print("\n  Checking if they are TRULY identical:")
        _, pt1 = dup_points[0]
        for idx, pt in dup_points[1:]:
            x_equal = pt1.follower_payoff == pt.follower_payoff
            y_equal = pt1.leader_payoff == pt.leader_payoff
            print(f"    Point {idx} vs Point {dup_points[0][0]}: x_equal={x_equal}, y_equal={y_equal}")

    print("\n" + "=" * 80)
    print("Conclusion")
    print("=" * 80)

    if duplicates and not duplicates_ref:
        print("\n⚠️  Generic solver has duplicate points, reference solver doesn't")
        print("   This suggests:")
        print("   1. Both use the same upper_concave_envelope code")
        print("   2. The duplicates are introduced BEFORE UCE is called")
        print("   3. Likely during the merge step in _backup_state_level")
        print("   4. Points may be 'almost equal' but not exactly equal due to")
        print("      numerical precision, so UCE keeps both")
    elif not duplicates and not duplicates_ref:
        print("\n✅ Neither solver has duplicates - working correctly!")
    else:
        print("\n? Unexpected duplicate pattern")

    print("\n" + "=" * 80)


if __name__ == "__main__":
    main()
