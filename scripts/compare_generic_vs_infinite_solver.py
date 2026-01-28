"""
Compare Generic EPF Solver vs Infinite EPF Value Iteration Solver

This script runs both solvers on the same forest game and compares results
to verify the generic solver is working correctly.
"""

import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.forest_game import ForestCollectionMDP
from src.forest_game_infinite_adapter import create_infinite_forest_from_quickstart
from src.solvers.generic_leader_first_epf import GenericLeaderFirstEPF
from src.solvers.infinite_epf_value_iteration import TwoMoveEPFLevels


def main():
    print("=" * 80)
    print("COMPARING GENERIC SOLVER VS INFINITE EPF VALUE ITERATION SOLVER")
    print("=" * 80)

    # Create the forest map
    forest_map = np.array([
        [[5, 2], [3, 8], [7, 1]],
        [[2, 9], [8, 3], [4, 6]],
        [[6, 1], [1, 7], [9, 4]]
    ])

    gamma = 0.9

    # ========== Test 1: Infinite EPF Value Iteration Solver ==========
    print("\n" + "=" * 80)
    print("SOLVER 1: infinite_epf_value_iteration.py (TwoMoveEPFLevels)")
    print("=" * 80)

    mdp = ForestCollectionMDP(
        grid_size=(3, 3),
        forest_map=forest_map,
        leader_start=(0, 0),
        follower_start=(0, 0),
        max_steps_leader=1000,  # Not used by TwoMoveEPFLevels
        max_steps_follower=1000,
        leader_starts_first=True
    )

    solver1 = TwoMoveEPFLevels(mdp, gamma=gamma)
    print(f"Discount factor: γ={gamma}")
    print(f"State space: {len(solver1.states)} states")

    # Solve
    iters1, U_star1 = solver1.solve(max_levels=200, tol=1e-9, verbose=False)
    print(f"Converged in {iters1} iterations")

    # Get root EPF
    root_key1 = ((0, 0), (0, 0))
    root_epf1 = U_star1[root_key1]

    print(f"\nEPF at root: {len(root_epf1.points)} points")
    print("Points (follower, leader):")
    for i, pt in enumerate(root_epf1.points):
        print(f"  {i}: ({float(pt.follower_payoff):8.3f}, {float(pt.leader_payoff):8.3f})")

    best1 = max(root_epf1.points, key=lambda p: p.leader_payoff)
    print(f"\nLeader-optimal: ({float(best1.follower_payoff):.3f}, {float(best1.leader_payoff):.3f})")

    # ========== Test 2: Generic Leader First EPF Solver ==========
    print("\n" + "=" * 80)
    print("SOLVER 2: generic_leader_first_epf.py (GenericLeaderFirstEPF)")
    print("=" * 80)

    adapter = create_infinite_forest_from_quickstart()
    solver2 = GenericLeaderFirstEPF(game=adapter, gamma1=gamma, gamma2=gamma)

    print(f"Discount factors: γ1={gamma}, γ2={gamma}")
    print(f"State space: {len(solver2.states)} states")

    # Solve
    U_star2 = solver2.solve(max_levels=200, tol=1e-9, verbose=False)

    # Get root EPF
    root_epf2 = solver2.get_root_epf()

    print(f"\nEPF at root: {len(root_epf2.points)} points")
    print("Points (follower, leader):")
    for i, pt in enumerate(root_epf2.points):
        print(f"  {i}: ({float(pt.follower_payoff):8.3f}, {float(pt.leader_payoff):8.3f})")

    best2 = max(root_epf2.points, key=lambda p: p.leader_payoff)
    print(f"\nLeader-optimal: ({float(best2.follower_payoff):.3f}, {float(best2.leader_payoff):.3f})")

    # ========== Compare Results ==========
    print("\n" + "=" * 80)
    print("COMPARISON")
    print("=" * 80)

    print(f"\nNumber of EPF points:")
    print(f"  Solver 1: {len(root_epf1.points)}")
    print(f"  Solver 2: {len(root_epf2.points)}")
    print(f"  Match: {len(root_epf1.points) == len(root_epf2.points)}")

    print(f"\nLeader-optimal point:")
    print(f"  Solver 1: ({float(best1.follower_payoff):.6f}, {float(best1.leader_payoff):.6f})")
    print(f"  Solver 2: ({float(best2.follower_payoff):.6f}, {float(best2.leader_payoff):.6f})")

    diff_follower = abs(float(best1.follower_payoff) - float(best2.follower_payoff))
    diff_leader = abs(float(best1.leader_payoff) - float(best2.leader_payoff))
    print(f"  Difference: (Δfollower={diff_follower:.6f}, Δleader={diff_leader:.6f})")

    tolerance = 0.01
    if diff_follower < tolerance and diff_leader < tolerance:
        print(f"\n✅ PASS: Solvers match within tolerance {tolerance}")
    else:
        print(f"\n❌ FAIL: Solvers differ by more than tolerance {tolerance}")

    # Point-by-point comparison
    if len(root_epf1.points) == len(root_epf2.points):
        print(f"\nPoint-by-point comparison:")
        max_diff = 0.0
        for i, (pt1, pt2) in enumerate(zip(root_epf1.points, root_epf2.points)):
            diff_f = abs(float(pt1.follower_payoff) - float(pt2.follower_payoff))
            diff_l = abs(float(pt1.leader_payoff) - float(pt2.leader_payoff))
            max_diff = max(max_diff, diff_f, diff_l)
            if diff_f > 0.001 or diff_l > 0.001:
                print(f"  Point {i}:")
                print(f"    Solver 1: ({float(pt1.follower_payoff):8.4f}, {float(pt1.leader_payoff):8.4f})")
                print(f"    Solver 2: ({float(pt2.follower_payoff):8.4f}, {float(pt2.leader_payoff):8.4f})")
                print(f"    Diff:     ({diff_f:8.4f}, {diff_l:8.4f})")

        print(f"\n  Maximum pointwise difference: {max_diff:.6f}")

        if max_diff < tolerance:
            print(f"  ✅ All points match within tolerance {tolerance}")
        else:
            print(f"  ⚠️  Some points differ by more than tolerance")
    else:
        print(f"\n⚠️  Cannot do point-by-point comparison - different number of points")

    print("\n" + "=" * 80)
    print("Comparison complete!")
    print("=" * 80)


if __name__ == "__main__":
    main()
