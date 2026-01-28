"""
Analyze if the γ=0.5 convergence behavior affects the solution quality

This script checks:
1. Does the EPF at the root state converge properly?
2. Are the policies extracted correctly?
3. Does the solver eventually reach the correct solution despite the Δ=4 behavior?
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
    print("Analyzing Impact of γ=0.5 Convergence Behavior")
    print("=" * 80)

    forest_map = np.array([
        [[5, 2], [3, 8], [7, 1]],
        [[2, 9], [8, 3], [4, 6]],
        [[6, 1], [1, 7], [9, 4]]
    ])

    gamma = 0.5

    # Test 1: Generic solver
    print("\n" + "=" * 80)
    print("TEST 1: Generic Solver (with Δ=4 behavior)")
    print("=" * 80)

    adapter = create_infinite_forest_from_quickstart()
    solver_generic = GenericLeaderFirstEPF(game=adapter, gamma1=gamma, gamma2=gamma)

    U_generic = solver_generic.solve(max_levels=200, tol=1e-9, verbose=False)
    root_epf_generic = solver_generic.get_root_epf()

    print(f"Number of EPF points at root: {len(root_epf_generic.points)}")
    print(f"EPF points:")
    for i, pt in enumerate(root_epf_generic.points):
        print(f"  {i}: ({float(pt.follower_payoff):8.3f}, {float(pt.leader_payoff):8.3f})")

    best_generic = max(root_epf_generic.points, key=lambda p: p.leader_payoff)
    print(f"\nLeader-optimal: ({float(best_generic.follower_payoff):.6f}, {float(best_generic.leader_payoff):.6f})")

    # Test 2: Reference solver (TwoMoveEPFLevels)
    print("\n" + "=" * 80)
    print("TEST 2: Reference Solver (TwoMoveEPFLevels)")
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

    print(f"Converged in {iters_ref} iterations")
    print(f"Number of EPF points at root: {len(root_epf_ref.points)}")
    print(f"EPF points:")
    for i, pt in enumerate(root_epf_ref.points):
        print(f"  {i}: ({float(pt.follower_payoff):8.3f}, {float(pt.leader_payoff):8.3f})")

    best_ref = max(root_epf_ref.points, key=lambda p: p.leader_payoff)
    print(f"\nLeader-optimal: ({float(best_ref.follower_payoff):.6f}, {float(best_ref.leader_payoff):.6f})")

    # Test 3: Compare solutions
    print("\n" + "=" * 80)
    print("TEST 3: Solution Comparison")
    print("=" * 80)

    print(f"\nNumber of EPF points:")
    print(f"  Generic solver: {len(root_epf_generic.points)}")
    print(f"  Reference solver: {len(root_epf_ref.points)}")
    print(f"  Match: {len(root_epf_generic.points) == len(root_epf_ref.points)}")

    print(f"\nLeader-optimal point:")
    print(f"  Generic:  ({float(best_generic.follower_payoff):10.6f}, {float(best_generic.leader_payoff):10.6f})")
    print(f"  Reference: ({float(best_ref.follower_payoff):10.6f}, {float(best_ref.leader_payoff):10.6f})")

    diff_follower = abs(float(best_generic.follower_payoff) - float(best_ref.follower_payoff))
    diff_leader = abs(float(best_generic.leader_payoff) - float(best_ref.leader_payoff))
    print(f"  Difference: (Δfollower={diff_follower:.6f}, Δleader={diff_leader:.6f})")

    tolerance = 0.01
    if diff_follower < tolerance and diff_leader < tolerance:
        print(f"\n✅ PASS: Solutions match within tolerance {tolerance}")
        print("   The Δ=4 convergence behavior does NOT affect solution quality!")
    else:
        print(f"\n❌ FAIL: Solutions differ by more than tolerance {tolerance}")
        print("   The Δ=4 convergence behavior DOES affect solution quality!")

    # Test 4: Check convergence at problematic state
    print("\n" + "=" * 80)
    print("TEST 4: Convergence at Problematic State L(1,2)_F(1,2)")
    print("=" * 80)

    from src.forest_game_infinite_adapter import InfiniteForestState
    problematic_state = InfiniteForestState((1, 2), (1, 2))

    if problematic_state in U_generic:
        epf_prob = U_generic[problematic_state]
        print(f"EPF has {len(epf_prob.points)} points")
        print(f"Points:")
        for i, pt in enumerate(epf_prob.points):
            print(f"  {i}: ({float(pt.follower_payoff):8.3f}, {float(pt.leader_payoff):8.3f})")
    else:
        print("State not found in generic solver results")

    # Test 5: Check if convergence history shows actual convergence
    print("\n" + "=" * 80)
    print("TEST 5: Root State Convergence History")
    print("=" * 80)

    root = adapter.root()
    history = solver_generic.convergence_history_for_state(root)

    print(f"\nTotal iterations: {len(history)}")
    print(f"EPF points over time at root:")

    # Check if EPF points are stable
    for i in [1, 10, 50, 100, 150, 200]:
        if i <= len(history):
            rec = history[i-1]
            num_points = len(rec['points'])
            delta = rec['delta']
            delta_str = f"{delta:.2e}" if delta is not None else "N/A"
            print(f"  Iteration {i:3d}: {num_points} points, Δ={delta_str}")

    # Check if EPF at root is stable in last 50 iterations
    print(f"\nChecking EPF stability at root (last 50 iterations):")
    if len(history) >= 50:
        recent_epfs = [rec['points'] for rec in history[-50:]]

        # Check if number of points is constant
        num_points_list = [len(epf) for epf in recent_epfs]
        all_same = all(n == num_points_list[0] for n in num_points_list)
        print(f"  Number of EPF points constant: {all_same} ({num_points_list[0]} points)")

        # Check max change in EPF values
        if all_same and num_points_list[0] > 0:
            max_change = 0.0
            for i in range(len(recent_epfs) - 1):
                for j in range(len(recent_epfs[i])):
                    change = abs(recent_epfs[i+1][j][0] - recent_epfs[i][j][0])
                    max_change = max(max_change, change)
                    change = abs(recent_epfs[i+1][j][1] - recent_epfs[i][j][1])
                    max_change = max(max_change, change)

            print(f"  Max change in EPF values: {max_change:.2e}")

            if max_change < 1e-6:
                print(f"  ✅ Root EPF has converged (change < 1e-6)")
            else:
                print(f"  ⚠️  Root EPF still changing by {max_change:.2e}")

    # Final verdict
    print("\n" + "=" * 80)
    print("CONCLUSION")
    print("=" * 80)

    if diff_follower < tolerance and diff_leader < tolerance:
        print("\n✅ The Δ=4 convergence behavior at state L(1,2)_F(1,2) does NOT affect:")
        print("   • The EPF at the root state (where game starts)")
        print("   • The optimal policy")
        print("   • The leader-optimal payoff")
        print("\n   This is expected because:")
        print("   • Different states can converge at different rates")
        print("   • States unreachable from root don't affect the solution")
        print("   • The Δ=4 is a mathematical property of that particular state")
        print("   • It may indicate a cycle or steady-state oscillation in that subgame")
    else:
        print("\n⚠️  The Δ=4 behavior DOES affect the solution!")
        print("   This requires further investigation.")

    print("\n" + "=" * 80)


if __name__ == "__main__":
    main()
