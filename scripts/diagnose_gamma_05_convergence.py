"""
Diagnose why γ=0.5 shows Δ=4 for many iterations

This script investigates which state(s) are causing the constant delta of 4.0
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.forest_game_infinite_adapter import create_infinite_forest_from_quickstart
from src.solvers.generic_leader_first_epf import GenericLeaderFirstEPF


def main():
    print("=" * 80)
    print("Diagnosing γ=0.5 Convergence Behavior")
    print("=" * 80)

    adapter = create_infinite_forest_from_quickstart()
    gamma = 0.5

    solver = GenericLeaderFirstEPF(
        game=adapter,
        gamma1=gamma,
        gamma2=gamma,
        max_den=10**6
    )

    # Build first few levels manually to inspect
    print("\nBuilding level 1...")
    U1 = solver.build_level1()

    print("Building level 2...")
    U2 = solver.build_next_level()

    print("Building level 3...")
    U3 = solver.build_next_level()

    # Check deltas for each state at level 2-3
    print(f"\n{'=' * 80}")
    print("Per-State Deltas at Iteration 2 (Level 2 vs Level 1):")
    print("=" * 80)

    deltas_2 = []
    for s in solver.states[:10]:  # Just first 10 states
        delta = U2[s].sup_norm_diff(U1[s])
        deltas_2.append((s, delta))
        if delta > 3.9:  # Suspicious if close to 4
            print(f"State {s}: Δ = {delta:.10f}")
            print(f"  U1 points: {len(U1[s].points)}")
            print(f"  U2 points: {len(U2[s].points)}")
            if U1[s].points:
                print(f"  U1 sample: {[(float(p.follower_payoff), float(p.leader_payoff)) for p in U1[s].points[:3]]}")
            if U2[s].points:
                print(f"  U2 sample: {[(float(p.follower_payoff), float(p.leader_payoff)) for p in U2[s].points[:3]]}")

    print(f"\n{'=' * 80}")
    print("Per-State Deltas at Iteration 3 (Level 3 vs Level 2):")
    print("=" * 80)

    deltas_3 = []
    for s in solver.states[:10]:
        delta = U3[s].sup_norm_diff(U2[s])
        deltas_3.append((s, delta))
        if delta > 3.9:
            print(f"State {s}: Δ = {delta:.10f}")

    # Find the max delta state
    print(f"\n{'=' * 80}")
    print("Finding state with maximum delta:")
    print("=" * 80)

    max_delta_2 = max(deltas_2, key=lambda x: x[1])
    max_delta_3 = max(deltas_3, key=lambda x: x[1])

    print(f"\nIteration 2 max delta: {max_delta_2[1]:.10f} at state {max_delta_2[0]}")
    print(f"Iteration 3 max delta: {max_delta_3[1]:.10f} at state {max_delta_3[0]}")

    # Continue solving and track the problematic state
    print(f"\n{'=' * 80}")
    print("Continuing solve and tracking max-delta state...")
    print("=" * 80)

    for k in range(4, 31):
        Uk = solver.build_next_level()
        U_prev = solver.levels[-2]

        # Find max delta and which state it's from
        max_delta = 0.0
        max_state = None
        for s in solver.states:
            delta = Uk[s].sup_norm_diff(U_prev[s])
            if delta > max_delta:
                max_delta = delta
                max_state = s

        print(f"Iter {k}: maxΔ={max_delta:.10f} from state {max_state}")

        if k == 25 and max_delta > 3.99:
            # Investigate this state
            print(f"\n  >>> Investigating state {max_state} at iteration 25:")
            print(f"      EPF points at iter 24: {len(U_prev[max_state].points)}")
            print(f"      EPF points at iter 25: {len(Uk[max_state].points)}")

            if U_prev[max_state].points and Uk[max_state].points:
                print(f"      U_prev EPF:")
                for i, p in enumerate(U_prev[max_state].points[:5]):
                    print(f"        {i}: ({float(p.follower_payoff):10.6f}, {float(p.leader_payoff):10.6f})")

                print(f"      U_k EPF:")
                for i, p in enumerate(Uk[max_state].points[:5]):
                    print(f"        {i}: ({float(p.follower_payoff):10.6f}, {float(p.leader_payoff):10.6f})")

                # Check specific evaluation points
                test_x = Uk[max_state].points[0].follower_payoff
                y_prev = U_prev[max_state].evaluate(test_x)
                y_k = Uk[max_state].evaluate(test_x)
                print(f"      At x={float(test_x):.6f}:")
                print(f"        U_prev = {float(y_prev):.10f}")
                print(f"        U_k = {float(y_k):.10f}")
                print(f"        |diff| = {abs(float(y_k - y_prev)):.10f}")

    print("\n" + "=" * 80)
    print("Diagnosis complete!")
    print("=" * 80)


if __name__ == "__main__":
    main()
