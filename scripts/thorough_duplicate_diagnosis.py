"""
Thorough diagnosis of duplicate EPF points

This script traces through the EPF construction to find exactly where
and why duplicates are introduced in the generic solver but not in the
reference solver.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.forest_game_infinite_adapter import create_infinite_forest_from_quickstart, InfiniteForestState
from src.solvers.generic_leader_first_epf import GenericLeaderFirstEPF, transform_dual
from src.solvers.infinite_epf_value_iteration import TwoMoveEPFLevels, EPF, EPFPoint
from src.forest_game import ForestCollectionMDP
import numpy as np
from fractions import Fraction


def trace_epf_construction_generic(adapter, gamma, state, max_iters=5):
    """Trace EPF construction for a specific state in generic solver"""
    print("=" * 80)
    print(f"Tracing Generic Solver for state: {state}")
    print("=" * 80)

    solver = GenericLeaderFirstEPF(game=adapter, gamma1=gamma, gamma2=gamma)

    # Build first few levels
    print("\nBuilding Level 1...")
    U1 = solver.build_level1()

    print(f"State {state} Level 1 EPF: {len(U1[state].points)} points")
    for i, pt in enumerate(U1[state].points):
        print(f"  {i}: ({float(pt.follower_payoff):.6f}, {float(pt.leader_payoff):.6f})")

    for level in range(2, max_iters + 1):
        print(f"\nBuilding Level {level}...")
        Uk = solver.build_next_level()

        print(f"State {state} Level {level} EPF: {len(Uk[state].points)} points")
        for i, pt in enumerate(Uk[state].points):
            print(f"  {i}: ({float(pt.follower_payoff):.6f}, {float(pt.leader_payoff):.6f})")

        # Check for duplicates
        x_values = [float(pt.follower_payoff) for pt in Uk[state].points]
        from collections import Counter
        duplicates = {x: count for x, count in Counter(x_values).items() if count > 1}

        if duplicates:
            print(f"  ⚠️  DUPLICATES FOUND at level {level}:")
            for x, count in duplicates.items():
                print(f"    x={x:.6f} appears {count} times")
                # Show the actual fractions
                for i, pt in enumerate(Uk[state].points):
                    if abs(float(pt.follower_payoff) - x) < 1e-9:
                        print(f"      Point {i}: Fraction x = {pt.follower_payoff}")
            break

    return solver


def trace_epf_construction_reference(mdp, gamma, state_key, max_iters=5):
    """Trace EPF construction for a specific state in reference solver"""
    print("\n" + "=" * 80)
    print(f"Tracing Reference Solver for state: {state_key}")
    print("=" * 80)

    solver = TwoMoveEPFLevels(mdp, gamma=gamma)

    # Build first few levels manually
    print("\nBuilding Level 1...")
    U1 = solver.build_level1()

    if state_key in U1:
        print(f"State {state_key} Level 1 EPF: {len(U1[state_key].points)} points")
        for i, pt in enumerate(U1[state_key].points):
            print(f"  {i}: ({float(pt.follower_payoff):.6f}, {float(pt.leader_payoff):.6f})")

    for level in range(2, max_iters + 1):
        print(f"\nBuilding Level {level}...")
        Uk = solver.build_next_level()

        if state_key in Uk:
            print(f"State {state_key} Level {level} EPF: {len(Uk[state_key].points)} points")
            for i, pt in enumerate(Uk[state_key].points):
                print(f"  {i}: ({float(pt.follower_payoff):.6f}, {float(pt.leader_payoff):.6f})")

            # Check for duplicates
            x_values = [float(pt.follower_payoff) for pt in Uk[state_key].points]
            from collections import Counter
            duplicates = {x: count for x, count in Counter(x_values).items() if count > 1}

            if duplicates:
                print(f"  ⚠️  DUPLICATES FOUND at level {level}:")
                for x, count in duplicates.items():
                    print(f"    x={x:.6f} appears {count} times")

    return solver


def deep_dive_backup(adapter, gamma):
    """Deep dive into a single backup step to see where duplicates come from"""
    print("\n" + "=" * 80)
    print("DEEP DIVE: Single Backup Step at Root")
    print("=" * 80)

    solver = GenericLeaderFirstEPF(game=adapter, gamma1=gamma, gamma2=gamma)

    # Build level 1 first
    U1 = solver.build_level1()
    root = adapter.root()

    print(f"\nStarting with Level 1 EPF at root: {len(U1[root].points)} points")

    # Manually trace through one backup
    s = root
    aLs = adapter.A1(s)

    print(f"\nLeader has {len(aLs)} actions at root: {aLs}")

    # For each leader action, compute follower envelope
    for aL_idx, aL in enumerate(aLs[:2]):  # Just check first 2 leader actions
        print(f"\n  --- Leader Action {aL_idx}: {aL} ---")

        aFs = adapter.A2(s, aL)
        print(f"  Follower has {len(aFs)} actions: {aFs}")

        # For each follower action, compute transformed EPF
        transformed = []
        for aF_idx, aF in enumerate(aFs):
            sp = adapter.step(s, aL, aF)
            cont = U1[sp]
            r1, r2 = adapter.reward(s, aL, aF)

            r1f = Fraction(r1).limit_denominator(10**6)
            r2f = Fraction(r2).limit_denominator(10**6)

            curve = transform_dual(cont, solver.gamma1, solver.gamma2, r1f, r2f, origin=None)
            transformed.append(curve)

            print(f"    Follower action {aF_idx} ({aF}): r1={r1}, r2={r2}")
            print(f"      Continuation EPF: {len(cont.points)} points")
            print(f"      Transformed EPF: {len(curve.points)} points")
            for i, pt in enumerate(curve.points[:3]):
                print(f"        {i}: ({float(pt.follower_payoff):.6f}, {float(pt.leader_payoff):.6f})")

        # Merge all transformed curves
        print(f"\n  Merging {len(transformed)} transformed curves...")
        merged = []
        for c in transformed:
            merged.extend(c.points)

        print(f"  After merge: {len(merged)} total points")

        # Check for duplicates BEFORE UCE
        x_values_before = [float(pt.follower_payoff) for pt in merged]
        from collections import Counter
        dup_before = {x: count for x, count in Counter(x_values_before).items() if count > 1}

        if dup_before:
            print(f"  ⚠️  DUPLICATES BEFORE UCE:")
            for x, count in dup_before.items():
                print(f"    x={x:.6f} appears {count} times")
                # Show which follower actions contributed
                for i, pt in enumerate(merged):
                    if abs(float(pt.follower_payoff) - x) < 1e-9:
                        # Find which curve this came from
                        cum_len = 0
                        for curve_idx, curve in enumerate(transformed):
                            if i < cum_len + len(curve.points):
                                pt_in_curve = i - cum_len
                                print(f"      Point {i} from follower action {curve_idx}, point {pt_in_curve}")
                                print(f"        Fraction: {pt.follower_payoff}")
                                break
                            cum_len += len(curve.points)

        # Compute UCE
        follower_env = EPF(merged).upper_concave_envelope()

        print(f"  After UCE: {len(follower_env.points)} points")

        # Check for duplicates AFTER UCE
        x_values_after = [float(pt.follower_payoff) for pt in follower_env.points]
        dup_after = {x: count for x, count in Counter(x_values_after).items() if count > 1}

        if dup_after:
            print(f"  ⚠️  DUPLICATES AFTER UCE:")
            for x, count in dup_after.items():
                print(f"    x={x:.6f} appears {count} times")
                for i, pt in enumerate(follower_env.points):
                    if abs(float(pt.follower_payoff) - x) < 1e-9:
                        print(f"      Point {i}: Fraction = {pt.follower_payoff}")


def compare_transform_dual_implementations():
    """Compare how generic solver and reference solver do affine transforms"""
    print("\n" + "=" * 80)
    print("Comparing Transform Implementations")
    print("=" * 80)

    # Create a test EPF
    test_points = [
        EPFPoint(Fraction(10), Fraction(5)),
        EPFPoint(Fraction(20), Fraction(10)),
        EPFPoint(Fraction(30), Fraction(15)),
    ]
    test_epf = EPF(test_points)

    gamma1 = Fraction(1, 2)  # 0.5
    gamma2 = Fraction(1, 2)
    r1 = Fraction(3)
    r2 = Fraction(7)

    print("\nTest EPF:")
    for pt in test_epf.points:
        print(f"  ({float(pt.follower_payoff)}, {float(pt.leader_payoff)})")

    print(f"\nTransform parameters: γ1={float(gamma1)}, γ2={float(gamma2)}, r1={float(r1)}, r2={float(r2)}")

    # Generic solver's transform_dual
    from src.solvers.generic_leader_first_epf import transform_dual
    result_generic = transform_dual(test_epf, gamma1, gamma2, r1, r2, origin=None)

    print(f"\nGeneric transform_dual result:")
    for pt in result_generic.points:
        print(f"  ({float(pt.follower_payoff)}, {float(pt.leader_payoff)})")
        print(f"    Fractions: ({pt.follower_payoff}, {pt.leader_payoff})")

    # Reference solver's transform
    result_ref = EPF.transform_with(gamma1, r1, r2, test_epf, origin=None)

    print(f"\nReference EPF.transform_with result:")
    for pt in result_ref.points:
        print(f"  ({float(pt.follower_payoff)}, {float(pt.leader_payoff)})")
        print(f"    Fractions: ({pt.follower_payoff}, {pt.leader_payoff})")

    # Check if they're identical
    print(f"\nAre results identical?")
    if len(result_generic.points) == len(result_ref.points):
        all_match = True
        for i, (pg, pr) in enumerate(zip(result_generic.points, result_ref.points)):
            x_match = pg.follower_payoff == pr.follower_payoff
            y_match = pg.leader_payoff == pr.leader_payoff
            print(f"  Point {i}: x_match={x_match}, y_match={y_match}")
            if not (x_match and y_match):
                all_match = False

        if all_match:
            print("\n✅ Transform implementations are identical!")
        else:
            print("\n⚠️  Transform implementations produce different fractions!")
    else:
        print(f"  Different number of points: {len(result_generic.points)} vs {len(result_ref.points)}")


def main():
    forest_map = np.array([
        [[5, 2], [3, 8], [7, 1]],
        [[2, 9], [8, 3], [4, 6]],
        [[6, 1], [1, 7], [9, 4]]
    ])

    gamma = 0.5

    # Compare transform implementations first
    compare_transform_dual_implementations()

    # Trace both solvers at root state
    adapter = create_infinite_forest_from_quickstart()
    root = adapter.root()

    solver_generic = trace_epf_construction_generic(adapter, gamma, root, max_iters=3)

    mdp = ForestCollectionMDP(
        grid_size=(3, 3),
        forest_map=forest_map,
        leader_start=(0, 0),
        follower_start=(0, 0),
        max_steps_leader=1000,
        max_steps_follower=1000,
        leader_starts_first=True
    )
    root_key = ((0, 0), (0, 0))
    solver_ref = trace_epf_construction_reference(mdp, gamma, root_key, max_iters=3)

    # Deep dive into backup
    deep_dive_backup(adapter, gamma)

    print("\n" + "=" * 80)
    print("DIAGNOSIS COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()
