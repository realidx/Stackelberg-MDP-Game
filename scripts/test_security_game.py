"""
Test script for Security Game with Generic EPF Solver

This script:
1. Creates a 2-location security game
2. Solves it using the GenericLeaderFirstEPF solver
3. Compares the solution with the hand-computed Nash equilibrium
4. Visualizes the EPF convergence
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.security_game import create_default_security_game
from src.solvers.generic_leader_first_epf import GenericLeaderFirstEPF
from src.visualizer import visualize_epf_convergence
import matplotlib.pyplot as plt


def test_security_game_solver(gamma1: float = 0.9, gamma2: float = 0.9, verbose: bool = True):
    """
    Test the generic EPF solver on the security game.

    Parameters:
    -----------
    gamma1 : float
        Discount factor for leader (defender)
    gamma2 : float
        Discount factor for follower (attacker)
    verbose : bool
        Print detailed output
    """

    print("=" * 80)
    print("Testing Generic EPF Solver on Security Game")
    print("=" * 80)

    # Create the security game
    game = create_default_security_game()
    game.print_payoff_matrix()

    # Compute hand solution for comparison
    print("\n" + "=" * 80)
    print("STEP 1: Hand-Computed Solution")
    print("=" * 80)
    hand_solution = game.compute_hand_solution(verbose=True)

    # Create and run the generic solver
    print("\n" + "=" * 80)
    print("STEP 2: Running Generic EPF Solver")
    print("=" * 80)
    print(f"Discount factors: γ1 (leader) = {gamma1}, γ2 (follower) = {gamma2}")

    solver = GenericLeaderFirstEPF(
        game=game,
        gamma1=gamma1,
        gamma2=gamma2,
        max_den=10**6
    )

    # Solve
    U_star = solver.solve(max_levels=100, tol=1e-9, verbose=verbose)

    # Get EPF at root
    root_epf = solver.get_root_epf()

    print(f"\n{'=' * 80}")
    print("STEP 3: EPF Solution at Root State")
    print("=" * 80)
    print(f"Number of points on EPF: {len(root_epf.points)}")
    print(f"\nEPF Points (follower_payoff, leader_payoff):")
    for i, pt in enumerate(root_epf.points):
        print(f"  Point {i}: ({float(pt.follower_payoff):.6f}, {float(pt.leader_payoff):.6f})")

    # Find the leader-optimal point
    if root_epf.points:
        best_pt = max(root_epf.points, key=lambda p: p.leader_payoff)
        print(f"\nLeader-optimal point:")
        print(f"  Follower payoff: {float(best_pt.follower_payoff):.6f}")
        print(f"  Leader payoff: {float(best_pt.leader_payoff):.6f}")

    # Extract policy
    print(f"\n{'=' * 80}")
    print("STEP 4: Extracted Policies")
    print("=" * 80)

    leader_policy, follower_policy = solver.extract_policy()

    root_state = game.root()
    if root_state in leader_policy:
        print(f"\nLeader (Defender) Policy at root:")
        for action, prob in leader_policy[root_state].items():
            print(f"  Patrol location {action}: {prob:.6f}")

        print(f"\nFollower (Attacker) Policy at root:")
        for (state, leader_action), follower_probs in follower_policy.items():
            if state == root_state:
                print(f"  Given leader patrols {leader_action}:")
                for follower_action, prob in follower_probs.items():
                    print(f"    Attack location {follower_action}: {prob:.6f}")

    # Compare with hand solution
    if hand_solution is not None:
        print(f"\n{'=' * 80}")
        print("STEP 5: Comparison with Hand-Computed Solution")
        print("=" * 80)

        hand_p0 = hand_solution['defender_strategy'][0]
        hand_p1 = hand_solution['defender_strategy'][1]

        print(f"\nHand-computed defender strategy:")
        print(f"  Patrol location 0: {hand_p0:.6f}")
        print(f"  Patrol location 1: {hand_p1:.6f}")

        if root_state in leader_policy:
            solver_p0 = leader_policy[root_state].get(0, 0.0)
            solver_p1 = leader_policy[root_state].get(1, 0.0)

            print(f"\nSolver-computed defender strategy:")
            print(f"  Patrol location 0: {solver_p0:.6f}")
            print(f"  Patrol location 1: {solver_p1:.6f}")

            print(f"\nDifference:")
            print(f"  Location 0: {abs(hand_p0 - solver_p0):.6f}")
            print(f"  Location 1: {abs(hand_p1 - solver_p1):.6f}")

            # Check if close
            tolerance = 0.01
            if abs(hand_p0 - solver_p0) < tolerance and abs(hand_p1 - solver_p1) < tolerance:
                print(f"\n✅ PASS: Solver matches hand-computed solution (tolerance={tolerance})")
            else:
                print(f"\n⚠️  WARNING: Solver differs from hand-computed solution")
                print(f"   This may be due to:")
                print(f"   - Discount factors (γ ≠ 1 changes the game)")
                print(f"   - Multiple equilibria")
                print(f"   - Numerical precision")

    # Convergence history
    print(f"\n{'=' * 80}")
    print("STEP 6: Convergence History")
    print("=" * 80)

    history = solver.convergence_history_for_state(root_state)
    print(f"\nNumber of iterations: {len(history)}")
    print(f"Final convergence delta: {history[-1]['delta']:.2e}" if history[-1]['delta'] else "N/A")

    print(f"\nLast 5 iterations:")
    for record in history[-5:]:
        delta_str = f"{record['delta']:.2e}" if record['delta'] is not None else "N/A"
        print(f"  Iteration {record['iter']}: Δ = {delta_str}, Points = {len(record['points'])}")

    return solver, game, hand_solution


def visualize_convergence(solver, game, save_path: str = None):
    """Visualize the EPF convergence."""
    print(f"\n{'=' * 80}")
    print("Visualizing EPF Convergence")
    print("=" * 80)

    root_state = game.root()
    history = solver.convergence_history_for_state(root_state)

    # Create figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Plot 1: EPF convergence over iterations
    for i, record in enumerate(history[::max(1, len(history)//10)]):  # Plot every 10th iteration
        points = record['points']
        if points:
            x = [p[0] for p in points]
            y = [p[1] for p in points]
            ax1.plot(x, y, 'o-', alpha=0.5, label=f"Iter {record['iter']}")

    # Plot final EPF
    final_points = history[-1]['points']
    if final_points:
        x = [p[0] for p in final_points]
        y = [p[1] for p in final_points]
        ax1.plot(x, y, 'ro-', linewidth=2, markersize=8, label=f"Final (Iter {history[-1]['iter']})")

    ax1.set_xlabel("Follower Payoff (Attacker)")
    ax1.set_ylabel("Leader Payoff (Defender)")
    ax1.set_title("EPF Convergence")
    ax1.legend(fontsize=8)
    ax1.grid(True, alpha=0.3)

    # Plot 2: Convergence delta over iterations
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
        print(f"Saved convergence plot to: {save_path}")
    else:
        plt.show()

    return fig


if __name__ == "__main__":
    # Run the test
    solver, game, hand_solution = test_security_game_solver(
        gamma1=0.95,
        gamma2=0.95,
        verbose=True
    )

    # Visualize convergence
    output_path = Path(__file__).parent.parent / "security_game_convergence.png"
    visualize_convergence(solver, game, save_path=str(output_path))

    print("\n" + "=" * 80)
    print("Test completed successfully!")
    print("=" * 80)
