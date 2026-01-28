"""
Security Game: A classic Stackelberg game for testing the generic EPF solver.

Game Setup:
-----------
- Leader (Defender): Chooses which location to patrol
- Follower (Attacker): Observes patrol choice and chooses where to attack
- Locations have different values (high-value vs low-value targets)

This is a stateless game (single state) that repeats with discount factor.

Example 2-location game:
- Location 1 (High-value target): More valuable if successfully attacked
- Location 2 (Low-value target): Less valuable but still worth attacking

Payoff Structure:
- If defender catches attacker: Defender wins (+10), Attacker loses (-10)
- If attacker succeeds at high-value: Defender loses (-5), Attacker wins (+5)
- If attacker succeeds at low-value: Defender loses (-2), Attacker wins (+2)

Known Optimal Solution (2 locations):
-------------------------------------
The defender should mix strategies to make the attacker indifferent.
Let p = probability of patrolling location 1.

Attacker's expected payoff from attacking location 1:
  EU_attack1(p) = p*(-10) + (1-p)*(+3) = 3 - 13p

Attacker's expected payoff from attacking location 2:
  EU_attack2(p) = p*(+5) + (1-p)*(-10) = -10 + 15p

Indifference: 3 - 13p = -10 + 15p
=> 13 = 28p
=> p* = 13/28 ≈ 0.464

With this mixing, the defender achieves the security game equilibrium.
"""

from typing import List, Tuple, Any
from dataclasses import dataclass
from src.solvers.generic_leader_first_epf import LeaderFirstGameAdapter


@dataclass(frozen=True)
class SecurityState:
    """State in the security game. For simplicity, we use a single stateless game."""
    stage: int = 0  # Stage number (for infinite horizon, always returns to same state)

    def __str__(self):
        return f"s{self.stage}"


class SecurityGameAdapter(LeaderFirstGameAdapter):
    """
    Adapter for a 2-location security game.

    Parameters:
    -----------
    num_locations : int
        Number of locations (default: 2)

    payoff_catch : tuple
        Payoff when defender catches attacker: (defender_reward, attacker_reward)
        Default: (10, -10)

    payoff_success : list of tuples
        Payoffs when attacker succeeds at each location: [(def_loss_i, att_gain_i), ...]
        Default for 2 locations: [(-3, +3), (-5, +5)]  # loc1=high-value, loc2=low-value
    """

    def __init__(self,
                 num_locations: int = 2,
                 payoff_catch: Tuple[float, float] = (10.0, -10.0),
                 payoff_success: List[Tuple[float, float]] = None):
        self.num_locations = num_locations
        self.payoff_catch = payoff_catch

        if payoff_success is None:
            # Default: location 0 is high-value, location 1 is low-value
            self.payoff_success = [(-3.0, +3.0), (-5.0, +5.0)]
        else:
            self.payoff_success = payoff_success

        assert len(self.payoff_success) == num_locations, \
            f"payoff_success must have {num_locations} entries"

        # Single state for stateless game
        self.state_s0 = SecurityState(stage=0)

    def states(self) -> List[Any]:
        """Return all states in the game."""
        return [self.state_s0]

    def root(self) -> Any:
        """Return the initial state."""
        return self.state_s0

    def A1(self, s: Any) -> List[Any]:
        """Leader (defender) actions: patrol location i for i in [0, num_locations-1]."""
        return list(range(self.num_locations))

    def A2(self, s: Any, a1: Any) -> List[Any]:
        """Follower (attacker) actions: attack location j for j in [0, num_locations-1]."""
        return list(range(self.num_locations))

    def step(self, s: Any, a1: Any, a2: Any) -> Any:
        """
        Transition function. For stateless game, always returns to the same state.
        In infinite horizon, this represents the start of the next round.
        """
        return self.state_s0

    def reward(self, s: Any, a1: Any, a2: Any) -> Tuple[float, float]:
        """
        Compute immediate rewards for (leader, follower).

        a1: defender patrols location a1
        a2: attacker attacks location a2

        Returns: (defender_reward, attacker_reward)
        """
        if a1 == a2:
            # Defender catches attacker
            return self.payoff_catch
        else:
            # Attacker succeeds at location a2
            return self.payoff_success[a2]

    def get_payoff_matrix(self) -> List[List[Tuple[float, float]]]:
        """
        Return the payoff matrix for visualization/debugging.
        Matrix[i][j] = reward when defender patrols i and attacker attacks j.

        Returns: List of rows, where each row is a list of (defender, attacker) payoffs.
        """
        matrix = []
        for patrol_loc in range(self.num_locations):
            row = []
            for attack_loc in range(self.num_locations):
                payoff = self.reward(self.state_s0, patrol_loc, attack_loc)
                row.append(payoff)
            matrix.append(row)
        return matrix

    def print_payoff_matrix(self):
        """Print the payoff matrix in a readable format."""
        matrix = self.get_payoff_matrix()
        print("\nSecurity Game Payoff Matrix")
        print("=" * 60)
        print("Rows: Defender patrol locations")
        print("Cols: Attacker attack locations")
        print("Format: (Defender, Attacker)")
        print("-" * 60)

        # Header
        header = "        " + "  ".join([f"Attack{i}" for i in range(self.num_locations)])
        print(header)
        print("-" * 60)

        # Rows
        for i, row in enumerate(matrix):
            row_str = f"Patrol{i}  "
            row_str += "  ".join([f"{p}" for p in row])
            print(row_str)
        print("=" * 60)

    def compute_hand_solution(self, verbose: bool = True) -> dict:
        """
        Compute the known Nash equilibrium solution for 2-location game by hand.

        Returns:
        --------
        dict with keys:
            - 'defender_strategy': [p0, p1] probabilities of patrolling each location
            - 'attacker_best_response': Expected payoffs for attacking each location
            - 'equilibrium_value': (defender_value, attacker_value)
        """
        if self.num_locations != 2:
            if verbose:
                print("Hand solution only implemented for 2-location game.")
            return None

        # Payoff matrix
        # Let p = prob of patrolling location 0
        # Attacker's EU from attacking loc 0: p * payoff_catch[1] + (1-p) * payoff_success[0][1]
        # Attacker's EU from attacking loc 1: p * payoff_success[1][1] + (1-p) * payoff_catch[1]

        catch_att = self.payoff_catch[1]  # Attacker payoff when caught
        success_0_att = self.payoff_success[0][1]  # Attacker payoff success at loc 0
        success_1_att = self.payoff_success[1][1]  # Attacker payoff success at loc 1

        # EU_attack0(p) = p * catch_att + (1-p) * success_0_att
        # EU_attack1(p) = p * success_1_att + (1-p) * catch_att

        # Indifference: EU_attack0(p) = EU_attack1(p)
        # p * catch_att + (1-p) * success_0_att = p * success_1_att + (1-p) * catch_att
        # p * catch_att - p * success_1_att = (1-p) * catch_att - (1-p) * success_0_att
        # p * (catch_att - success_1_att) = catch_att - success_0_att - p * (catch_att - success_0_att)
        # p * (catch_att - success_1_att + catch_att - success_0_att) = catch_att - success_0_att
        # p * (2*catch_att - success_1_att - success_0_att) = catch_att - success_0_att

        numerator = catch_att - success_0_att
        denominator = 2 * catch_att - success_1_att - success_0_att

        if denominator == 0:
            if verbose:
                print("Cannot compute mixed strategy (denominator = 0)")
            return None

        p_star = numerator / denominator

        # Defender's expected payoff with optimal mixing
        catch_def = self.payoff_catch[0]
        success_0_def = self.payoff_success[0][0]
        success_1_def = self.payoff_success[1][0]

        # Attacker will be indifferent and can attack anywhere
        # Assume attacker attacks loc 0 (or any mixed strategy)
        # Defender's EU = p * catch_def + (1-p) * success_0_def (if attacker attacks 0)
        defender_value_if_attack0 = p_star * catch_def + (1 - p_star) * success_0_def
        defender_value_if_attack1 = p_star * success_1_def + (1 - p_star) * catch_def

        # Attacker is indifferent, so expected payoff from attacking 0 or 1 is same
        attacker_value = p_star * catch_att + (1 - p_star) * success_0_att

        result = {
            'defender_strategy': [p_star, 1 - p_star],
            'defender_value_if_attack0': defender_value_if_attack0,
            'defender_value_if_attack1': defender_value_if_attack1,
            'attacker_value_at_equilibrium': attacker_value,
        }

        if verbose:
            print("\n" + "=" * 60)
            print("Hand-Computed Nash Equilibrium (2-location Security Game)")
            print("=" * 60)
            print(f"Defender optimal strategy: Patrol loc0 with prob {p_star:.4f}")
            print(f"                          Patrol loc1 with prob {1-p_star:.4f}")
            print(f"\nAttacker is indifferent between locations (mixed equilibrium)")
            print(f"Attacker expected payoff: {attacker_value:.4f}")
            print(f"Defender expected payoff (if attacker attacks loc0): {defender_value_if_attack0:.4f}")
            print(f"Defender expected payoff (if attacker attacks loc1): {defender_value_if_attack1:.4f}")
            print("=" * 60 + "\n")

        return result


def create_default_security_game() -> SecurityGameAdapter:
    """Create the default 2-location security game for testing."""
    return SecurityGameAdapter(
        num_locations=2,
        payoff_catch=(10.0, -10.0),
        payoff_success=[(-3.0, +3.0), (-5.0, +5.0)]  # loc0=high-value, loc1=low-value
    )


if __name__ == "__main__":
    # Demo the security game
    print("Security Game Adapter Demo")
    print("=" * 60)

    game = create_default_security_game()
    game.print_payoff_matrix()

    print("\n\nTesting adapter interface:")
    print(f"States: {game.states()}")
    print(f"Root: {game.root()}")
    print(f"Leader actions at root: {game.A1(game.root())}")
    print(f"Follower actions given leader=0: {game.A2(game.root(), 0)}")
    print(f"Step(s0, patrol=0, attack=1): {game.step(game.root(), 0, 1)}")
    print(f"Reward(s0, patrol=0, attack=1): {game.reward(game.root(), 0, 1)}")

    print("\n\n" + "=" * 60)
    game.compute_hand_solution(verbose=True)
