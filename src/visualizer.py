from typing import List, Dict, Optional, Any
import numpy as np
from matplotlib import pyplot as plt
from src.forest_game import GameState, Action, ForestCollectionMDP


def visualize_solution(actions: List[Action], initial_state: GameState, mdp: ForestCollectionMDP, title: str = "Game Solution"):
    """
    Visualize the solution path on the forest grid as a standalone function
    
    Args:
        actions: List of actions taken during the game
        initial_state: Initial game state
        mdp: The ForestCollectionMDP instance
        title: Optional title for the visualization
    """
    # Simulate to get full trajectory
    states = [initial_state]
    current_state = initial_state

    for action in actions:
        if current_state.is_terminal():
            break
        current_state = mdp.transition(current_state, action)
        states.append(current_state)

    # Determine who starts first
    first_player = "Leader" if initial_state.turn is True else "Follower" if initial_state.turn is False else "Simultaneous"
    
    # Create visualization with turn information
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    # Plot 1: Forest with paths
    wood_map = mdp.forest_map[:, :, 0].T
    fruit_map = mdp.forest_map[:, :, 1].T

    # Show combined resource map
    combined_map = wood_map + fruit_map
    im = ax1.imshow(combined_map, cmap='YlOrBr', origin='lower', alpha=0.7)

    # Extract leader and follower paths
    leader_path = [(state.leader_pos[0], state.leader_pos[1]) for state in states]
    follower_path = [(state.follower_pos[0], state.follower_pos[1]) for state in states]

    # Plot paths with turn indicators
    leader_x, leader_y = zip(*leader_path)
    follower_x, follower_y = zip(*follower_path)

    ax1.plot(leader_x, leader_y, 'b-o', linewidth=3, markersize=8,
             label='Leader Path', alpha=0.8)
    ax1.plot(follower_x, follower_y, 'r-s', linewidth=3, markersize=8,
             label='Follower Path', alpha=0.8)

    # Mark starting positions with special indicators for who goes first
    if first_player == "Leader":
        ax1.plot(leader_x[0], leader_y[0], 'b*', markersize=16, label='Leader Start (1st)')
        ax1.plot(follower_x[0], follower_y[0], 'ro', markersize=12, label='Follower Start (2nd)')
    elif first_player == "Follower":
        ax1.plot(leader_x[0], leader_y[0], 'bo', markersize=12, label='Leader Start (2nd)')
        ax1.plot(follower_x[0], follower_y[0], 'r*', markersize=16, label='Follower Start (1st)')
    else:
        ax1.plot(leader_x[0], leader_y[0], 'bo', markersize=12, label='Leader Start')
        ax1.plot(follower_x[0], follower_y[0], 'ro', markersize=12, label='Follower Start')

    # Add turn sequence annotations
    for i, state in enumerate(states[1:], 1):
        if i < len(states) - 1:  # Don't annotate the last state
            current_turn = "L" if state.turn is True else "F" if state.turn is False else "S"
            # Add small turn indicators along the paths
            if state.turn is True and i < len(leader_x):
                ax1.annotate(f'{i}L', (leader_x[i], leader_y[i]), 
                           xytext=(3, 3), textcoords='offset points', fontsize=8, color='blue')
            elif state.turn is False and i < len(follower_x):
                ax1.annotate(f'{i}F', (follower_x[i], follower_y[i]), 
                           xytext=(3, 3), textcoords='offset points', fontsize=8, color='red')

    enhanced_title = f"{title} ({first_player} starts first)"
    ax1.set_title(enhanced_title)
    ax1.set_xlabel('X coordinate')
    ax1.set_ylabel('Y coordinate')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Plot 2: Payoffs over time with turn indicators
    leader_payoffs = [state.leader_total_wood for state in states]
    follower_payoffs = [state.follower_total_fruit for state in states]

    steps = list(range(len(states)))
    ax2.plot(steps, leader_payoffs, 'b-o', linewidth=2, label='Leader (Wood)')
    ax2.plot(steps, follower_payoffs, 'r-s', linewidth=2, label='Follower (Fruit)')

    # Add vertical lines to show when each player moves
    for i, state in enumerate(states[:-1]):  # Skip last state since no move follows it
        if state.turn is True:  # Leader's turn
            ax2.axvline(x=i, color='blue', alpha=0.3, linestyle='--', linewidth=1)
        elif state.turn is False:  # Follower's turn
            ax2.axvline(x=i, color='red', alpha=0.3, linestyle='--', linewidth=1)

    ax2.set_xlabel('Game Step')
    ax2.set_ylabel('Cumulative Reward')
    payoff_title = f'Payoff Accumulation ({first_player} starts)'
    ax2.set_title(payoff_title)
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # Add final game info as text
    final_state = states[-1]
    info_text = f"Final: Leader={final_state.leader_total_wood}, Follower={final_state.follower_total_fruit}\n"
    info_text += f"Steps: Leader={initial_state.leader_steps_left - final_state.leader_steps_left}, "
    info_text += f"Follower={initial_state.follower_steps_left - final_state.follower_steps_left}"
    
    fig.suptitle(info_text, y=0.02, fontsize=10, ha='center')

    plt.tight_layout()
    plt.subplots_adjust(bottom=0.1)  # Make room for the info text
    plt.show()


def visualize_epf(epfs: list):
    """
    Visualize the Efficient Pareto Frontier (EPF) points
    
    Args:
        epfs: List of tuples where each tuple is (follower_payoff, leader_payoff)
    """
    if not epfs:
        print("No EPF points to visualize")
        return
    
    # Extract follower and leader payoffs
    follower_payoffs = [point[0] for point in epfs]
    leader_payoffs = [point[1] for point in epfs]
    
    # Create the plot
    plt.figure(figsize=(10, 8))
    
    # Plot EPF points
    plt.scatter(follower_payoffs, leader_payoffs, c='red', s=100, alpha=0.7, edgecolors='black', linewidth=1)
    
    # Sort points by follower payoff to draw connecting lines
    sorted_points = sorted(epfs, key=lambda x: x[0])
    sorted_follower = [point[0] for point in sorted_points]
    sorted_leader = [point[1] for point in sorted_points]
    
    # Connect points to show the frontier
    plt.plot(sorted_follower, sorted_leader, 'b-', alpha=0.5, linewidth=2, label='Pareto Frontier')
    
    # Add labels for each point
    for i, (f_payoff, l_payoff) in enumerate(epfs):
        plt.annotate(f'({f_payoff:.2f}, {l_payoff:.2f})', 
                    (f_payoff, l_payoff), 
                    xytext=(5, 5), textcoords='offset points', 
                    fontsize=9, alpha=0.8)
    
    # Formatting
    plt.xlabel('Follower Payoff')
    plt.ylabel('Leader Payoff')
    plt.title('Efficient Pareto Frontier (EPF)')
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    # Add some padding around the points
    if len(follower_payoffs) > 1:
        x_margin = (max(follower_payoffs) - min(follower_payoffs)) * 0.1
        y_margin = (max(leader_payoffs) - min(leader_payoffs)) * 0.1
        plt.xlim(min(follower_payoffs) - x_margin, max(follower_payoffs) + x_margin)
        plt.ylim(min(leader_payoffs) - y_margin, max(leader_payoffs) + y_margin)
    
    plt.tight_layout()
    plt.show()



def visualize_epf_convergence(
    history: List[Dict[str, Any]],
    highlight_iter: Optional[int] = None,
    title: str = "EPF Convergence",
    cmap: str = "viridis",
    highlight_final: bool = True,
    final_marker: str = 'o',
    final_color: str = 'crimson',
    final_size: int = 70,
    show_count: bool = True,
):
    """
    Overlay EPF frontiers across iterations to show convergence for one state.

    Args:
        history: List of records {"iter": int, "delta": float, "points": [(mu2, u1), ...]}.
        highlight_iter: If set, over-plot this iteration thicker for emphasis.
        title: Matplotlib title string.
        cmap: Name of matplotlib colormap to shade iterations.
    """
    if not history:
        print("No history to visualize")
        return

    # Sort by iteration and compute global bounds for stable view
    H = sorted(history, key=lambda r: r.get("iter", 0))
    all_x = [x for r in H for (x, _) in r.get("points", [])]
    all_y = [y for r in H for (_, y) in r.get("points", [])]
    if not all_x or not all_y:
        print("History has no points")
        return

    # Colormap over iterations (skip first to emphasize evolution)
    max_it = max(r["iter"] for r in H)
    colors = plt.cm.get_cmap(cmap, (max_it + 1) or 1)

    plt.figure(figsize=(8, 6))
    for rec in H:
        pts = rec.get("points", [])
        if len(pts) < 1:
            continue
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        c = colors(rec["iter"] / (max_it if max_it else 1))
        lw = 1.5 if rec["iter"] != highlight_iter else 2.8
        alpha = 0.35 if rec["iter"] != highlight_iter else 0.95
        plt.plot(xs, ys, color=c, alpha=alpha, linewidth=lw)

    # Optionally highlight a specific iteration (e.g., the final frontier)
    if highlight_iter is not None:
        for rec in H:
            if rec["iter"] == highlight_iter and rec.get("points"):
                xs = [p[0] for p in rec["points"]]
                ys = [p[1] for p in rec["points"]]
                plt.plot(xs, ys, color="red", linewidth=3.0, label=f"iter={highlight_iter}")
                break

    # Explicitly highlight the final EPF points and show their count
    if highlight_final and H[-1].get("points"):
        final_xs = [p[0] for p in H[-1]["points"]]
        final_ys = [p[1] for p in H[-1]["points"]]
        plt.scatter(
            final_xs,
            final_ys,
            s=final_size,
            c=final_color,
            marker=final_marker,
            edgecolors='black',
            linewidths=0.8,
            alpha=0.9,
            label=f"final points (N={len(final_xs)})",
        )
        if show_count:
            ax = plt.gca()
            ax.text(
                0.02,
                0.98,
                f"N={len(final_xs)}",
                transform=ax.transAxes,
                va='top',
                ha='left',
                fontsize=10,
                bbox=dict(facecolor='white', alpha=0.6, edgecolor='none'),
            )

    plt.xlabel('Follower Payoff')
    plt.ylabel('Leader Payoff')
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.xlim(min(all_x), max(all_x))
    plt.ylim(min(all_y), max(all_y))
    #if highlight_iter is not None or (highlight_final and H[-1].get("points")):
    #    plt.legend()
    plt.tight_layout()
    plt.show()


def animate_epf_convergence(
    history: List[Dict[str, Any]],
    interval: int = 400,
    repeat: bool = True,
    out_path: Optional[str] = None,
    dpi: int = 100,
    highlight_final: bool = True,
    final_marker: str = 'o',
    final_color: str = 'crimson',
    final_size: int = 60,
    show_count: bool = True,
):
    """
    Animate EPF frontier convergence across iterations for one state.

    Args:
        history: List of records {"iter": int, "delta": float, "points": [(mu2, u1), ...]}.
        interval: Milliseconds between frames.
        repeat: Whether the animation repeats.
        out_path: If provided, save animation (GIF if endswith .gif, else MP4).
        dpi: Save resolution.
    """
    if not history:
        print("No history to animate")
        return

    H = sorted(history, key=lambda r: r.get("iter", 0))
    frames = [rec.get("points", []) for rec in H]
    if not any(frames):
        print("History has no points")
        return

    # Stable axes limits
    all_x = [x for frame in frames for (x, _) in frame]
    all_y = [y for frame in frames for (_, y) in frame]
    xmin, xmax = min(all_x), max(all_x)
    ymin, ymax = min(all_y), max(all_y)

    fig, ax = plt.subplots(figsize=(8, 6))
    line, = ax.plot([], [], 'b-', linewidth=2)
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_xlabel('Follower Payoff')
    ax.set_ylabel('Leader Payoff')
    title = ax.set_title('EPF Convergence (iter=0)')
    ax.grid(True, alpha=0.3)

    # Prepare final-points scatter and count overlay
    if highlight_final and frames[-1]:
        final_xs = [p[0] for p in frames[-1]]
        final_ys = [p[1] for p in frames[-1]]
    else:
        final_xs, final_ys = [], []
    final_scat = ax.scatter([], [], s=final_size, c=final_color, marker=final_marker,
                            edgecolors='black', linewidths=0.8, alpha=0.95,
                            label='final points')
    count_text = ax.text(
        0.02, 0.98, '', transform=ax.transAxes, va='top', ha='left', fontsize=10,
        bbox=dict(facecolor='white', alpha=0.6, edgecolor='none')
    )

    def init():
        line.set_data([], [])
        title.set_text('EPF Convergence (iter=0)')
        # hide final points and count until last frame
        if highlight_final:
            final_scat.set_offsets(np.empty((0, 2)))
            count_text.set_text('')
        return line, title, final_scat, count_text

    def update(i):
        pts = frames[i]
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        line.set_data(xs, ys)
        it = H[i].get("iter", i)
        delta = H[i].get("delta")
        if delta is not None:
            title.set_text(f'EPF Convergence (iter={it}, maxΔ={delta:.3g})')
        else:
            title.set_text(f'EPF Convergence (iter={it})')
        # Show final points only on last frame
        if highlight_final and i == len(frames) - 1 and final_xs:
            final_scat.set_offsets(np.column_stack([final_xs, final_ys]))
            if show_count:
                count_text.set_text(f'N={len(final_xs)}')
        else:
            final_scat.set_offsets(np.empty((0, 2)))
            count_text.set_text('')
        return line, title, final_scat, count_text

    from matplotlib import animation as _animation
    anim = _animation.FuncAnimation(
        fig, update, init_func=init, frames=len(frames), interval=interval, blit=False, repeat=repeat
    )

    if out_path:
        try:
            if out_path.lower().endswith('.gif'):
                writer = _animation.PillowWriter(fps=max(1, int(1000 / max(1, interval))))
                anim.save(out_path, writer=writer, dpi=dpi)
            else:
                # Fallback to PillowWriter MP4 if ffmpeg unavailable
                anim.save(out_path, dpi=dpi)
            print(f"Saved animation to {out_path}")
        except Exception as e:
            print(f"Failed to save animation to {out_path}: {e}")
    else:
        plt.show()

