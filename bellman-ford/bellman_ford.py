#!/usr/bin/env python3
"""
Bellman-Ford Algorithm Visualizer
Step-by-step visualization with real-time graph updates and terminal output.

Implements the algorithm exactly as shown in class:

BELLMAN-FORD(G, w, s)
1  INITIALIZE-SINGLE-SOURCE(G, s)
2  for i = 1 to |G.V| - 1
3      for each edge (u, v) ∈ G.E
4          RELAX(u, v, w)
5  for each edge (u, v) ∈ G.E
6      if v.d > u.d + w(u, v)
7          return FALSE
8  return TRUE
"""

import networkx as nx
import matplotlib.pyplot as plt
import time
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.text import Text
from rich import box

console = Console()


# =============================================================================
# GRAPH DEFINITION (from problem set)
# =============================================================================
# Edges: 1→2(3), 1→3(2), 2→4(12), 2→3(-8), 3→2(9), 3→5(8), 5→4(-2)
# Note: There are TWO edges between nodes 2 and 3:
#   - Edge 2→3 with weight -8
#   - Edge 3→2 with weight 9

def create_graph():
    G = nx.DiGraph()

    # Add nodes (vertices)
    nodes = [1, 2, 3, 4, 5]
    G.add_nodes_from(nodes)

    # Add edges with weights w(u,v)
    edges = [
        (1, 2, 3),    # 1 → 2, weight = 3
        (1, 3, 2),    # 1 → 3, weight = 2
        (2, 4, 12),   # 2 → 4, weight = 12
        (2, 3, -8),   # 2 → 3, weight = -8 (negative!)
        (3, 2, 9),    # 3 → 2, weight = 9  (reverse edge)
        (3, 5, 8),    # 3 → 5, weight = 8
        (5, 4, -2),   # 5 → 4, weight = -2 (negative!)
    ]

    for u, v, w in edges:
        G.add_edge(u, v, weight=w)

    return G


# =============================================================================
# ALGORITHM IMPLEMENTATION (matching class pseudocode)
# =============================================================================

def initialize_single_source(G, s):
    """
    INITIALIZE-SINGLE-SOURCE(G, s)
    Sets s.d = 0, v.d = ∞ for all v ≠ s
    Sets v.π = NIL for all v
    """
    d = {}   # distance estimates
    pi = {}  # predecessor pointers

    for v in G.nodes():
        d[v] = float('inf')
        pi[v] = None

    d[s] = 0
    return d, pi


def relax(u, v, w, d, pi):
    """
    RELAX(u, v, w)
    if v.d > u.d + w(u,v)
        v.d = u.d + w(u,v)
        v.π = u

    Returns True if relaxation updated the distance, False otherwise.
    """
    if d[u] != float('inf') and d[v] > d[u] + w:
        d[v] = d[u] + w
        pi[v] = u
        return True
    return False

# Fixed positions for consistent layout
def get_positions():
    return {
        1: (0, 1),
        2: (1, 2),
        3: (1, 0),
        4: (2.5, 2),
        5: (3, 1),
    }

def draw_graph(G, pos, distances, active_edge=None, updated_node=None, iteration=0, edge_idx=0):
    """Draw the graph with current state."""
    plt.clf()

    # Colors
    node_colors = []
    for node in G.nodes():
        if node == 1:
            node_colors.append('#00d4ff')  # Source - cyan
        elif node == updated_node:
            node_colors.append('#00ff64')  # Updated - green
        else:
            node_colors.append('#4a90d9')  # Regular - blue

    # Edge colors and widths
    edge_colors = []
    edge_widths = []
    for edge in G.edges():
        if active_edge and edge == active_edge:
            edge_colors.append('#ffc800')  # Active - yellow
            edge_widths.append(3.0)
        else:
            edge_colors.append('#888888')
            edge_widths.append(1.5)

    # Draw edges
    nx.draw_networkx_edges(
        G, pos,
        edge_color=edge_colors,
        width=edge_widths,
        arrows=True,
        arrowsize=20,
        arrowstyle='-|>',
        connectionstyle='arc3,rad=0.1',
        node_size=2000,
    )

    # Draw edge labels
    edge_labels = nx.get_edge_attributes(G, 'weight')
    nx.draw_networkx_edge_labels(
        G, pos,
        edge_labels=edge_labels,
        font_size=12,
        font_weight='bold',
        label_pos=0.3,
    )

    # Draw nodes
    nx.draw_networkx_nodes(
        G, pos,
        node_color=node_colors,
        node_size=2000,
        edgecolors='white',
        linewidths=2,
    )

    # Draw node labels
    nx.draw_networkx_labels(
        G, pos,
        font_size=16,
        font_weight='bold',
        font_color='white',
    )

    # Draw distance labels below nodes
    for node, (x, y) in pos.items():
        dist = distances[node]
        dist_str = '∞' if dist == float('inf') else str(dist)
        color = '#00ff64' if node == updated_node else '#ffc800'
        plt.text(x, y - 0.35, f'd={dist_str}',
                fontsize=11, ha='center', fontweight='bold', color=color)

    # Title
    plt.title(f'Bellman-Ford Algorithm - Iteration {iteration}, Edge {edge_idx + 1}/7',
              fontsize=14, fontweight='bold', pad=20)

    plt.axis('off')
    plt.tight_layout()

def print_step_info(edge, old_dist, new_dist, distances, relaxed, iteration, edge_idx, relaxation_order):
    """Print formatted step information to terminal."""
    console.print()

    # Header
    header = Text()
    header.append(f"━━━ Iteration {iteration + 1}, Step {edge_idx + 1}/7 ", style="bold cyan")
    header.append("━" * 40, style="cyan")
    console.print(header)

    # Edge being relaxed
    u, v = edge
    weight = edges_dict[(u, v)]

    edge_panel = Panel(
        f"[bold yellow]Relaxing edge ({u}, {v})[/bold yellow]\n"
        f"Weight: [bold]{weight}[/bold]",
        title="Current Edge",
        border_style="yellow",
        padding=(0, 2),
    )
    console.print(edge_panel)

    # Relaxation check
    from_dist = distances[u]

    if from_dist == float('inf'):
        console.print(f"  d[{u}] = ∞ → [dim]Cannot relax (source unreachable)[/dim]")
    else:
        new_potential = from_dist + weight
        console.print(f"  d[{u}] + weight = {from_dist} + ({weight}) = [bold]{new_potential}[/bold]")
        console.print(f"  Current d[{v}] = [bold]{'∞' if old_dist == float('inf') else old_dist}[/bold]")

        if relaxed:
            console.print(f"  [bold green]✓ UPDATE![/bold green] {new_potential} < {'∞' if old_dist == float('inf') else old_dist}")
            console.print(f"  d[{v}]: {'∞' if old_dist == float('inf') else old_dist} → [bold green]{new_dist}[/bold green]")
        else:
            console.print(f"  [dim]✗ No update: {new_potential} ≥ {old_dist}[/dim]")

    # Distance table
    table = Table(title="Current Distances", box=box.ROUNDED, border_style="blue")
    for i in range(1, 6):
        style = "bold green" if i == v and relaxed else ("bold cyan" if i == 1 else "white")
        table.add_column(f"Node {i}", justify="center", style=style)

    row = []
    for i in range(1, 6):
        d = distances[i]
        val = '∞' if d == float('inf') else str(d)
        row.append(val)
    table.add_row(*row)

    console.print(table)

    # Edge order progress
    order_text = Text("Edge order: ")
    for idx, (eu, ev) in enumerate(relaxation_order):
        if idx < edge_idx:
            order_text.append(f"({eu},{ev}) ", style="green")
        elif idx == edge_idx:
            order_text.append(f"({eu},{ev}) ", style="bold yellow")
        else:
            order_text.append(f"({eu},{ev}) ", style="dim")
    console.print(order_text)

def print_iteration_summary(iteration, distances):
    """Print summary at end of iteration."""
    console.print()
    summary = Panel(
        f"[bold]End of Iteration {iteration + 1}[/bold]\n\n"
        f"Distances: d[1]={distances[1]}, d[2]={distances[2]}, "
        f"d[3]={distances[3]}, d[4]={distances[4]}, d[5]={distances[5]}",
        title=f"Iteration {iteration + 1} Complete",
        border_style="green",
        padding=(0, 2),
    )
    console.print(summary)
    console.print()

def get_path(pi, v):
    """Reconstruct path from source to v using predecessor pointers."""
    path = []
    current = v
    while current is not None:
        path.append(current)
        current = pi[current]
    path.reverse()
    return path


def print_final_results(d, pi):
    """Print final results with shortest paths."""
    console.print()

    # Build path strings
    paths = {}
    for v in range(1, 6):
        path = get_path(pi, v)
        paths[v] = "→".join(map(str, path)) if len(path) > 1 else "source"

    console.print(Panel.fit(
        "[bold green]Algorithm Complete! Returns TRUE[/bold green]\n\n"
        "[bold]Shortest paths from source s = 1:[/bold]\n\n"
        f"  Node 1: d[1] = [bold]0[/bold]  (source)\n"
        f"  Node 2: d[2] = [bold]{d[2]}[/bold]  π[2] = {pi[2]}  path: {paths[2]}\n"
        f"  Node 3: d[3] = [bold]{d[3]}[/bold]  π[3] = {pi[3]}  path: {paths[3]}\n"
        f"  Node 4: d[4] = [bold]{d[4]}[/bold]  π[4] = {pi[4]}  path: {paths[4]}\n"
        f"  Node 5: d[5] = [bold]{d[5]}[/bold]  π[5] = {pi[5]}  path: {paths[5]}\n\n"
        "[dim]Note: The negative weight on edge (2,3) = -8 enables shorter paths![/dim]",
        title="Final Results",
        border_style="green",
    ))

# Global edge dict for easy lookup
edges_dict = {
    (1, 2): 3,
    (1, 3): 2,
    (2, 3): -8,
    (2, 4): 12,
    (3, 2): 9,
    (3, 5): 8,
    (5, 4): -2,
}

def bellman_ford_visualizer(step_delay=1.5, auto_mode=False):
    """
    Run Bellman-Ford with visualization.

    Follows the class pseudocode exactly:
    BELLMAN-FORD(G, w, s)
    1  INITIALIZE-SINGLE-SOURCE(G, s)
    2  for i = 1 to |G.V| - 1
    3      for each edge (u, v) ∈ G.E
    4          RELAX(u, v, w)
    5  for each edge (u, v) ∈ G.E
    6      if v.d > u.d + w(u, v)
    7          return FALSE
    8  return TRUE
    """

    # Create graph
    G = create_graph()
    pos = get_positions()

    # Source vertex
    s = 1

    # ==========================================================================
    # Line 1: INITIALIZE-SINGLE-SOURCE(G, s)
    # ==========================================================================
    d, pi = initialize_single_source(G, s)

    # Edge relaxation order (from problem set solution)
    relaxation_order = [
        (1, 2), (2, 4), (2, 3), (1, 3), (3, 2), (3, 5), (5, 4)
    ]

    # Setup matplotlib
    plt.ion()
    fig = plt.figure(figsize=(10, 7))
    fig.patch.set_facecolor('#1a1a2e')

    # Initial display
    console.clear()
    console.print(Panel.fit(
        "[bold cyan]Bellman-Ford Algorithm Visualizer[/bold cyan]\n\n"
        "[bold]BELLMAN-FORD(G, w, s)[/bold]\n"
        "1  INITIALIZE-SINGLE-SOURCE(G, s)\n"
        "2  [bold yellow]for i = 1 to |G.V| - 1[/bold yellow]\n"
        "3      for each edge (u, v) ∈ G.E\n"
        "4          RELAX(u, v, w)\n"
        "5  for each edge (u, v) ∈ G.E\n"
        "6      if v.d > u.d + w(u, v)\n"
        "7          return FALSE\n"
        "8  return TRUE\n\n"
        f"Graph: |V| = 5, |E| = 7    Source: s = {s}\n"
        f"Edge order: {', '.join(f'({u},{v})' for u,v in relaxation_order)}\n\n"
        "[dim]Press Enter to step through, or 'q' to quit[/dim]",
        title="Algorithm",
        border_style="cyan",
    ))

    draw_graph(G, pos, d, iteration=0, edge_idx=-1)
    plt.pause(0.1)

    if not auto_mode:
        input("\nPress Enter to start...")
    else:
        time.sleep(step_delay)

    # ==========================================================================
    # Lines 2-4: Main loop - for i = 1 to |G.V| - 1
    # ==========================================================================
    num_iterations = len(G.nodes()) - 1  # |V| - 1 = 4

    for i in range(1, num_iterations + 1):  # i = 1 to |V| - 1
        # Line 3: for each edge (u, v) ∈ G.E
        for edge_idx, (u, v) in enumerate(relaxation_order):
            console.clear()

            # Get weight w(u, v)
            w = edges_dict[(u, v)]
            old_dist = d[v]

            # Line 4: RELAX(u, v, w)
            relaxed = relax(u, v, w, d, pi)
            updated_node = v if relaxed else None

            # Print step info
            print_step_info(
                (u, v), old_dist, d[v], d,
                relaxed, i - 1, edge_idx, relaxation_order
            )

            # Show predecessor if updated
            if relaxed:
                console.print(f"  [dim]π[{v}] = {u}[/dim]")

            # Update graph
            draw_graph(G, pos, d,
                      active_edge=(u, v),
                      updated_node=updated_node,
                      iteration=i,
                      edge_idx=edge_idx)
            plt.pause(0.1)

            # Wait for user or auto-advance
            if not auto_mode:
                try:
                    user_input = input("\nPress Enter for next step (q to quit): ")
                    if user_input.lower() == 'q':
                        plt.close()
                        return
                except EOFError:
                    pass
            else:
                time.sleep(step_delay)

        # End of iteration summary
        console.clear()
        print_iteration_summary(i - 1, d)
        draw_graph(G, pos, d, iteration=i, edge_idx=6)
        plt.pause(0.1)

        if not auto_mode:
            if i < num_iterations:
                input(f"Press Enter to start iteration {i + 1}...")
        else:
            time.sleep(step_delay)

    # ==========================================================================
    # Lines 5-8: Negative cycle check
    # ==========================================================================
    console.clear()
    console.print(Panel.fit(
        "[bold cyan]Checking for Negative Cycles[/bold cyan]\n\n"
        "[bold]Lines 5-7 of algorithm:[/bold]\n"
        "5  for each edge (u, v) ∈ G.E\n"
        "6      if v.d > u.d + w(u, v)\n"
        "7          return FALSE\n\n"
        "If any edge can still be relaxed, there's a negative cycle.",
        title="Negative Cycle Check",
        border_style="yellow",
    ))

    has_negative_cycle = False
    for (u, v) in relaxation_order:
        w = edges_dict[(u, v)]
        if d[u] != float('inf') and d[v] > d[u] + w:
            has_negative_cycle = True
            console.print(f"[red]Negative cycle detected via edge ({u}, {v})![/red]")
            break

    if not has_negative_cycle:
        console.print("[green]No negative cycle detected. Algorithm returns TRUE.[/green]")

    if not auto_mode:
        input("\nPress Enter to see final results...")
    else:
        time.sleep(step_delay)

    # Final results
    console.clear()
    print_final_results(d, pi)
    draw_graph(G, pos, d, iteration=4, edge_idx=6)

    plt.ioff()
    console.print("\n[dim]Close the graph window to exit.[/dim]")
    plt.show()

if __name__ == "__main__":
    import sys

    # Check for auto mode flag
    auto_mode = '--auto' in sys.argv

    # Get delay from args if provided
    delay = 1.5
    for arg in sys.argv:
        if arg.startswith('--delay='):
            try:
                delay = float(arg.split('=')[1])
            except:
                pass

    console.print("\n[bold]Bellman-Ford Algorithm Visualizer[/bold]")
    console.print("[dim]Interactive mode: Press Enter to advance each step[/dim]")
    console.print("[dim]Auto mode: Use --auto flag (e.g., python bellman_ford.py --auto)[/dim]")
    console.print("[dim]Adjust speed: Use --delay=X flag (e.g., --delay=0.5)[/dim]\n")

    bellman_ford_visualizer(step_delay=delay, auto_mode=auto_mode)
