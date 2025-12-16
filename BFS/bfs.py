#!/usr/bin/env python3
"""
BFS (Breadth-First Search) Algorithm Visualizer
Step-by-step visualization with real-time graph updates and terminal output.

Implements the algorithm exactly as shown in class (CLRS p. 556):

BFS(G, s)
1   for each vertex u in G.V - {s}
2       u.color = WHITE
3       u.d = infinity
4       u.pi = NIL
5   s.color = GRAY
6   s.d = 0
7   s.pi = NIL
8   Q = empty
9   ENQUEUE(Q, s)
10  while Q != empty
11      u = DEQUEUE(Q)
12      for each vertex v in G.Adj[u]
13          if v.color == WHITE
14              v.color = GRAY
15              v.d = u.d + 1
16              v.pi = u
17              ENQUEUE(Q, v)
18      u.color = BLACK
"""

import networkx as nx
import matplotlib.pyplot as plt
import time
from collections import deque
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.text import Text
from rich import box

console = Console()


# =============================================================================
# GRAPH DEFINITION (from problem set)
# =============================================================================
# Graph with vertices: A, B, C, D, F, I, J, K, L
# Two connected components:
#   1. Main component: C-A-F-I-J-K-L
#   2. Isolated component: B-D
# Source: C

def create_graph():
    G = nx.Graph()  # Undirected graph for BFS

    # Add nodes (vertices)
    nodes = ['A', 'B', 'C', 'D', 'F', 'I', 'J', 'K', 'L']
    G.add_nodes_from(nodes)

    # Add edges (undirected)
    edges = [
        ('C', 'A'),
        ('C', 'F'),
        ('A', 'I'),
        ('F', 'I'),
        ('I', 'J'),
        ('J', 'K'),
        ('J', 'L'),
        ('B', 'D'),  # Separate component
    ]

    G.add_edges_from(edges)
    return G


# Adjacency list for easy lookup (matching the order from the solution)
adj_list = {
    'A': ['C', 'I'],
    'B': ['D'],
    'C': ['A', 'F'],
    'D': ['B'],
    'F': ['C', 'I'],
    'I': ['A', 'F', 'J'],
    'J': ['I', 'K', 'L'],
    'K': ['J'],
    'L': ['J'],
}


# =============================================================================
# ALGORITHM IMPLEMENTATION (matching class pseudocode)
# =============================================================================

# Color constants
WHITE = 'WHITE'
GRAY = 'GRAY'
BLACK = 'BLACK'


def initialize_bfs(G, s):
    """
    Lines 1-9 of BFS:
    Initialize all vertices except s to WHITE, d=infinity, pi=NIL
    Set s to GRAY, d=0, pi=NIL
    Create empty queue and enqueue s
    """
    color = {}
    d = {}
    pi = {}

    # Lines 1-4: Initialize all vertices except s
    for u in G.nodes():
        if u != s:
            color[u] = WHITE
            d[u] = float('inf')
            pi[u] = None

    # Lines 5-7: Initialize source
    color[s] = GRAY
    d[s] = 0
    pi[s] = None

    # Lines 8-9: Create queue and enqueue s
    Q = deque([s])

    return color, d, pi, Q


# =============================================================================
# VISUALIZATION
# =============================================================================

def get_positions():
    """Fixed positions matching the problem set layout."""
    return {
        'A': (0, 2),
        'B': (4, 2),
        'C': (0, 0),
        'D': (4, 0),
        'F': (1, 0),
        'I': (1.5, 1.5),
        'J': (2.5, 2),
        'K': (3.5, 1.5),
        'L': (2.5, 0.5),
    }


def draw_graph(G, pos, color, d, Q, active_node=None, active_edge=None, newly_discovered=None):
    """Draw the graph with current state."""
    plt.clf()
    ax = plt.gca()
    ax.set_facecolor('#1a1a2e')

    # Node colors based on BFS color
    node_colors = []
    for node in G.nodes():
        if node == newly_discovered:
            node_colors.append('#ff69b4')  # Newly discovered - pink
        elif node == active_node:
            node_colors.append('#ffc800')  # Currently processing - yellow
        elif color[node] == BLACK:
            node_colors.append('#00ff64')  # Finished (BLACK) - green
        elif color[node] == GRAY:
            node_colors.append('#4a90d9')  # In queue (GRAY) - blue
        else:  # WHITE
            node_colors.append('#888888')  # Undiscovered - gray

    # Edge colors and widths
    edge_colors = []
    edge_widths = []
    for edge in G.edges():
        u, v = edge
        # Check both directions for active edge (undirected graph)
        if active_edge and (edge == active_edge or (edge[1], edge[0]) == active_edge):
            edge_colors.append('#ffc800')  # Active - yellow
            edge_widths.append(3.0)
        else:
            edge_colors.append('#555555')
            edge_widths.append(1.5)

    # Draw edges
    nx.draw_networkx_edges(
        G, pos,
        edge_color=edge_colors,
        width=edge_widths,
        node_size=2000,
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

    # Draw distance and color labels below nodes
    for node, (x, y) in pos.items():
        dist = d[node]
        dist_str = 'inf' if dist == float('inf') else str(dist)
        col = color[node]

        if node == newly_discovered:
            text_color = '#ff69b4'
        elif node == active_node:
            text_color = '#ffc800'
        elif col == BLACK:
            text_color = '#00ff64'
        elif col == GRAY:
            text_color = '#4a90d9'
        else:
            text_color = '#888888'

        plt.text(x, y - 0.4, f'd={dist_str}',
                fontsize=10, ha='center', fontweight='bold', color=text_color)
        plt.text(x, y - 0.6, f'{col}',
                fontsize=8, ha='center', color=text_color)

    # Title showing queue state
    q_str = ', '.join(Q) if Q else 'empty'
    plt.title(f'Queue Q = [{q_str}]',
              fontsize=14, fontweight='bold', pad=20, color='white')

    plt.axis('off')
    plt.tight_layout()


def format_inf(val):
    """Format infinity for display."""
    return 'inf' if val == float('inf') else str(val)


def print_state_table(color, d, pi, Q, nodes):
    """Print current state as a table."""
    table = Table(title="Current State", box=box.ROUNDED, border_style="blue")
    table.add_column("Vertex", justify="center", style="bold")
    table.add_column("color", justify="center")
    table.add_column("d[v]", justify="center")
    table.add_column("pi[v]", justify="center")
    table.add_column("In Queue?", justify="center")

    for v in nodes:
        d_val = format_inf(d[v])
        pi_val = str(pi[v]) if pi[v] else "NIL"

        if color[v] == BLACK:
            style = "[green]BLACK[/green]"
        elif color[v] == GRAY:
            style = "[blue]GRAY[/blue]"
        else:
            style = "[dim]WHITE[/dim]"

        in_queue = "[blue]Yes[/blue]" if v in Q else "[dim]No[/dim]"

        table.add_row(v, style, d_val, pi_val, in_queue)

    console.print(table)


def print_dequeue(u, d_u, Q):
    """Print DEQUEUE operation."""
    q_after = ', '.join(Q) if Q else 'empty'
    console.print(Panel(
        f"[bold yellow]u = DEQUEUE(Q)[/bold yellow]\n\n"
        f"Dequeued: [bold]{u}[/bold] with d[{u}] = [bold]{d_u}[/bold]\n"
        f"Queue after: [{q_after}]",
        title="Line 11: Dequeue",
        border_style="yellow",
    ))


def print_neighbor_check(u, v, v_color, discovered, d_v=None, pi_v=None):
    """Print neighbor check details."""
    if discovered:
        console.print(f"\n  [bold]Checking neighbor {v}:[/bold]")
        console.print(f"    v.color = [dim]WHITE[/dim] (unvisited)")
        console.print(f"    [bold green]DISCOVERED![/bold green]")
        console.print(f"    v.color = WHITE -> [blue]GRAY[/blue]")
        console.print(f"    v.d = {pi_v}.d + 1 = {d_v - 1} + 1 = [bold]{d_v}[/bold]")
        console.print(f"    v.pi = {pi_v}")
        console.print(f"    [dim]ENQUEUE(Q, {v})[/dim]")
    else:
        console.print(f"\n  [dim]Checking neighbor {v}:[/dim]")
        if v_color == GRAY:
            console.print(f"    [dim]v.color = GRAY (already in queue) - skip[/dim]")
        else:
            console.print(f"    [dim]v.color = BLACK (already processed) - skip[/dim]")


def get_path(pi, v):
    """Reconstruct path from source to v using predecessor pointers."""
    if pi[v] is None and v != 'C':  # If no predecessor and not source
        return None
    path = []
    current = v
    while current is not None:
        path.append(current)
        current = pi[current]
    path.reverse()
    return path


def print_final_results(color, d, pi, nodes, source):
    """Print final results with shortest paths."""
    console.print()

    # Build path strings
    paths = {}
    for v in nodes:
        path = get_path(pi, v)
        if path:
            paths[v] = " -> ".join(path) if len(path) > 1 else "source"
        else:
            paths[v] = "unreachable"

    result_str = "[bold green]Algorithm Complete![/bold green]\n\n"
    result_str += f"[bold]Shortest paths from source s = {source}:[/bold]\n\n"

    # Reachable vertices
    result_str += "[bold cyan]Reachable vertices:[/bold cyan]\n"
    for v in nodes:
        if d[v] != float('inf'):
            pi_str = str(pi[v]) if pi[v] else "NIL"
            result_str += f"  {v}: d[{v}] = [bold]{d[v]}[/bold]  pi[{v}] = {pi_str}  path: {paths[v]}\n"

    # Unreachable vertices
    unreachable = [v for v in nodes if d[v] == float('inf')]
    if unreachable:
        result_str += f"\n[bold red]Unreachable vertices (separate component):[/bold red]\n"
        for v in unreachable:
            result_str += f"  {v}: d[{v}] = [bold]inf[/bold]  (not connected to source)\n"

    console.print(Panel.fit(result_str, title="Final Results", border_style="green"))


# =============================================================================
# MAIN VISUALIZER
# =============================================================================

def bfs_visualizer(step_delay=1.5, auto_mode=False):
    """
    Run BFS with visualization.

    Follows the class pseudocode exactly (CLRS p. 556):
    BFS(G, s)
    1   for each vertex u in G.V - {s}
    2       u.color = WHITE
    3       u.d = infinity
    4       u.pi = NIL
    5   s.color = GRAY
    6   s.d = 0
    7   s.pi = NIL
    8   Q = empty
    9   ENQUEUE(Q, s)
    10  while Q != empty
    11      u = DEQUEUE(Q)
    12      for each vertex v in G.Adj[u]
    13          if v.color == WHITE
    14              v.color = GRAY
    15              v.d = u.d + 1
    16              v.pi = u
    17              ENQUEUE(Q, v)
    18      u.color = BLACK
    """

    # Create graph
    G = create_graph()
    pos = get_positions()
    nodes = ['A', 'B', 'C', 'D', 'F', 'I', 'J', 'K', 'L']

    # Source vertex
    s = 'C'

    # ==========================================================================
    # Lines 1-9: Initialize
    # ==========================================================================
    color, d, pi, Q = initialize_bfs(G, s)

    # Setup matplotlib
    plt.ion()
    fig = plt.figure(figsize=(12, 8))
    fig.patch.set_facecolor('#1a1a2e')

    # Initial display
    console.clear()
    console.print(Panel.fit(
        "[bold cyan]BFS (Breadth-First Search) Visualizer[/bold cyan]\n\n"
        "[bold]BFS(G, s)[/bold]\n"
        "1   for each vertex u in G.V - {s}\n"
        "2       u.color = WHITE\n"
        "3       u.d = infinity\n"
        "4       u.pi = NIL\n"
        "5   s.color = GRAY\n"
        "6   s.d = 0\n"
        "7   s.pi = NIL\n"
        "8   Q = empty\n"
        "9   ENQUEUE(Q, s)\n"
        "10  [bold yellow]while Q != empty[/bold yellow]\n"
        "11      u = DEQUEUE(Q)\n"
        "12      for each vertex v in G.Adj[u]\n"
        "13          if v.color == WHITE\n"
        "14              v.color = GRAY\n"
        "15              v.d = u.d + 1\n"
        "16              v.pi = u\n"
        "17              ENQUEUE(Q, v)\n"
        "18      u.color = BLACK\n\n"
        f"Graph: |V| = 9, |E| = 8    Source: s = {s}\n\n"
        "[dim]Note: B and D form a separate component (unreachable from C)[/dim]\n\n"
        "[bold]Color meanings:[/bold]\n"
        "  [dim]WHITE[/dim] = undiscovered\n"
        "  [blue]GRAY[/blue] = discovered, in queue (frontier)\n"
        "  [green]BLACK[/green] = finished processing\n\n"
        "[dim]Press Enter to step through, or 'q' to quit[/dim]",
        title="Algorithm",
        border_style="cyan",
    ))

    console.print("\n[bold]After initialization (lines 1-9):[/bold]")
    print_state_table(color, d, pi, Q, nodes)

    draw_graph(G, pos, color, d, Q)
    plt.pause(0.1)

    if not auto_mode:
        input("\nPress Enter to start main loop (while Q != empty)...")
    else:
        time.sleep(step_delay)

    # ==========================================================================
    # Line 10: while Q != empty
    # ==========================================================================
    iteration = 0

    while Q:
        iteration += 1
        console.clear()
        console.print(f"\n[bold cyan]=== Iteration {iteration} ===[/bold cyan]\n")

        # =======================================================================
        # Line 11: u = DEQUEUE(Q)
        # =======================================================================
        u = Q.popleft()
        print_dequeue(u, d[u], Q)

        draw_graph(G, pos, color, d, Q, active_node=u)
        plt.pause(0.1)

        if not auto_mode:
            input("\nPress Enter to check neighbors...")
        else:
            time.sleep(step_delay)

        # =======================================================================
        # Lines 12-17: for each vertex v in G.Adj[u]
        # =======================================================================
        neighbors = adj_list[u]

        if not neighbors:
            console.print(f"\n  [dim]No neighbors for {u}[/dim]")
        else:
            console.print(f"\n  [bold]Checking neighbors of {u}:[/bold]")
            console.print(f"  Adj[{u}] = {neighbors}")

            for v in neighbors:
                # Lines 13-17: if v.color == WHITE
                if color[v] == WHITE:
                    # Line 14: v.color = GRAY
                    color[v] = GRAY
                    # Line 15: v.d = u.d + 1
                    d[v] = d[u] + 1
                    # Line 16: v.pi = u
                    pi[v] = u
                    # Line 17: ENQUEUE(Q, v)
                    Q.append(v)

                    print_neighbor_check(u, v, WHITE, True, d[v], u)

                    # Update visualization - show newly discovered
                    draw_graph(G, pos, color, d, Q, active_node=u,
                              active_edge=(u, v), newly_discovered=v)
                    plt.pause(0.1)

                    if not auto_mode:
                        input(f"\n  Press Enter to continue...")
                    else:
                        time.sleep(step_delay * 0.5)
                else:
                    print_neighbor_check(u, v, color[v], False)
                    draw_graph(G, pos, color, d, Q, active_node=u, active_edge=(u, v))
                    plt.pause(0.1)

                    if not auto_mode:
                        input(f"\n  Press Enter to continue...")
                    else:
                        time.sleep(step_delay * 0.3)

        # =======================================================================
        # Line 18: u.color = BLACK
        # =======================================================================
        color[u] = BLACK
        console.print(f"\n  [bold]{u}.color = BLACK[/bold] (finished processing)")

        # Show state after processing this vertex
        console.print()
        print_state_table(color, d, pi, Q, nodes)
        draw_graph(G, pos, color, d, Q)
        plt.pause(0.1)

        if Q:
            if not auto_mode:
                input("\nPress Enter for next iteration...")
            else:
                time.sleep(step_delay)

    # ==========================================================================
    # Final Results
    # ==========================================================================
    console.clear()
    console.print(f"\n[bold cyan]=== Iteration {iteration + 1} (Termination) ===[/bold cyan]\n")
    console.print("[bold yellow]Q = empty[/bold yellow]")
    console.print("Algorithm terminates.\n")

    print_final_results(color, d, pi, nodes, s)
    draw_graph(G, pos, color, d, Q)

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

    console.print("\n[bold]BFS (Breadth-First Search) Visualizer[/bold]")
    console.print("[dim]Interactive mode: Press Enter to advance each step[/dim]")
    console.print("[dim]Auto mode: Use --auto flag (e.g., python bfs.py --auto)[/dim]")
    console.print("[dim]Adjust speed: Use --delay=X flag (e.g., --delay=0.5)[/dim]\n")

    bfs_visualizer(step_delay=delay, auto_mode=auto_mode)
