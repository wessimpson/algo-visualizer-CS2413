#!/usr/bin/env python3
"""
Dijkstra's Algorithm Visualizer
Step-by-step visualization with real-time graph updates and terminal output.

Implements the algorithm exactly as shown in class:

DIJKSTRA(G, w, s)
1  INITIALIZE-SINGLE-SOURCE(G, s)
2  S = ∅
3  Q = ∅
4  for each vertex u ∈ G.V
5      INSERT(Q, u)
6  while Q ≠ ∅
7      u = EXTRACT-MIN(Q)
8      S = S ∪ {u}
9      for each vertex v in G.Adj[u]
10         RELAX(u, v, w)
11         if the call of RELAX decreased v.d
12             DECREASE-KEY(Q, v, v.d)
"""

import networkx as nx
import matplotlib.pyplot as plt
import time
import heapq
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.text import Text
from rich import box

console = Console()


# =============================================================================
# GRAPH DEFINITION (from problem set - correct-graph-dijkstra.jpeg)
# =============================================================================
# Nodes: A, B, C, D, E
# Source: A
# Edges: A→B(6), A→C(10), B→C(1), B→D(12), C→B(8), C→E(15), D→E(4)

def create_graph():
    G = nx.DiGraph()

    # Add nodes (vertices)
    nodes = ['A', 'B', 'C', 'D', 'E']
    G.add_nodes_from(nodes)

    # Add edges with weights w(u,v)
    # Adjacency list representation:
    # A: [(B, 6), (C, 10)]
    # B: [(C, 1), (D, 12)]
    # C: [(B, 8), (E, 15)]
    # D: [(E, 4)]
    # E: []
    edges = [
        ('A', 'B', 6),   # A → B, weight = 6
        ('A', 'C', 10),  # A → C, weight = 10
        ('B', 'C', 1),   # B → C, weight = 1
        ('B', 'D', 12),  # B → D, weight = 12
        ('C', 'B', 8),   # C → B, weight = 8
        ('C', 'E', 15),  # C → E, weight = 15
        ('D', 'E', 4),   # D → E, weight = 4
    ]

    for u, v, w in edges:
        G.add_edge(u, v, weight=w)

    return G


# Adjacency list for easy lookup
adj_list = {
    'A': [('B', 6), ('C', 10)],
    'B': [('C', 1), ('D', 12)],
    'C': [('B', 8), ('E', 15)],
    'D': [('E', 4)],
    'E': [],
}

# Edge weights for quick lookup
edge_weights = {
    ('A', 'B'): 6,
    ('A', 'C'): 10,
    ('B', 'C'): 1,
    ('B', 'D'): 12,
    ('C', 'B'): 8,
    ('C', 'E'): 15,
    ('D', 'E'): 4,
}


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
    if d[v] > d[u] + w:
        d[v] = d[u] + w
        pi[v] = u
        return True
    return False


class PriorityQueue:
    """
    Min-heap priority queue with DECREASE-KEY support.
    Implements: INSERT, EXTRACT-MIN, DECREASE-KEY
    """
    def __init__(self):
        self.heap = []
        self.entry_finder = {}  # mapping of vertex to entry
        self.REMOVED = '<removed>'
        self.counter = 0

    def insert(self, vertex, priority):
        """INSERT(Q, u) - Add vertex with given priority (d value)."""
        entry = [priority, self.counter, vertex]
        self.counter += 1
        self.entry_finder[vertex] = entry
        heapq.heappush(self.heap, entry)

    def decrease_key(self, vertex, new_priority):
        """DECREASE-KEY(Q, v, v.d) - Update priority of vertex."""
        # Mark old entry as removed
        entry = self.entry_finder.pop(vertex)
        entry[-1] = self.REMOVED
        # Add new entry with updated priority
        new_entry = [new_priority, self.counter, vertex]
        self.counter += 1
        self.entry_finder[vertex] = new_entry
        heapq.heappush(self.heap, new_entry)

    def extract_min(self):
        """EXTRACT-MIN(Q) - Remove and return vertex with minimum d value."""
        while self.heap:
            priority, count, vertex = heapq.heappop(self.heap)
            if vertex != self.REMOVED:
                del self.entry_finder[vertex]
                return vertex, priority
        raise KeyError('Priority queue is empty')

    def is_empty(self):
        """Check if Q = ∅."""
        return len(self.entry_finder) == 0

    def contains(self, vertex):
        """Check if vertex is in Q."""
        return vertex in self.entry_finder

    def get_contents(self):
        """Get list of (vertex, priority) pairs in Q."""
        return [(v, e[0]) for v, e in self.entry_finder.items() if e[-1] != self.REMOVED]


# =============================================================================
# VISUALIZATION
# =============================================================================

def get_positions():
    """Fixed positions matching the problem set layout."""
    return {
        'A': (0, 1),
        'B': (1, 2),
        'C': (1, 0),
        'D': (2.5, 1.5),
        'E': (3.5, 1.5),
    }


def draw_graph(G, pos, d, S, Q, active_node=None, active_edge=None, updated_node=None):
    """Draw the graph with current state."""
    plt.clf()

    # Node colors
    node_colors = []
    for node in G.nodes():
        if node == active_node:
            node_colors.append('#ffc800')  # Currently processing - yellow
        elif node in S:
            node_colors.append('#00ff64')  # In S (finished) - green
        elif node == updated_node:
            node_colors.append('#ff69b4')  # Just updated - pink
        else:
            node_colors.append('#4a90d9')  # In Q - blue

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

    # Draw edges with curve for bidirectional
    for edge in G.edges():
        u, v = edge
        color = '#ffc800' if active_edge == edge else '#888888'
        width = 3.0 if active_edge == edge else 1.5

        # Check for reverse edge
        has_reverse = G.has_edge(v, u)
        rad = 0.2 if has_reverse else 0.0

        nx.draw_networkx_edges(
            G, pos,
            edgelist=[edge],
            edge_color=[color],
            width=width,
            arrows=True,
            arrowsize=20,
            arrowstyle='-|>',
            connectionstyle=f'arc3,rad={rad}',
            node_size=2000,
        )

    # Draw edge labels
    edge_labels = nx.get_edge_attributes(G, 'weight')
    for (u, v), weight in edge_labels.items():
        # Calculate label position with offset for curved edges
        has_reverse = G.has_edge(v, u)
        x = (pos[u][0] + pos[v][0]) / 2
        y = (pos[u][1] + pos[v][1]) / 2

        if has_reverse:
            # Offset perpendicular to edge to match the arc curve direction
            dx = pos[v][0] - pos[u][0]
            dy = pos[v][1] - pos[u][1]
            length = (dx**2 + dy**2)**0.5
            if length > 0:
                # Offset in perpendicular direction (right perpendicular to match arc3 with positive rad)
                offset = 0.25
                x += dy/length * offset
                y += -dx/length * offset

        color = '#ffc800' if active_edge == (u, v) else '#fff'
        plt.text(x, y, str(weight), fontsize=11, ha='center', va='center',
                fontweight='bold', color=color,
                bbox=dict(boxstyle='round,pad=0.2', facecolor='#1a1a2e', edgecolor='none'))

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
        dist = d[node]
        dist_str = '∞' if dist == float('inf') else str(dist)
        if node == updated_node:
            color = '#ff69b4'
        elif node in S:
            color = '#00ff64'
        elif node == active_node:
            color = '#ffc800'
        else:
            color = '#4a90d9'
        plt.text(x, y - 0.35, f'd={dist_str}',
                fontsize=11, ha='center', fontweight='bold', color=color)

    # Title showing S and Q
    q_contents = Q.get_contents() if hasattr(Q, 'get_contents') else []
    q_str = ', '.join(f"{v}({p if p != float('inf') else '∞'})" for v, p in sorted(q_contents, key=lambda x: (x[1], x[0])))
    s_str = ', '.join(sorted(S)) if S else '∅'

    plt.title(f'S = {{{s_str}}}    Q = {{{q_str}}}',
              fontsize=12, fontweight='bold', pad=20, color='white')

    plt.axis('off')
    plt.tight_layout()


def format_inf(val):
    """Format infinity for display."""
    return '∞' if val == float('inf') else str(val)


def print_state_table(d, pi, S, Q, nodes):
    """Print current state as a table."""
    table = Table(title="Current State", box=box.ROUNDED, border_style="blue")
    table.add_column("Vertex", justify="center", style="bold")
    table.add_column("d[v]", justify="center")
    table.add_column("π[v]", justify="center")
    table.add_column("Location", justify="center")

    for v in nodes:
        d_val = format_inf(d[v])
        pi_val = str(pi[v]) if pi[v] else "NIL"
        if v in S:
            loc = "[green]S (done)[/green]"
            style = "green"
        elif Q.contains(v):
            loc = "[blue]Q (queue)[/blue]"
            style = "blue"
        else:
            loc = "[dim]--[/dim]"
            style = "dim"

        table.add_row(v, d_val, pi_val, loc)

    console.print(table)


def print_extract_min(u, d_u, S, Q):
    """Print EXTRACT-MIN operation."""
    console.print(Panel(
        f"[bold yellow]u = EXTRACT-MIN(Q)[/bold yellow]\n\n"
        f"Extracted: [bold]{u}[/bold] with d[{u}] = [bold]{format_inf(d_u)}[/bold]\n"
        f"S = S ∪ {{{u}}}",
        title="Line 7-8: Extract Min & Add to S",
        border_style="yellow",
    ))


def print_relax_attempt(u, v, w, old_d_v, new_d_v, relaxed):
    """Print RELAX operation details."""
    console.print(f"\n  [bold]RELAX({u}, {v}, {w})[/bold]")
    console.print(f"    d[{u}] + w({u},{v}) = {format_inf(old_d_v - w if not relaxed else new_d_v - w)} + {w} = {format_inf(old_d_v - w + w if not relaxed else new_d_v)}")
    console.print(f"    Current d[{v}] = {format_inf(old_d_v)}")

    if relaxed:
        console.print(f"    [bold green]✓ UPDATE![/bold green] {format_inf(new_d_v)} < {format_inf(old_d_v)}")
        console.print(f"    d[{v}]: {format_inf(old_d_v)} → [bold green]{new_d_v}[/bold green]")
        console.print(f"    π[{v}] = {u}")
        console.print(f"    [dim]DECREASE-KEY(Q, {v}, {new_d_v})[/dim]")
    else:
        console.print(f"    [dim]✗ No update: {format_inf(old_d_v - w + w if old_d_v != float('inf') else old_d_v)} ≥ {format_inf(old_d_v)}[/dim]")


def get_path(pi, v):
    """Reconstruct path from source to v using predecessor pointers."""
    path = []
    current = v
    while current is not None:
        path.append(current)
        current = pi[current]
    path.reverse()
    return path


def print_final_results(d, pi, nodes):
    """Print final results with shortest paths."""
    console.print()

    # Build path strings
    paths = {}
    for v in nodes:
        path = get_path(pi, v)
        paths[v] = "→".join(path) if len(path) > 1 else "source"

    result_str = "[bold green]Algorithm Complete![/bold green]\n\n"
    result_str += "[bold]Shortest paths from source s = A:[/bold]\n\n"

    for v in nodes:
        pi_str = str(pi[v]) if pi[v] else "NIL"
        result_str += f"  {v}: d[{v}] = [bold]{format_inf(d[v])}[/bold]  π[{v}] = {pi_str}  path: {paths[v]}\n"

    console.print(Panel.fit(result_str, title="Final Results", border_style="green"))


# =============================================================================
# MAIN VISUALIZER
# =============================================================================

def dijkstra_visualizer(step_delay=1.5, auto_mode=False):
    """
    Run Dijkstra's algorithm with visualization.

    Follows the class pseudocode exactly:
    DIJKSTRA(G, w, s)
    1  INITIALIZE-SINGLE-SOURCE(G, s)
    2  S = ∅
    3  Q = ∅
    4  for each vertex u ∈ G.V
    5      INSERT(Q, u)
    6  while Q ≠ ∅
    7      u = EXTRACT-MIN(Q)
    8      S = S ∪ {u}
    9      for each vertex v in G.Adj[u]
    10         RELAX(u, v, w)
    11         if the call of RELAX decreased v.d
    12             DECREASE-KEY(Q, v, v.d)
    """

    # Create graph
    G = create_graph()
    pos = get_positions()
    nodes = ['A', 'B', 'C', 'D', 'E']

    # Source vertex
    s = 'A'

    # ==========================================================================
    # Line 1: INITIALIZE-SINGLE-SOURCE(G, s)
    # ==========================================================================
    d, pi = initialize_single_source(G, s)

    # ==========================================================================
    # Lines 2-5: Initialize S and Q
    # ==========================================================================
    S = set()  # Line 2: S = ∅
    Q = PriorityQueue()  # Line 3: Q = ∅

    # Lines 4-5: for each vertex u ∈ G.V: INSERT(Q, u)
    for u in G.nodes():
        Q.insert(u, d[u])

    # Setup matplotlib
    plt.ion()
    fig = plt.figure(figsize=(10, 7))
    fig.patch.set_facecolor('#1a1a2e')

    # Initial display
    console.clear()
    console.print(Panel.fit(
        "[bold cyan]Dijkstra's Algorithm Visualizer[/bold cyan]\n\n"
        "[bold]DIJKSTRA(G, w, s)[/bold]\n"
        "1  INITIALIZE-SINGLE-SOURCE(G, s)\n"
        "2  S = ∅\n"
        "3  Q = ∅\n"
        "4  for each vertex u ∈ G.V\n"
        "5      INSERT(Q, u)\n"
        "6  [bold yellow]while Q ≠ ∅[/bold yellow]\n"
        "7      u = EXTRACT-MIN(Q)\n"
        "8      S = S ∪ {u}\n"
        "9      for each vertex v in G.Adj[u]\n"
        "10         RELAX(u, v, w)\n"
        "11         if the call of RELAX decreased v.d\n"
        "12             DECREASE-KEY(Q, v, v.d)\n\n"
        f"Graph: |V| = 5, |E| = 7    Source: s = {s}\n\n"
        "[dim]Press Enter to step through, or 'q' to quit[/dim]",
        title="Algorithm",
        border_style="cyan",
    ))

    console.print("\n[bold]After INITIALIZE-SINGLE-SOURCE and INSERT all vertices:[/bold]")
    print_state_table(d, pi, S, Q, nodes)

    draw_graph(G, pos, d, S, Q)
    plt.pause(0.1)

    if not auto_mode:
        input("\nPress Enter to start main loop (while Q ≠ ∅)...")
    else:
        time.sleep(step_delay)

    # ==========================================================================
    # Line 6: while Q ≠ ∅
    # ==========================================================================
    iteration = 0

    while not Q.is_empty():
        iteration += 1
        console.clear()
        console.print(f"\n[bold cyan]━━━ While Loop Iteration {iteration} ━━━[/bold cyan]\n")

        # =======================================================================
        # Line 7: u = EXTRACT-MIN(Q)
        # Line 8: S = S ∪ {u}
        # =======================================================================
        u, d_u = Q.extract_min()
        S.add(u)

        print_extract_min(u, d_u, S, Q)
        draw_graph(G, pos, d, S, Q, active_node=u)
        plt.pause(0.1)

        if not auto_mode:
            input("\nPress Enter to relax edges from this vertex...")
        else:
            time.sleep(step_delay)

        # =======================================================================
        # Lines 9-12: for each vertex v in G.Adj[u]
        # =======================================================================
        neighbors = adj_list[u]

        if not neighbors:
            console.print(f"\n  [dim]No outgoing edges from {u}[/dim]")
        else:
            console.print(f"\n  [bold]Processing edges from {u}:[/bold]")
            console.print(f"  Adj[{u}] = {[(v, w) for v, w in neighbors]}")

            for v, w in neighbors:
                old_d_v = d[v]

                # Line 10: RELAX(u, v, w)
                relaxed = relax(u, v, w, d, pi)

                # Lines 11-12: if relaxed, DECREASE-KEY
                if relaxed and Q.contains(v):
                    Q.decrease_key(v, d[v])

                print_relax_attempt(u, v, w, old_d_v, d[v], relaxed)

                # Update visualization
                updated = v if relaxed else None
                draw_graph(G, pos, d, S, Q, active_node=u, active_edge=(u, v), updated_node=updated)
                plt.pause(0.1)

                if not auto_mode:
                    input("\n  Press Enter for next edge...")
                else:
                    time.sleep(step_delay * 0.5)

        # Show state after processing this vertex
        console.print()
        print_state_table(d, pi, S, Q, nodes)
        draw_graph(G, pos, d, S, Q)
        plt.pause(0.1)

        if not Q.is_empty():
            if not auto_mode:
                input("\nPress Enter for next iteration...")
            else:
                time.sleep(step_delay)

    # ==========================================================================
    # Final Results
    # ==========================================================================
    console.clear()
    print_final_results(d, pi, nodes)
    draw_graph(G, pos, d, S, Q)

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

    console.print("\n[bold]Dijkstra's Algorithm Visualizer[/bold]")
    console.print("[dim]Interactive mode: Press Enter to advance each step[/dim]")
    console.print("[dim]Auto mode: Use --auto flag (e.g., python dijkstra.py --auto)[/dim]")
    console.print("[dim]Adjust speed: Use --delay=X flag (e.g., --delay=0.5)[/dim]\n")

    dijkstra_visualizer(step_delay=delay, auto_mode=auto_mode)
