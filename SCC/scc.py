#!/usr/bin/env python3
"""
Strongly Connected Components (SCC) Algorithm Visualizer
Step-by-step visualization using Kosaraju's Algorithm.

Implements the algorithm exactly as shown in CLRS:

STRONGLY-CONNECTED-COMPONENTS(G)
1   call DFS(G) to compute finish times u.f for each vertex u
2   create G^T (transpose of G)
3   call DFS(G^T), but in the main loop of DFS, consider the vertices
    in order of decreasing u.f (as computed in line 1)
4   output the vertices of each tree in the depth-first forest formed in
    line 3 as a separate strongly connected component

Transpose of a graph:
- Given G = (V, E), define G^T = (V, E^T) where E^T = {(u,v) | (v,u) in E}
- The graph obtained by reversing the direction of all edges

Strongly Connected Components:
- u ~ v if there is a (directed) path from u to v AND from v to u
- Vertices in the same SCC can all reach each other
"""

import networkx as nx
import matplotlib.pyplot as plt
import time as time_module
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.text import Text
from rich import box

console = Console()


# =============================================================================
# GRAPH DEFINITION (same graph as DFS)
# =============================================================================
# Graph with vertices: q, r, s, t, u, v, w, x, y, z

def create_graph():
    """Create the original directed graph G."""
    G = nx.DiGraph()

    nodes = ['q', 'r', 's', 't', 'u', 'v', 'w', 'x', 'y', 'z']
    G.add_nodes_from(nodes)

    edges = [
        ('q', 's'),  # q -> s
        ('q', 't'),  # q -> t
        ('q', 'w'),  # q -> w
        ('s', 'v'),  # s -> v
        ('v', 'w'),  # v -> w
        ('w', 's'),  # w -> s (cycle: s-v-w-s)
        ('t', 'x'),  # t -> x
        ('t', 'y'),  # t -> y
        ('x', 'z'),  # x -> z
        ('z', 'x'),  # z -> x (cycle: x-z-x)
        ('y', 'q'),  # y -> q (cycle: q-t-y-q)
        ('r', 'u'),  # r -> u
        ('r', 'y'),  # r -> y
        ('u', 'y'),  # u -> y
    ]

    G.add_edges_from(edges)
    return G


def create_transpose_graph(G):
    """Create the transpose graph G^T by reversing all edges."""
    G_T = nx.DiGraph()
    G_T.add_nodes_from(G.nodes())

    # Reverse each edge
    for u, v in G.edges():
        G_T.add_edge(v, u)

    return G_T


# Adjacency lists
adj_list = {
    'q': ['s', 't', 'w'],
    'r': ['u', 'y'],
    's': ['v'],
    't': ['x', 'y'],
    'u': ['y'],
    'v': ['w'],
    'w': ['s'],
    'x': ['z'],
    'y': ['q'],
    'z': ['x'],
}

# Transpose adjacency list (reversed edges)
adj_list_transpose = {
    'q': ['y'],        # edges into q in original: y -> q
    'r': [],           # no edges into r
    's': ['q', 'w'],   # edges into s: q -> s, w -> s
    't': ['q'],        # edges into t: q -> t
    'u': ['r'],        # edges into u: r -> u
    'v': ['s'],        # edges into v: s -> v
    'w': ['q', 'v'],   # edges into w: q -> w, v -> w
    'x': ['t', 'z'],   # edges into x: t -> x, z -> x
    'y': ['t', 'r', 'u'],  # edges into y: t -> y, r -> y, u -> y
    'z': ['x'],        # edges into z: x -> z
}


# =============================================================================
# ALGORITHM IMPLEMENTATION
# =============================================================================

WHITE = 'WHITE'
GRAY = 'GRAY'
BLACK = 'BLACK'


class DFSState:
    """Global state for DFS algorithm."""
    def __init__(self):
        self.time = 0
        self.color = {}
        self.d = {}  # discovery time
        self.f = {}  # finish time
        self.pi = {}  # predecessor
        self.finish_order = []  # vertices in order of finishing (for SCC)

    def initialize(self, nodes):
        """Initialize all vertices."""
        for u in nodes:
            self.color[u] = WHITE
            self.pi[u] = None
            self.d[u] = None
            self.f[u] = None
        self.time = 0
        self.finish_order = []


# =============================================================================
# VISUALIZATION
# =============================================================================

def get_positions():
    """Fixed positions matching the problem set layout."""
    return {
        'q': (2, 3),
        's': (0.5, 2),
        'v': (0, 1),
        'w': (1.5, 1),
        't': (3, 2),
        'x': (3, 1),
        'z': (3, 0),
        'y': (4.5, 1),
        'r': (5.5, 3),
        'u': (6, 2),
    }


def draw_graph(G, pos, state, active_node=None, active_edge=None,
               newly_discovered=None, just_finished=None, call_stack=None,
               title_prefix="", scc_colors=None, current_scc=None,
               show_times=True, phase=""):
    """Draw the graph with current state."""
    # Aggressively clear to prevent edge artifacts in interactive mode
    fig = plt.gcf()
    fig.clear()
    ax = fig.add_subplot(111)
    ax.set_facecolor('#1a1a2e')
    fig.patch.set_facecolor('#1a1a2e')

    # Node colors based on DFS color or SCC membership
    node_colors = []
    for node in G.nodes():
        if scc_colors and node in scc_colors:
            node_colors.append(scc_colors[node])
        elif current_scc and node in current_scc:
            node_colors.append('#ff6b6b')  # Current SCC being discovered
        elif node == newly_discovered:
            node_colors.append('#ff69b4')  # Newly discovered - pink
        elif node == just_finished:
            node_colors.append('#00ff64')  # Just finished - bright green
        elif node == active_node:
            node_colors.append('#ffc800')  # Currently processing - yellow
        elif state.color[node] == BLACK:
            node_colors.append('#00aa44')  # Finished (BLACK) - green
        elif state.color[node] == GRAY:
            node_colors.append('#4a90d9')  # In progress (GRAY) - blue
        else:  # WHITE
            node_colors.append('#888888')  # Undiscovered - gray

    # Edge colors
    edge_colors = []
    edge_widths = []

    for edge in G.edges():
        if active_edge and edge == active_edge:
            edge_colors.append('#ffc800')
            edge_widths.append(3.0)
        else:
            edge_colors.append('#555555')
            edge_widths.append(1.5)

    # Draw edges
    nx.draw_networkx_edges(
        G, pos,
        edge_color=edge_colors,
        width=edge_widths,
        arrows=True,
        arrowsize=20,
        arrowstyle='-|>',
        node_size=2000,
        connectionstyle='arc3,rad=0.1',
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
        font_size=14,
        font_weight='bold',
        font_color='white',
    )

    # Draw discovery/finish times below nodes
    if show_times:
        for node, (x, y) in pos.items():
            d_val = state.d[node]
            f_val = state.f[node]
            col = state.color[node]

            d_str = str(d_val) if d_val is not None else '-'
            f_str = str(f_val) if f_val is not None else '-'

            if node == newly_discovered:
                text_color = '#ff69b4'
            elif node == just_finished:
                text_color = '#00ff64'
            elif node == active_node:
                text_color = '#ffc800'
            elif col == BLACK:
                text_color = '#00aa44'
            elif col == GRAY:
                text_color = '#4a90d9'
            else:
                text_color = '#888888'

            plt.text(x, y - 0.4, f'd={d_str}, f={f_str}',
                    fontsize=9, ha='center', fontweight='bold', color=text_color)

    # Title
    title_parts = []
    if title_prefix:
        title_parts.append(title_prefix)
    if phase:
        title_parts.append(f"[{phase}]")
    if call_stack:
        stack_str = ' -> '.join(call_stack)
        title_parts.append(f"Stack: {stack_str}")
    else:
        title_parts.append(f"time = {state.time}")

    plt.title(' | '.join(title_parts),
              fontsize=12, fontweight='bold', pad=20, color='white')

    plt.axis('off')
    plt.tight_layout()


def print_state_table(state, nodes, title="Current State"):
    """Print current state as a table."""
    table = Table(title=title, box=box.ROUNDED, border_style="blue")
    table.add_column("Vertex", justify="center", style="bold")
    table.add_column("color", justify="center")
    table.add_column("d[v]", justify="center")
    table.add_column("f[v]", justify="center")
    table.add_column("pi[v]", justify="center")

    for v in nodes:
        d_val = str(state.d[v]) if state.d[v] is not None else "-"
        f_val = str(state.f[v]) if state.f[v] is not None else "-"
        pi_val = str(state.pi[v]) if state.pi[v] else "NIL"

        if state.color[v] == BLACK:
            style = "[green]BLACK[/green]"
        elif state.color[v] == GRAY:
            style = "[blue]GRAY[/blue]"
        else:
            style = "[dim]WHITE[/dim]"

        table.add_row(v, style, d_val, f_val, pi_val)

    console.print(table)


def print_scc_results(sccs):
    """Print the final SCCs."""
    console.print("\n[bold green]Strongly Connected Components Found:[/bold green]\n")

    table = Table(title="SCCs (in discovery order)", box=box.ROUNDED, border_style="cyan")
    table.add_column("SCC #", justify="center", style="bold")
    table.add_column("Vertices", justify="center")
    table.add_column("Size", justify="center")

    scc_colors = ['#ff6b6b', '#4ecdc4', '#45b7d1', '#96ceb4', '#ffeaa7']

    for i, scc in enumerate(sccs, 1):
        vertices = ', '.join(sorted(scc))
        color_style = f"[bold]{vertices}[/bold]"
        table.add_row(str(i), color_style, str(len(scc)))

    console.print(table)


# =============================================================================
# MAIN VISUALIZER
# =============================================================================

def scc_visualizer(step_delay=1.5, auto_mode=False):
    """
    Run SCC algorithm with visualization using Kosaraju's Algorithm.

    STRONGLY-CONNECTED-COMPONENTS(G)
    1   call DFS(G) to compute finish times u.f for each vertex u
    2   create G^T (transpose of G)
    3   call DFS(G^T), considering vertices in order of decreasing u.f
    4   output vertices of each tree as a separate SCC
    """

    # Create graph
    G = create_graph()
    pos = get_positions()
    nodes = ['q', 'r', 's', 't', 'u', 'v', 'w', 'x', 'y', 'z']

    # Setup matplotlib
    plt.ion()
    fig = plt.figure(figsize=(14, 8))
    fig.patch.set_facecolor('#1a1a2e')

    # ==========================================================================
    # INTRODUCTION
    # ==========================================================================
    console.clear()
    console.print(Panel.fit(
        "[bold cyan]Strongly Connected Components (SCC) Visualizer[/bold cyan]\n"
        "[bold]Using Kosaraju's Algorithm[/bold]\n\n"
        "[bold yellow]STRONGLY-CONNECTED-COMPONENTS(G)[/bold yellow]\n"
        "1   call DFS(G) to compute finish times u.f for each vertex u\n"
        "2   create G^T (transpose of G)\n"
        "3   call DFS(G^T), considering vertices in decreasing order of u.f\n"
        "4   output vertices of each DFS tree as a separate SCC\n\n"
        "[bold]What is a Strongly Connected Component?[/bold]\n"
        "  Vertices u and v are in the same SCC if and only if:\n"
        "  - There is a path from u to v, AND\n"
        "  - There is a path from v to u\n\n"
        "[bold]Graph Transpose G^T:[/bold]\n"
        "  Same vertices, but all edges reversed\n"
        "  E^T = {(u,v) | (v,u) in E}\n\n"
        f"Graph: |V| = {len(nodes)}, |E| = {len(G.edges())}\n\n"
        "[dim]Press Enter to step through, or 'q' to quit[/dim]",
        title="Algorithm Overview",
        border_style="cyan",
    ))

    state = DFSState()
    state.initialize(nodes)
    draw_graph(G, pos, state, title_prefix="Original Graph G", phase="Initialize")
    plt.pause(0.1)

    if not auto_mode:
        input("\nPress Enter to start Phase 1: DFS on original graph G...")
    else:
        time_module.sleep(step_delay)

    # ==========================================================================
    # PHASE 1: DFS on G to compute finish times
    # ==========================================================================
    console.clear()
    console.print(Panel(
        "[bold cyan]PHASE 1: DFS(G)[/bold cyan]\n\n"
        "Running DFS on original graph G to compute finish times.\n"
        "These finish times will determine the order for Phase 3.\n\n"
        "[dim]Higher finish time = processed later in DFS = should be processed first in Phase 3[/dim]",
        title="Phase 1",
        border_style="cyan",
    ))

    call_stack = []

    def dfs_visit_phase1(u, adj):
        """DFS-VISIT for Phase 1."""
        nonlocal state, call_stack

        call_stack.append(u)
        state.time += 1
        state.d[u] = state.time
        state.color[u] = GRAY

        console.print(f"\n[cyan]DFS-VISIT({u}):[/cyan] d={state.time}, color=GRAY")
        draw_graph(G, pos, state, active_node=u, newly_discovered=u,
                   call_stack=call_stack, title_prefix="G", phase="Phase 1: DFS(G)")
        plt.pause(0.1)

        if not auto_mode:
            input("  Press Enter...")
        else:
            time_module.sleep(step_delay * 0.5)

        for v in adj[u]:
            if state.color[v] == WHITE:
                state.pi[v] = u
                console.print(f"  [dim]Edge ({u},{v}): v is WHITE, visiting...[/dim]")
                dfs_visit_phase1(v, adj)
            else:
                console.print(f"  [dim]Edge ({u},{v}): v is {state.color[v]}, skip[/dim]")

        state.time += 1
        state.f[u] = state.time
        state.color[u] = BLACK
        state.finish_order.append(u)
        call_stack.pop()

        console.print(f"[green]Finished {u}:[/green] f={state.time}")
        draw_graph(G, pos, state, just_finished=u, call_stack=call_stack,
                   title_prefix="G", phase="Phase 1: DFS(G)")
        plt.pause(0.1)

        if not auto_mode:
            input("  Press Enter...")
        else:
            time_module.sleep(step_delay * 0.3)

    # Run DFS on G
    for u in nodes:
        if state.color[u] == WHITE:
            console.print(f"\n[bold]Starting new DFS tree from {u}[/bold]")
            dfs_visit_phase1(u, adj_list)

    # Show Phase 1 results
    console.clear()
    console.print(Panel(
        "[bold green]PHASE 1 COMPLETE[/bold green]\n\n"
        f"Finish order: {state.finish_order}\n"
        f"Decreasing finish time order: {list(reversed(state.finish_order))}\n\n"
        "This order will be used in Phase 3 to process vertices.",
        title="Phase 1 Results",
        border_style="green",
    ))
    print_state_table(state, nodes, "Phase 1: Finish Times")
    draw_graph(G, pos, state, title_prefix="G", phase="Phase 1 Complete")
    plt.pause(0.1)

    # Store finish times for phase 3
    finish_times = dict(state.f)
    decreasing_finish_order = list(reversed(state.finish_order))

    if not auto_mode:
        input("\nPress Enter to start Phase 2: Create transpose graph G^T...")
    else:
        time_module.sleep(step_delay)

    # ==========================================================================
    # PHASE 2: Create transpose graph G^T
    # ==========================================================================
    console.clear()
    console.print(Panel(
        "[bold cyan]PHASE 2: Create G^T (Transpose)[/bold cyan]\n\n"
        "The transpose graph G^T has the same vertices as G,\n"
        "but all edges are reversed.\n\n"
        "[bold]E^T = {(u,v) | (v,u) in E}[/bold]\n\n"
        "Example: If G has edge (q -> s), then G^T has edge (s -> q)",
        title="Phase 2",
        border_style="cyan",
    ))

    G_T = create_transpose_graph(G)

    # Show original edges vs transpose edges
    console.print("\n[bold]Edge comparison:[/bold]")
    original_edges = list(G.edges())
    transpose_edges = list(G_T.edges())

    table = Table(title="Edges", box=box.SIMPLE)
    table.add_column("Original G", style="cyan")
    table.add_column("Transpose G^T", style="magenta")

    for i in range(max(len(original_edges), len(transpose_edges))):
        orig = f"{original_edges[i][0]} -> {original_edges[i][1]}" if i < len(original_edges) else ""
        trans = f"{transpose_edges[i][0]} -> {transpose_edges[i][1]}" if i < len(transpose_edges) else ""
        table.add_row(orig, trans)

    console.print(table)

    # Reset state for Phase 3
    state2 = DFSState()
    state2.initialize(nodes)

    draw_graph(G_T, pos, state2, title_prefix="G^T (Transpose)", phase="Phase 2: Transpose")
    plt.pause(0.1)

    if not auto_mode:
        input("\nPress Enter to start Phase 3: DFS on G^T in decreasing finish time order...")
    else:
        time_module.sleep(step_delay)

    # ==========================================================================
    # PHASE 3: DFS on G^T in decreasing order of finish times
    # ==========================================================================
    console.clear()
    console.print(Panel(
        "[bold cyan]PHASE 3: DFS(G^T) in decreasing finish order[/bold cyan]\n\n"
        f"Processing order: {decreasing_finish_order}\n\n"
        "Each new DFS tree discovered is a Strongly Connected Component!\n\n"
        "[bold]Why this works:[/bold]\n"
        "Vertices in the same SCC can reach each other in G.\n"
        "In G^T, edges are reversed, but SCC structure is preserved.\n"
        "Processing by decreasing finish time ensures we don't 'escape'\n"
        "to other SCCs during DFS.",
        title="Phase 3",
        border_style="cyan",
    ))

    sccs = []
    current_scc = []
    scc_colors = {}
    color_palette = ['#ff6b6b', '#4ecdc4', '#45b7d1', '#96ceb4', '#ffeaa7']
    call_stack = []

    def dfs_visit_phase3(u, adj):
        """DFS-VISIT for Phase 3 - each tree is an SCC."""
        nonlocal state2, call_stack, current_scc

        call_stack.append(u)
        current_scc.append(u)
        state2.time += 1
        state2.d[u] = state2.time
        state2.color[u] = GRAY

        scc_num = len(sccs) + 1
        console.print(f"\n[cyan]DFS-VISIT({u}):[/cyan] Added to SCC #{scc_num}")
        console.print(f"  Current SCC: {{{', '.join(current_scc)}}}")

        draw_graph(G_T, pos, state2, active_node=u, newly_discovered=u,
                   call_stack=call_stack, title_prefix="G^T",
                   phase=f"Phase 3: Finding SCC #{scc_num}",
                   current_scc=set(current_scc))
        plt.pause(0.1)

        if not auto_mode:
            input("  Press Enter...")
        else:
            time_module.sleep(step_delay * 0.5)

        for v in adj[u]:
            if state2.color[v] == WHITE:
                state2.pi[v] = u
                console.print(f"  [dim]Edge ({u},{v}): v is WHITE, visiting...[/dim]")
                dfs_visit_phase3(v, adj)
            else:
                console.print(f"  [dim]Edge ({u},{v}): v is {state2.color[v]}, skip[/dim]")

        state2.time += 1
        state2.f[u] = state2.time
        state2.color[u] = BLACK
        call_stack.pop()

        console.print(f"[green]Finished {u}[/green]")
        draw_graph(G_T, pos, state2, just_finished=u, call_stack=call_stack,
                   title_prefix="G^T", phase=f"Phase 3: Finding SCC #{scc_num}",
                   current_scc=set(current_scc))
        plt.pause(0.1)

        if not auto_mode:
            input("  Press Enter...")
        else:
            time_module.sleep(step_delay * 0.3)

    # Run DFS on G^T in decreasing finish time order
    for u in decreasing_finish_order:
        if state2.color[u] == WHITE:
            current_scc = []
            scc_num = len(sccs) + 1
            console.print(f"\n[bold yellow]{'='*50}[/bold yellow]")
            console.print(f"[bold yellow]Starting SCC #{scc_num} from vertex {u}[/bold yellow]")
            console.print(f"[dim](finish time from Phase 1: {finish_times[u]})[/dim]")

            dfs_visit_phase3(u, adj_list_transpose)

            # This tree is complete - it's an SCC
            sccs.append(set(current_scc))
            scc_color = color_palette[(scc_num - 1) % len(color_palette)]
            for v in current_scc:
                scc_colors[v] = scc_color

            console.print(f"\n[bold green]SCC #{scc_num} complete: {{{', '.join(sorted(current_scc))}}}[/bold green]")

            draw_graph(G_T, pos, state2, title_prefix="G^T",
                       phase=f"SCC #{scc_num} Found: {{{', '.join(sorted(current_scc))}}}",
                       scc_colors=scc_colors)
            plt.pause(0.1)

            if not auto_mode:
                input("\nPress Enter to continue...")
            else:
                time_module.sleep(step_delay)

    # ==========================================================================
    # FINAL RESULTS
    # ==========================================================================
    console.clear()
    console.print(Panel(
        "[bold green]STRONGLY CONNECTED COMPONENTS COMPLETE![/bold green]\n\n"
        f"Found {len(sccs)} SCCs using Kosaraju's Algorithm.\n\n"
        "[bold]Algorithm Summary:[/bold]\n"
        "1. DFS(G) computed finish times for all vertices\n"
        "2. Created transpose graph G^T (reversed all edges)\n"
        "3. DFS(G^T) in decreasing finish time order\n"
        "4. Each DFS tree = one strongly connected component",
        title="Algorithm Complete",
        border_style="green",
    ))

    print_scc_results(sccs)

    # Show component graph concept
    console.print("\n[bold yellow]Component Graph G^SCC:[/bold yellow]")
    console.print("Each SCC contracts to a single vertex.")
    console.print("The resulting graph is always a DAG (no cycles).\n")

    # Draw final result on original graph with SCC coloring
    draw_graph(G, pos, state, title_prefix="Original G with SCCs",
               phase="Final Result", scc_colors=scc_colors, show_times=False)
    plt.pause(0.1)

    # Print verification
    console.print("\n[bold cyan]Verification:[/bold cyan]")
    for i, scc in enumerate(sccs, 1):
        vertices = sorted(scc)
        console.print(f"  SCC #{i}: {{{', '.join(vertices)}}}")
        if len(scc) > 1:
            console.print(f"    [dim]Cycle exists between these vertices[/dim]")
        else:
            v = list(scc)[0]
            console.print(f"    [dim]Single vertex (no self-loop or not part of larger cycle)[/dim]")

    plt.ioff()
    console.print("\n[dim]Close the graph window to exit.[/dim]")
    plt.show()

    return sccs


if __name__ == "__main__":
    import sys

    auto_mode = '--auto' in sys.argv

    delay = 1.5
    for arg in sys.argv:
        if arg.startswith('--delay='):
            try:
                delay = float(arg.split('=')[1])
            except:
                pass

    console.print("\n[bold]Strongly Connected Components (SCC) Visualizer[/bold]")
    console.print("[dim]Using Kosaraju's Algorithm[/dim]")
    console.print("[dim]Interactive mode: Press Enter to advance each step[/dim]")
    console.print("[dim]Auto mode: Use --auto flag (e.g., python scc.py --auto)[/dim]")
    console.print("[dim]Adjust speed: Use --delay=X flag (e.g., --delay=0.5)[/dim]\n")

    scc_visualizer(step_delay=delay, auto_mode=auto_mode)
