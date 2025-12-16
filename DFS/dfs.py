#!/usr/bin/env python3
"""
DFS (Depth-First Search) Algorithm Visualizer
Step-by-step visualization with real-time graph updates and terminal output.

Implements the algorithm exactly as shown in CLRS:

DFS(G)
1   for each vertex u in G.V
2       u.color = WHITE
3       u.pi = NIL
4   time = 0
5   for each vertex u in G.V
6       if u.color == WHITE
7           DFS-VISIT(G, u)

DFS-VISIT(G, u)
1   time = time + 1              // white vertex u has just been discovered
2   u.d = time
3   u.color = GRAY
4   for each vertex v in G.Adj[u]  // explore each edge (u, v)
5       if v.color == WHITE
6           v.pi = u
7           DFS-VISIT(G, v)
8   time = time + 1
9   u.f = time
10  u.color = BLACK              // blacken u; it is finished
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
# GRAPH DEFINITIONS
# =============================================================================

# Graph 1: SCC problem graph with vertices q, r, s, t, u, v, w, x, y, z
GRAPH1_NODES = ['q', 'r', 's', 't', 'u', 'v', 'w', 'x', 'y', 'z']
GRAPH1_EDGES = [
    ('q', 's'),  # q -> s
    ('q', 't'),  # q -> t
    ('q', 'w'),  # q -> w
    ('s', 'v'),  # s -> v
    ('v', 'w'),  # v -> w
    ('w', 's'),  # w -> s (back edge, creates cycle)
    ('t', 'x'),  # t -> x
    ('t', 'y'),  # t -> y
    ('x', 'z'),  # x -> z
    ('z', 'x'),  # z -> x (back edge, creates cycle)
    ('y', 'q'),  # y -> q (back edge, creates cycle)
    ('r', 'u'),  # r -> u
    ('r', 'y'),  # r -> y (cross edge)
    ('u', 'y'),  # u -> y (cross edge)
]
GRAPH1_ADJ = {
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
GRAPH1_POS = {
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

# Graph 2: Problem set graph with vertices A, B, C, D, F, I, J
# Tie-breaking: alphabetical order
GRAPH2_NODES = ['A', 'B', 'C', 'D', 'F', 'I', 'J']
GRAPH2_EDGES = [
    ('A', 'B'),  # A -> B
    ('A', 'D'),  # A -> D
    ('B', 'C'),  # B -> C
    ('C', 'D'),  # C -> D
    ('C', 'I'),  # C -> I
    ('F', 'D'),  # F -> D
    ('J', 'F'),  # J -> F
]
GRAPH2_ADJ = {
    'A': ['B', 'D'],  # alphabetical order
    'B': ['C'],
    'C': ['D', 'I'],  # alphabetical order
    'D': [],
    'F': ['D'],
    'I': [],
    'J': ['F'],
}
GRAPH2_POS = {
    'A': (0, 2),
    'B': (0, 1),
    'C': (1.5, 1),
    'D': (1.5, 2),
    'F': (3, 2),
    'I': (3, 1),
    'J': (4.5, 2),
}


def create_graph(graph_num=1):
    """Create the specified graph."""
    G = nx.DiGraph()

    if graph_num == 1:
        G.add_nodes_from(GRAPH1_NODES)
        G.add_edges_from(GRAPH1_EDGES)
    else:
        G.add_nodes_from(GRAPH2_NODES)
        G.add_edges_from(GRAPH2_EDGES)

    return G


def get_graph_data(graph_num=1):
    """Get nodes, adjacency list, and positions for the specified graph."""
    if graph_num == 1:
        return GRAPH1_NODES, GRAPH1_ADJ, GRAPH1_POS
    else:
        return GRAPH2_NODES, GRAPH2_ADJ, GRAPH2_POS


# =============================================================================
# ALGORITHM IMPLEMENTATION (matching class pseudocode)
# =============================================================================

# Color constants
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

    def initialize(self, nodes):
        """Lines 1-4 of DFS(G): Initialize all vertices."""
        for u in nodes:
            self.color[u] = WHITE
            self.pi[u] = None
            self.d[u] = None
            self.f[u] = None
        self.time = 0


# =============================================================================
# VISUALIZATION
# =============================================================================

def draw_graph(G, pos, state, active_node=None, active_edge=None,
               newly_discovered=None, just_finished=None, call_stack=None):
    """Draw the graph with current state."""
    # Aggressively clear to prevent edge artifacts in interactive mode
    fig = plt.gcf()
    fig.clear()
    ax = fig.add_subplot(111)
    ax.set_facecolor('#1a1a2e')
    fig.patch.set_facecolor('#1a1a2e')

    # Node colors based on DFS color
    node_colors = []
    for node in G.nodes():
        if node == newly_discovered:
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

    # Edge colors and styles
    edge_colors = []
    edge_widths = []
    edge_styles = []

    for edge in G.edges():
        u, v = edge
        if active_edge and edge == active_edge:
            edge_colors.append('#ffc800')  # Active - yellow
            edge_widths.append(3.0)
            edge_styles.append('solid')
        else:
            edge_colors.append('#555555')
            edge_widths.append(1.5)
            edge_styles.append('solid')

    # Draw edges with arrows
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
        plt.text(x, y - 0.6, f'{col}',
                fontsize=8, ha='center', color=text_color)

    # Title showing call stack
    if call_stack:
        stack_str = ' -> '.join(call_stack)
        plt.title(f'Call Stack: {stack_str}',
                  fontsize=12, fontweight='bold', pad=20, color='white')
    else:
        plt.title(f'time = {state.time}',
                  fontsize=12, fontweight='bold', pad=20, color='white')

    plt.axis('off')
    plt.tight_layout()


def print_state_table(state, nodes):
    """Print current state as a table."""
    table = Table(title="Current State", box=box.ROUNDED, border_style="blue")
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


def print_dfs_visit_start(u, time_val, call_stack):
    """Print DFS-VISIT start."""
    indent = "  " * (len(call_stack) - 1)
    stack_str = ' -> '.join(call_stack)
    console.print(Panel(
        f"[bold cyan]DFS-VISIT({u})[/bold cyan]\n\n"
        f"[bold]Line 1-3:[/bold]\n"
        f"  time = time + 1 = [bold]{time_val}[/bold]\n"
        f"  {u}.d = {time_val}\n"
        f"  {u}.color = [blue]GRAY[/blue]\n\n"
        f"[dim]Call stack: {stack_str}[/dim]",
        title=f"Discovering vertex {u}",
        border_style="cyan",
    ))


def print_exploring_edge(u, v, v_color, will_visit, indent_level):
    """Print edge exploration details."""
    indent = "  " * indent_level

    if will_visit:
        console.print(f"\n{indent}[bold]Exploring edge ({u}, {v}):[/bold]")
        console.print(f"{indent}  v.color = [dim]WHITE[/dim] (unvisited)")
        console.print(f"{indent}  [bold green]Will visit {v}![/bold green]")
        console.print(f"{indent}  {v}.pi = {u}")
    else:
        console.print(f"\n{indent}[dim]Exploring edge ({u}, {v}):[/dim]")
        if v_color == GRAY:
            console.print(f"{indent}  [dim]v.color = GRAY (on stack) - back edge, skip[/dim]")
        else:
            console.print(f"{indent}  [dim]v.color = BLACK (finished) - forward/cross edge, skip[/dim]")


def print_dfs_visit_finish(u, time_val, call_stack):
    """Print DFS-VISIT finish."""
    stack_str = ' -> '.join(call_stack) if call_stack else "(empty)"
    console.print(Panel(
        f"[bold green]Finishing vertex {u}[/bold green]\n\n"
        f"[bold]Line 8-10:[/bold]\n"
        f"  time = time + 1 = [bold]{time_val}[/bold]\n"
        f"  {u}.f = {time_val}\n"
        f"  {u}.color = [green]BLACK[/green]\n\n"
        f"[dim]Returning from DFS-VISIT({u})[/dim]\n"
        f"[dim]Call stack: {stack_str}[/dim]",
        title=f"Vertex {u} finished (d={time_val - (time_val - 1)}, f={time_val})",
        border_style="green",
    ))


def print_main_loop_check(u, is_white):
    """Print main loop vertex check."""
    if is_white:
        console.print(f"\n[bold]Line 5-7: Checking vertex {u}[/bold]")
        console.print(f"  {u}.color = [dim]WHITE[/dim] (unvisited)")
        console.print(f"  [bold cyan]Starting new DFS tree from {u}[/bold cyan]")
    else:
        console.print(f"\n[dim]Line 5-7: Checking vertex {u} - already visited, skip[/dim]")


def print_final_results(state, nodes):
    """Print final results with discovery and finish times."""
    console.print()

    # Sort by discovery time for clarity
    sorted_nodes = sorted(nodes, key=lambda v: state.d[v])

    # Build results table
    table = Table(title="Discovery and Finish Times", box=box.ROUNDED, border_style="cyan")
    table.add_column("Vertex", justify="center", style="bold")
    table.add_column("d", justify="center", style="cyan")
    table.add_column("f", justify="center", style="green")
    table.add_column("pi", justify="center")

    for v in sorted_nodes:
        pi_str = str(state.pi[v]) if state.pi[v] else "NIL"
        table.add_row(v, str(state.d[v]), str(state.f[v]), pi_str)

    console.print("[bold green]DFS Complete![/bold green]\n")
    console.print(table)

    # Print DFS trees
    console.print("\n[bold yellow]DFS Trees:[/bold yellow]")
    roots = [v for v in nodes if state.pi[v] is None]
    for i, root in enumerate(roots, 1):
        descendants = [v for v in nodes if get_root(state, v) == root]
        descendants.sort(key=lambda v: state.d[v])
        desc_str = ', '.join(descendants)
        console.print(f"  Tree {i} (rooted at {root}): {desc_str}")


def get_root(state, v):
    """Get the root of the DFS tree containing v."""
    current = v
    while state.pi[current] is not None:
        current = state.pi[current]
    return current


# =============================================================================
# MAIN VISUALIZER
# =============================================================================

def dfs_visualizer(step_delay=1.5, auto_mode=False, graph_num=1):
    """
    Run DFS with visualization.

    Follows the class pseudocode exactly:

    DFS(G)
    1   for each vertex u in G.V
    2       u.color = WHITE
    3       u.pi = NIL
    4   time = 0
    5   for each vertex u in G.V
    6       if u.color == WHITE
    7           DFS-VISIT(G, u)

    DFS-VISIT(G, u)
    1   time = time + 1
    2   u.d = time
    3   u.color = GRAY
    4   for each vertex v in G.Adj[u]
    5       if v.color == WHITE
    6           v.pi = u
    7           DFS-VISIT(G, v)
    8   time = time + 1
    9   u.f = time
    10  u.color = BLACK

    Args:
        step_delay: Delay between steps in auto mode
        auto_mode: If True, run automatically without user input
        graph_num: Which graph to use (1 or 2)
    """

    # Create graph and get graph data
    G = create_graph(graph_num)
    nodes, adj_list, pos = get_graph_data(graph_num)

    # Initialize DFS state
    state = DFSState()
    state.initialize(nodes)

    # Call stack for visualization
    call_stack = []

    # Setup matplotlib
    plt.ion()
    fig = plt.figure(figsize=(14, 8))
    fig.patch.set_facecolor('#1a1a2e')

    # Initial display
    console.clear()
    console.print(Panel.fit(
        "[bold cyan]DFS (Depth-First Search) Visualizer[/bold cyan]\n\n"
        "[bold]DFS(G)[/bold]\n"
        "1   for each vertex u in G.V\n"
        "2       u.color = WHITE\n"
        "3       u.pi = NIL\n"
        "4   time = 0\n"
        "5   [bold yellow]for each vertex u in G.V[/bold yellow]\n"
        "6       if u.color == WHITE\n"
        "7           DFS-VISIT(G, u)\n\n"
        "[bold]DFS-VISIT(G, u)[/bold]\n"
        "1   time = time + 1           [dim]// discovered[/dim]\n"
        "2   u.d = time\n"
        "3   u.color = GRAY\n"
        "4   [bold yellow]for each vertex v in G.Adj[u][/bold yellow]\n"
        "5       if v.color == WHITE\n"
        "6           v.pi = u\n"
        "7           DFS-VISIT(G, v)\n"
        "8   time = time + 1           [dim]// finished[/dim]\n"
        "9   u.f = time\n"
        "10  u.color = BLACK\n\n"
        f"Graph {graph_num}: |V| = {len(nodes)}, |E| = {G.number_of_edges()}    Processing order: alphabetical\n\n"
        "[bold]Color meanings:[/bold]\n"
        "  [dim]WHITE[/dim] = undiscovered\n"
        "  [blue]GRAY[/blue] = discovered, in progress (on stack)\n"
        "  [green]BLACK[/green] = finished processing\n\n"
        "[dim]Press Enter to step through, or 'q' to quit[/dim]",
        title="Algorithm",
        border_style="cyan",
    ))

    console.print("\n[bold]After initialization (lines 1-4):[/bold]")
    console.print(f"time = {state.time}")
    print_state_table(state, nodes)

    draw_graph(G, pos, state)
    plt.pause(0.1)

    if not auto_mode:
        input("\nPress Enter to start main loop (for each vertex u in G.V)...")
    else:
        time_module.sleep(step_delay)

    # ==========================================================================
    # DFS-VISIT as a recursive function with visualization
    # ==========================================================================
    def dfs_visit(u):
        """DFS-VISIT(G, u) with visualization."""
        nonlocal state, call_stack

        # Add to call stack
        call_stack.append(u)

        # Line 1: time = time + 1
        state.time += 1

        # Line 2: u.d = time
        state.d[u] = state.time

        # Line 3: u.color = GRAY
        state.color[u] = GRAY

        console.clear()
        print_dfs_visit_start(u, state.time, call_stack)
        draw_graph(G, pos, state, active_node=u, newly_discovered=u, call_stack=call_stack)
        plt.pause(0.1)

        if not auto_mode:
            input("\nPress Enter to explore neighbors...")
        else:
            time_module.sleep(step_delay)

        # Line 4: for each vertex v in G.Adj[u]
        neighbors = adj_list[u]
        console.print(f"\n[bold]Line 4: Exploring Adj[{u}] = {neighbors}[/bold]")

        for v in neighbors:
            # Line 5: if v.color == WHITE
            if state.color[v] == WHITE:
                # Line 6: v.pi = u
                state.pi[v] = u

                print_exploring_edge(u, v, WHITE, True, len(call_stack))
                draw_graph(G, pos, state, active_node=u, active_edge=(u, v), call_stack=call_stack)
                plt.pause(0.1)

                if not auto_mode:
                    input(f"\nPress Enter to visit {v}...")
                else:
                    time_module.sleep(step_delay * 0.5)

                # Line 7: DFS-VISIT(G, v)
                dfs_visit(v)

                # After returning from recursive call
                console.clear()
                console.print(f"\n[bold]Returned to DFS-VISIT({u})[/bold]")
                console.print(f"[dim]Continuing to check remaining neighbors of {u}[/dim]")
                draw_graph(G, pos, state, active_node=u, call_stack=call_stack)
                plt.pause(0.1)

            else:
                print_exploring_edge(u, v, state.color[v], False, len(call_stack))
                draw_graph(G, pos, state, active_node=u, active_edge=(u, v), call_stack=call_stack)
                plt.pause(0.1)

                if not auto_mode:
                    input("\nPress Enter to continue...")
                else:
                    time_module.sleep(step_delay * 0.3)

        # Line 8: time = time + 1
        state.time += 1

        # Line 9: u.f = time
        state.f[u] = state.time

        # Line 10: u.color = BLACK
        state.color[u] = BLACK

        # Remove from call stack
        call_stack.pop()

        console.clear()
        print_dfs_visit_finish(u, state.time, call_stack)
        print_state_table(state, nodes)
        draw_graph(G, pos, state, just_finished=u, call_stack=call_stack)
        plt.pause(0.1)

        if not auto_mode:
            input("\nPress Enter to continue...")
        else:
            time_module.sleep(step_delay)

    # ==========================================================================
    # Line 5-7: Main loop - for each vertex u in G.V
    # ==========================================================================
    tree_count = 0

    for u in nodes:
        console.clear()

        # Line 6: if u.color == WHITE
        if state.color[u] == WHITE:
            tree_count += 1
            print_main_loop_check(u, True)
            console.print(f"\n[bold cyan]Starting DFS Tree #{tree_count}[/bold cyan]")
            draw_graph(G, pos, state, active_node=u)
            plt.pause(0.1)

            if not auto_mode:
                input(f"\nPress Enter to start DFS-VISIT({u})...")
            else:
                time_module.sleep(step_delay)

            # Line 7: DFS-VISIT(G, u)
            dfs_visit(u)
        else:
            # Already visited - skip silently (no Enter needed)
            pass

    # ==========================================================================
    # Final Results
    # ==========================================================================
    console.clear()
    console.print("\n[bold cyan]=== DFS Complete ===[/bold cyan]\n")
    console.print("[bold]All vertices have been processed.[/bold]\n")

    print_final_results(state, nodes)
    draw_graph(G, pos, state)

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

    # Get graph number from args if provided (default: 1)
    graph_num = 1
    for arg in sys.argv:
        if arg.startswith('--graph='):
            try:
                graph_num = int(arg.split('=')[1])
                if graph_num not in [1, 2]:
                    console.print("[red]Invalid graph number. Use --graph=1 or --graph=2[/red]")
                    sys.exit(1)
            except:
                console.print("[red]Invalid graph number. Use --graph=1 or --graph=2[/red]")
                sys.exit(1)

    console.print("\n[bold]DFS (Depth-First Search) Visualizer[/bold]")
    console.print("[dim]Interactive mode: Press Enter to advance each step[/dim]")
    console.print("[dim]Auto mode: Use --auto flag (e.g., python dfs.py --auto)[/dim]")
    console.print("[dim]Adjust speed: Use --delay=X flag (e.g., --delay=0.5)[/dim]")
    console.print("[dim]Select graph: Use --graph=N flag (e.g., --graph=2)[/dim]")
    console.print("[dim]  Graph 1: q,r,s,t,u,v,w,x,y,z (SCC problem)[/dim]")
    console.print("[dim]  Graph 2: A,B,C,D,F,I,J (alphabetical tie-breaking)[/dim]\n")

    dfs_visualizer(step_delay=delay, auto_mode=auto_mode, graph_num=graph_num)
