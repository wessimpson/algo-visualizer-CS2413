# Algorithm Visualizer

Interactive step-by-step visualizers for classic graph algorithms. Built with Python, NetworkX, and Rich for terminal-based visualization with real-time graph updates.

## Algorithms

| Algorithm | File | Description | Graph Source |
|-----------|------|-------------|--------------|
| **Dijkstra** | `dijkstra/dijkstra.py` | Single-source shortest path for non-negative edge weights | Problem set graph with 5 nodes (A-E), source A |
| **Bellman-Ford** | `bellman-ford/bellman_ford.py` | Single-source shortest path supporting negative edge weights | Problem set graph with negative weights (-8, -2) |
| **BFS** | `BFS/bfs.py` | Breadth-first search with level-order traversal | Problem set graph with 9 nodes, 2 connected components |
| **DFS** | `DFS/dfs.py` | Depth-first search with discovery/finish times | Two graphs: (1) 10 nodes q-z, (2) 7 nodes A-J |
| **SCC** | `SCC/scc.py` | Strongly Connected Components using Kosaraju's Algorithm | Same graph as DFS |
| **Topological Sort** | `topological-sort/` | Pseudocode reference images only | N/A |

## Usage

Each visualizer runs in interactive mode by default, stepping through the algorithm one operation at a time.

```bash
# Interactive mode (press Enter to advance each step)
python dijkstra/dijkstra.py

# Auto mode (runs automatically)
python dijkstra/dijkstra.py --auto

# Adjust animation speed (default: 1.5 seconds)
python dijkstra/dijkstra.py --auto --delay=0.5
```

### Available Flags

- `--auto` — Run automatically without requiring Enter key presses
- `--delay=X` — Set delay between steps in seconds (e.g., `--delay=0.5`)
- `--graph=N` — Select graph variant (DFS only: `--graph=1` or `--graph=2`)

## Dependencies

```bash
pip install -r requirements.txt
```

- **networkx** — Graph data structures and algorithms
- **matplotlib** — Graph visualization
- **rich** — Terminal formatting and tables

## Note on Graphs

The graphs used in each visualizer are currently hardcoded based on specific problem sets. Future versions may add support for custom graph input and multigraph configurations.

## Algorithm Details

### Dijkstra's Algorithm
Computes shortest paths from a source vertex to all other vertices in a graph with non-negative edge weights. Uses a priority queue with EXTRACT-MIN and DECREASE-KEY operations.

```bash
python dijkstra/dijkstra.py
python dijkstra/dijkstra.py --auto --delay=1.0
```

### Bellman-Ford Algorithm
Computes shortest paths from a source vertex, supporting negative edge weights. Runs |V|-1 iterations of edge relaxation and detects negative-weight cycles.

```bash
python bellman-ford/bellman_ford.py
python bellman-ford/bellman_ford.py --auto --delay=1.0
```

### Breadth-First Search (BFS)
Explores vertices level by level using a queue. Computes shortest paths (by edge count) in unweighted graphs. Tracks vertex colors (WHITE/GRAY/BLACK) and discovery distances.

```bash
python BFS/bfs.py
python BFS/bfs.py --auto --delay=1.0
```

### Depth-First Search (DFS)
Explores as deep as possible before backtracking. Records discovery and finish times for each vertex. Forms the basis for topological sort and SCC algorithms.

**Available Graphs:**
- Graph 1 (default): 10 nodes (q, r, s, t, u, v, w, x, y, z) — SCC problem graph
- Graph 2: 7 nodes (A, B, C, D, F, I, J) — alphabetical tie-breaking

```bash
python DFS/dfs.py
python DFS/dfs.py --auto --delay=1.0
python DFS/dfs.py --graph=2              # Use second graph
python DFS/dfs.py --graph=2 --auto       # Second graph in auto mode
```

### Strongly Connected Components (SCC)
Uses Kosaraju's Algorithm:
1. Run DFS on G to compute finish times
2. Create transpose graph G^T (reverse all edges)
3. Run DFS on G^T in decreasing finish time order
4. Each DFS tree is a strongly connected component

```bash
python SCC/scc.py
python SCC/scc.py --auto --delay=1.0
```

## Pseudocode References

Each algorithm directory contains pseudocode images from CLRS (Introduction to Algorithms) for reference:
- `*-pseudo.jpeg` — Algorithm pseudocode
- `*-algo.jpeg` — Algorithm description

