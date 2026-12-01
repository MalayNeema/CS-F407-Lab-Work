# Artificial Intelligence — Laboratory Exercise: Search and A* (Completed Report & Code)

**Scenario:** Warehouse Robot Navigation ($9 \times 17$ ASCII Grid)  
**Companion Lab Handout:** [`search_and_a_star_lab_exercise.pdf`](search_and_a_star_lab_exercise.pdf)

---

## Task 0: Understand the Search Problem

### Search Problem Formulation $\mathcal{P} = (S, A, T, s_0, G, c)$

| Component | Specification |
| :--- | :--- |
| **State $S$** | The set of all valid, obstacle-free grid coordinates $(r, c)$ such that $0 \le r < 9$, $0 \le c < 17$, and $\text{grid}[r][c] \neq \text{'\#'}$ (64 reachable cells from $s_0$ in the given map). |
| **Actions $A$** | The four cardinal movement actions: $\{\text{Up } (-1, 0),\ \text{Down } (+1, 0),\ \text{Left } (0, -1),\ \text{Right } (0, +1)\}$. |
| **Transition $T$** | Deterministic transition function $T((r, c), a) = (r + \Delta r, c + \Delta c)$ defined when the target cell $(r + \Delta r, c + \Delta c)$ is within grid bounds and is not an obstacle `'#'`. |
| **Initial state $s_0$** | $(1, 1)$, the coordinate of symbol `S` (0-indexed row 1, column 1). |
| **Goal $G$** | $\{(7, 15)\}$, the singleton set containing the coordinate of symbol `G` (0-indexed row 7, column 15). |
| **Cost $c$** | Uniform step cost $c(s, a, s') = 1$ for every valid single-cell move. |

### Task 0 Questions

- **(a) What information is necessary to specify a state?**  
  Only the robot's current discrete grid position $(r, c)$ (row and column indices) is needed. Because the map is static and every step has unit cost independent of history, past positions do not affect future legal transitions or remaining costs (the Markov property holds).

- **(b) What makes an action invalid?**  
  An action is invalid if the resulting cell $(r + \Delta r, c + \Delta c)$ either falls outside the grid boundaries ($r' < 0$, $r' \ge \text{rows}$, $c' < 0$, or $c' \ge \text{cols}$) or contains an obstacle `'#'` (a warehouse shelf or outer wall).

- **(c) Is this a deterministic search problem?**  
  Yes. Applying any valid action $a$ in state $s$ always produces one unique, predictable successor state $s' = T(s, a)$ with probability $1$.

- **(d) What would constitute a solution?**  
  A finite, ordered sequence of valid states $(s_0, s_1, \dots, s_k)$ (and corresponding actions $a_1, \dots, a_k$) such that $s_0 = (1, 1)$, $s_k = (7, 15) \in G$, and $s_i = T(s_{i-1}, a_i)$ for all $1 \le i \le k$. An **optimal** solution minimizes total path cost $\sum_{i=1}^k c(s_{i-1}, a_i, s_i) = k$.

> **Think About It (Task 0):**  
> Formulating $\mathcal{P} = (S, A, T, s_0, G, c)$ before coding establishes exact invariants—what constitutes a valid state, which transitions are legal, when the search terminates, and what optimality means. Without an explicit problem specification, generated code can accidentally allow diagonal moves, omit boundary checks, or treat goal reachability ambiguously.

---

## Task 1: Plan the Agent

### Agent Design Specification

1. **State representation in Python:**  
   Each state is represented as an immutable 2-tuple of integers `(row, col)` (e.g., `(1, 1)`), allowing states to be hashed directly as keys in `dict` and `set` structures.
2. **Warehouse representation:**  
   The ASCII map is stored as a `List[str]` inside a `WarehouseEnvironment` class, which precomputes `rows`, `cols`, `start`, and `goal` by scanning for `'S'` and `'G'`.
3. **Determining valid actions:**  
   For a state `(r, c)`, iterate over the four cardinal offsets `[(-1, 0), (1, 0), (0, -1), (0, 1)]` and filter via `is_valid(nr, nc)`, checking `0 <= nr < rows`, `0 <= nc < cols`, and `grid[nr][nc] != '#'`.
4. **Goal recognition:**  
   Upon popping a state `curr` from the frontier, evaluate `curr == goal`. Checking the goal test when popping (rather than when generating) guarantees optimality in A\* with an admissible heuristic.
5. **Information stored in the frontier:**  
   A min-heap priority queue storing tuples `(f_score, counter, state)` where `f_score = g(n) + h(n)` determines expansion priority and `counter` is a monotonic tie-breaker preventing tuple comparison collisions on equal `f_score` values. Separate dictionaries `g_score[state]` and `came_from[state]` store the best path cost found so far and the parent pointer.
6. **Path reconstruction:**  
   Once `curr == goal`, trace `came_from` backwards from `goal` to `start` (stopping at `None`) and reverse the list.

### Termination Report Specification
Upon termination, the program reports:
- whether a solution was found (`found`: `True` or `False`);
- the ordered solution path (list of `(row, col)` coordinates and ASCII `*` overlay);
- the path length (`len(path) - 1`, number of unit-cost steps);
- the number of states expanded (distinct states popped and expanded from the frontier).

> **Think About It (Task 1):**  
> Designing the agent before prompting constrains the LLM to translate a verified architecture (immutable tuple states, parent-pointer map, tie-broken min-heap, pop-time goal check) rather than inventing ad-hoc or bug-prone data structures.

---

## Task 2: Ask an LLM to Generate A* (Prompt & Final Python Program)

### Prompt Used (Aligned with Task 1 Design)
```text
I am implementing a goal-based search agent in Python based on my design.
The environment is a 2D ASCII grid where '#' is an obstacle, '.' is a free cell, 'S' is the start, and 'G' is the goal.
Represent each state as an immutable (row, col) tuple and wrap the grid in a WarehouseEnvironment class with is_valid(row, col) and get_neighbors(state).
The agent can move Up, Down, Left, or Right with unit cost 1.
Implement A* search using Manhattan distance h(n) = |r - r_G| + |c - c_G|.
The program should:
- maintain a min-heap frontier using heapq storing (f_score, counter, state) to break ties safely;
- store g_score and came_from in dictionaries and track closed_set to avoid re-expanding states;
- test curr == goal when popping from the frontier;
- reconstruct the path via came_from parent pointers;
- report whether a solution was found, the path, the path length, and the number of states expanded.
Also include BFS and alternative heuristic options (zero, Euclidean, 2 * Manhattan) so I can run comparative experiments.
```

### Final Verified Python Program (`258` lines)

```python
from collections import deque
import heapq
import math
from typing import Callable, Dict, List, Optional, Tuple


class WarehouseEnvironment:
    """Represents a 2D ASCII grid warehouse environment."""

    ACTIONS: List[Tuple[str, int, int]] = [
        ("Up", -1, 0),
        ("Down", 1, 0),
        ("Left", 0, -1),
        ("Right", 0, 1),
    ]

    def __init__(self, grid: List[str]) -> None:
        self.grid = grid
        self.rows = len(grid)
        self.cols = len(grid[0])
        self.start = self._find_symbol("S")
        self.goal = self._find_symbol("G")

    def _find_symbol(self, symbol: str) -> Optional[Tuple[int, int]]:
        for r in range(self.rows):
            for c in range(self.cols):
                if self.grid[r][c] == symbol:
                    return (r, c)
        return None

    def is_valid(self, row: int, col: int) -> bool:
        return (
            0 <= row < self.rows
            and 0 <= col < self.cols
            and self.grid[row][col] != "#"
        )

    def get_neighbors(self, state: Tuple[int, int]) -> List[Tuple[int, int]]:
        r, c = state
        neighbors: List[Tuple[int, int]] = []
        for _, dr, dc in self.ACTIONS:
            nr, nc = r + dr, c + dc
            if self.is_valid(nr, nc):
                neighbors.append((nr, nc))
        return neighbors

    def render_path(self, path: List[Tuple[int, int]]) -> str:
        path_set = set(path)
        lines: List[str] = []
        for r in range(self.rows):
            chars: List[str] = []
            for c in range(self.cols):
                pos = (r, c)
                if pos == self.start:
                    chars.append("S")
                elif pos == self.goal:
                    chars.append("G")
                elif pos in path_set:
                    chars.append("*")
                else:
                    chars.append(self.grid[r][c])
            lines.append("".join(chars))
        return "\n".join(lines)


def manhattan_distance(a: Tuple[int, int], b: Tuple[int, int]) -> float:
    return float(abs(a[0] - b[0]) + abs(a[1] - b[1]))


def euclidean_distance(a: Tuple[int, int], b: Tuple[int, int]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def zero_heuristic(a: Tuple[int, int], b: Tuple[int, int]) -> float:
    return 0.0


def double_manhattan(a: Tuple[int, int], b: Tuple[int, int]) -> float:
    return 2.0 * manhattan_distance(a, b)


def reconstruct_path(
    came_from: Dict[Tuple[int, int], Optional[Tuple[int, int]]],
    goal: Tuple[int, int],
) -> List[Tuple[int, int]]:
    path: List[Tuple[int, int]] = []
    curr: Optional[Tuple[int, int]] = goal
    while curr is not None:
        path.append(curr)
        curr = came_from[curr]
    path.reverse()
    return path


def astar_search(
    env: WarehouseEnvironment,
    heuristic: Callable[[Tuple[int, int], Tuple[int, int]], float] = manhattan_distance,
) -> Dict[str, object]:
    if env.start is None or env.goal is None:
        return {"found": False, "path": [], "length": 0, "expanded": 0}

    start = env.start
    goal = env.goal
    counter = 0
    h_start = heuristic(start, goal)
    frontier: List[Tuple[float, int, Tuple[int, int]]] = [(h_start, counter, start)]
    came_from: Dict[Tuple[int, int], Optional[Tuple[int, int]]] = {start: None}
    g_score: Dict[Tuple[int, int], int] = {start: 0}
    closed_set = set()
    states_expanded = 0

    while frontier:
        _, _, curr = heapq.heappop(frontier)
        if curr in closed_set:
            continue
        closed_set.add(curr)
        states_expanded += 1

        if curr == goal:
            path = reconstruct_path(came_from, goal)
            return {
                "found": True,
                "path": path,
                "length": len(path) - 1,
                "expanded": states_expanded,
            }

        for nxt in env.get_neighbors(curr):
            if nxt in closed_set:
                continue
            tentative_g = g_score[curr] + 1
            if tentative_g < g_score.get(nxt, float("inf")):
                came_from[nxt] = curr
                g_score[nxt] = tentative_g
                f_score = tentative_g + heuristic(nxt, goal)
                counter += 1
                heapq.heappush(frontier, (f_score, counter, nxt))

    return {"found": False, "path": [], "length": 0, "expanded": states_expanded}


def bfs_search(env: WarehouseEnvironment) -> Dict[str, object]:
    if env.start is None or env.goal is None:
        return {"found": False, "path": [], "length": 0, "expanded": 0}

    start = env.start
    goal = env.goal
    frontier = deque([start])
    came_from: Dict[Tuple[int, int], Optional[Tuple[int, int]]] = {start: None}
    visited = {start}
    states_expanded = 0

    while frontier:
        curr = frontier.popleft()
        states_expanded += 1

        if curr == goal:
            path = reconstruct_path(came_from, goal)
            return {
                "found": True,
                "path": path,
                "length": len(path) - 1,
                "expanded": states_expanded,
            }

        for nxt in env.get_neighbors(curr):
            if nxt not in visited:
                visited.add(nxt)
                came_from[nxt] = curr
                frontier.append(nxt)

    return {"found": False, "path": [], "length": 0, "expanded": states_expanded}


if __name__ == "__main__":
    WAREHOUSE_MAP = [
        "#################",
        "#S....#.........#",
        "#.###.#.#######.#",
        "#...#.#.......#.#",
        "###.#.#######.#.#",
        "#...#.........#.#",
        "#.###########.#.#",
        "#.............#G#",
        "#################",
    ]

    TRIVIAL_MAP = [
        "#####",
        "#SG##",
        "#####",
    ]

    NO_SOLUTION_MAP = [
        "#######",
        "#S....#",
        "###.###",
        "#...#G#",
        "#######",
    ]

    ALT_PATHS_MAP = [
        "#######",
        "#S...G#",
        "#.###.#",
        "#.....#",
        "#######",
    ]

    HEURISTIC_TRAP_MAP = [
        "###########",
        "#.........#",
        "#S#####...#",
        "#.....#G..#",
        "#####.#.#.#",
        "#.......#.#",
        "###########",
    ]

    tests = [
        ("Test 1: Original warehouse", WAREHOUSE_MAP),
        ("Test 2: Trivial case", TRIVIAL_MAP),
        ("Test 3: No solution", NO_SOLUTION_MAP),
        ("Test 4: Alternative paths", ALT_PATHS_MAP),
    ]

    print("=== TASK 3: SYSTEMATIC TESTS (A* WITH MANHATTAN) ===")
    for name, grid in tests:
        env = WarehouseEnvironment(grid)
        res = astar_search(env, manhattan_distance)
        print(f"{name}: found={res['found']}, length={res['length']}, expanded={res['expanded']}")
        print(f"  path={res['path']}")
        if res["found"]:
            print(env.render_path(res["path"]))

    print("\n=== TASK 5: BFS vs A* ON ORIGINAL WAREHOUSE ===")
    orig_env = WarehouseEnvironment(WAREHOUSE_MAP)
    res_bfs = bfs_search(orig_env)
    res_astar = astar_search(orig_env, manhattan_distance)
    print(f"BFS: found={res_bfs['found']}, length={res_bfs['length']}, expanded={res_bfs['expanded']}")
    print(f"A*:  found={res_astar['found']}, length={res_astar['length']}, expanded={res_astar['expanded']}")

    print("\n=== TASK 6: HEURISTIC INVESTIGATION (ORIGINAL WAREHOUSE) ===")
    heuristics = [
        ("h(n) = 0", zero_heuristic),
        ("Euclidean", euclidean_distance),
        ("Manhattan", manhattan_distance),
        ("2 * Manhattan", double_manhattan),
    ]
    for label, h_fn in heuristics:
        r = astar_search(orig_env, h_fn)
        print(f"{label:15s}: found={r['found']}, length={r['length']}, expanded={r['expanded']}")

    print("\n=== TASK 6: HEURISTIC INVESTIGATION (MULTI-PATH DIAGNOSTIC GRID) ===")
    trap_env = WarehouseEnvironment(HEURISTIC_TRAP_MAP)
    for label, h_fn in heuristics:
        r = astar_search(trap_env, h_fn)
        print(f"{label:15s}: found={r['found']}, length={r['length']}, expanded={r['expanded']}, path={r['path']}")
```

---

## Task 3: Test the Generated Program

### Summary of Systematic Test Results (Observed Execution Output)

| Test Case | Solution Found | Path Length | States Expanded | Outcome Verification |
| :--- | :---: | :---: | :---: | :--- |
| **Test 1: Original warehouse** | `True` | `40` | `64` | Finds the unique shortest 40-step collision-free route. |
| **Test 2: Trivial case** | `True` | `1` | `2` | Finds the immediate 1-step move `(1, 1) -> (1, 2)`. |
| **Test 3: No solution** | `False` | `0` | `9` | Explores all 9 reachable cells and returns `False` without looping. |
| **Test 4: Alternative paths** | `True` | `4` | `5` | Selects the 4-step upper corridor over the 8-step lower loop. |

### Detailed Test Records

#### Test 1: Original warehouse
- **Solution found:** `True`
- **Path length:** `40` steps
- **States expanded:** `64`
- **Path:**
  `[(1, 1), (1, 2), (1, 3), (1, 4), (1, 5), (2, 5), (3, 5), (4, 5), (5, 5), (5, 6), (5, 7), (5, 8), (5, 9), (5, 10), (5, 11), (5, 12), (5, 13), (4, 13), (3, 13), (3, 12), (3, 11), (3, 10), (3, 9), (3, 8), (3, 7), (2, 7), (1, 7), (1, 8), (1, 9), (1, 10), (1, 11), (1, 12), (1, 13), (1, 14), (1, 15), (2, 15), (3, 15), (4, 15), (5, 15), (6, 15), (7, 15)]`
- **Visualized Path:**
```text
#################
#S****#*********#
#.###*#*#######*#
#...#*#*******#*#
###.#*#######*#*#
#...#*********#*#
#.###########.#*#
#.............#G#
#################
```

#### Test 2: Trivial case
- **Map:**
```text
#####
#SG##
#####
```
- **Solution found:** `True` | **Path length:** `1` | **States expanded:** `2`
- **Path:** `[(1, 1), (1, 2)]`

#### Test 3: No solution
- **Map:**
```text
#######
#S....#
###.###
#...#G#
#######
```
- **Solution found:** `False` | **Path length:** `0` | **States expanded:** `9`
- **Path:** `[]` (Terminates cleanly once the frontier empties after expanding all 9 reachable cells.)

#### Test 4: Alternative paths
- **Map:**
```text
#######
#S...G#
#.###.#
#.....#
#######
```
- **Solution found:** `True` | **Path length:** `4` | **States expanded:** `5`
- **Path:** `[(1, 1), (1, 2), (1, 3), (1, 4), (1, 5)]` (Correctly chooses the 4-step upper path instead of the 8-step lower detour.)

> **Think About It (Task 3):**  
> *"Working output $\neq$ validated algorithm."* A search program might return a valid-looking path on the original map while silently failing to return shortest paths (e.g., if it uses DFS or checks `curr == goal` on insertion rather than pop), crashing on tie-breaks, or hanging on unsolvable maps. Only targeted test cases where the expected optimum or failure mode is known beforehand validate algorithmic correctness.

---

## Task 4: Inspect the A* Algorithm

### Concept Mapping Table (Referencing the Python Program in Task 2)

| Concept | Where does it appear in the code? |
| :--- | :--- |
| **State** | 2-tuple `(row, col)` stored in `start`, `goal`, `curr`, `nxt` (lines `102–137`). |
| **Action** | Cardinal offset vectors in `WarehouseEnvironment.ACTIONS` (lines `10–15`). |
| **Transition** | `WarehouseEnvironment.get_neighbors(state)` computing `(r + dr, c + dc)` validated by `is_valid(nr, nc)` (lines `31–45`). |
| **Goal test** | `if curr == goal:` inside `astar_search` immediately after popping from the frontier (line `119`). |
| **$g(n)$** | `g_score` dictionary (`{start: 0}`) and `tentative_g = g_score[curr] + 1` (lines `108`, `131`, `134`). |
| **$h(n)$** | `manhattan_distance(a, b)` (lines `66–67`), called as `heuristic(start, goal)` (line `105`) and `heuristic(nxt, goal)` (line `135`). |
| **$f(n)$** | `f_score = tentative_g + heuristic(nxt, goal)` (line `135`), stored as first tuple element in `frontier`. |
| **Frontier** | Min-heap `frontier` managed via `heapq.heappop(frontier)` (line `113`) and `heapq.heappush(frontier, ...)` (line `137`). |
| **Visited states** | `closed_set` (lines `109`, `114`, `116`, `129`) prevents re-expanding popped states; `g_score` tracks best known costs for discovered states. |
| **Path reconstruction** | `came_from` parent dictionary (lines `107`, `133`) traced backwards by `reconstruct_path(came_from, goal)` (lines `82–92`). |

### Task 4 Questions

- **(a) What data structure is used for the A\* frontier?**  
  A binary min-heap priority queue implemented via Python's `heapq` module over a `list` of tuples `(f_score, counter, state)`.

- **(b) How does the program select the next state to expand?**  
  `heapq.heappop(frontier)` pops the entry with the smallest `f_score` (breaking ties by FIFO insertion `counter`). If that state is already in `closed_set` (a stale duplicate pushed before a cheaper path was found), it is skipped until an unexpanded state is selected.

- **(c) Where is the heuristic calculated?**  
  Initially for the start state (`h_start = heuristic(start, goal)`, line `105`), and then for each unclosed neighbor `nxt` whenever a shorter path `tentative_g < g_score.get(nxt, float("inf"))` is discovered (`heuristic(nxt, goal)`, line `135`).

- **(d) Does the program explicitly calculate $f(n) = g(n) + h(n)$?**  
  Yes, explicitly at line `135`: `f_score = tentative_g + heuristic(nxt, goal)`.

- **(e) How does the program prevent unnecessary repeated exploration?**  
  Two mechanisms work together: `closed_set` ensures each popped state is expanded at most once (ignoring stale heap entries via `if curr in closed_set: continue` and skipping closed neighbors via `if nxt in closed_set: continue`), and `if tentative_g < g_score.get(nxt, float("inf")):` prevents pushing worse or equal-cost paths onto the heap.

---

## Task 5: Compare A* with Blind Search

### Experimental Comparison on the Original Warehouse Map

| Measure | BFS | A* (Manhattan) |
| :--- | :---: | :---: |
| **Solution found** | `True` | `True` |
| **Path length** | `40` | `40` |
| **States expanded** | `64` | `64` |

### Task 5 Questions

- **(a) Did both algorithms find a solution?**  
  Yes, both found a valid collision-free path from `(1, 1)` to `(7, 15)`.

- **(b) Did they find paths of the same length?**  
  Yes. Both algorithms found the unique optimal path length of `40` steps (BFS is optimal for uniform unit-cost graphs; A\* is optimal because Manhattan distance is admissible).

- **(c) Which algorithm expanded fewer states?**  
  On this specific $9 \times 17$ maze, **neither** expanded fewer states: both BFS and A\* expanded all `64` reachable states.

- **(d) Why might A\* expand fewer states—and why did it expand 64 here?**  
  In general open or loosely obstructed grids, A\* expands dramatically fewer states than BFS because $f(n) = g(n) + h(n)$ steers expansion toward the goal, pruning branches that move away from `G`. However, the laboratory's maze has a **spiral/bottle-neck geometry** with only `64` reachable cells in total: to reach `G = (7, 15)` (cost `40`), the robot must detour north-west through `(1, 7)` (where $g = 26, h = 14 \implies f = 40$) and then walk down the single-lane eastern corridor `(1, 15) -> ... -> (7, 15)` (where every cell has $f = 40$). Every dead-end and non-corridor cell in the maze (such as `(7, 13)` at $g = 26, h = 2, f = 28$) has $f < 40$, so A\* must still expand all 49 cells with $f < 40$ plus the 15 corridor cells at $f = 40$, totaling `64` states.

> **Think About It (Task 5):**  
> *"What information does the algorithm use to decide where to search next?"*  
> BFS uses only $g(n)$ (path distance from `S`), expanding concentric rings blindly in all directions. A\* uses $g(n) + h(n)$, combining exact past cost with a domain-specific estimate of remaining distance to `G`. Whenever a maze forces the optimal path through a high-cost detour whose bottleneck $f$-value exceeds the $f$-values of local dead ends, any admissible heuristic must explore those dead ends before crossing the bottleneck.

---

## Task 6: Investigate the Heuristic

### Why Manhattan Distance is Appropriate Here
Because the robot moves strictly horizontally or vertically (no diagonal movement) with unit step cost `1`, the minimum possible number of steps between $(r_1, c_1)$ and $(r_2, c_2)$ even without obstacles is exactly $|r_1 - r_2| + |c_1 - c_2|$. Therefore, Manhattan distance is:
- **Admissible:** $h(n) \le h^*(n)$ (obstacles can only increase path length, never shorten it below Manhattan distance), guaranteeing optimal paths.
- **Consistent (Monotonic):** $|h(n) - h(n')| \le 1 = c(n, a, n')$ for every cardinal neighbor $n'$, ensuring the first time a state is popped from the frontier, its shortest path $g(n)$ has already been found.

### Experiment 6A: Original Warehouse Map ($9 \times 17$, 64 Reachable Cells)

| Heuristic Variant | Solution Found | Path Length | States Expanded |
| :--- | :---: | :---: | :---: |
| **$h(n) = 0$** | `True` | `40` | `64` |
| **Euclidean distance** | `True` | `40` | `64` |
| **Manhattan distance** | `True` | `40` | `64` |
| **$2 \times \text{Manhattan}$** | `True` | `40` | `64` |

*Observation on the Original Map:* Because all 64 reachable cells lie behind or along the northern bottleneck `(1, 7)` (where $f = 40$ for Manhattan and $f = 26 + 2(14) = 54$ for $2 \times \text{Manhattan}$, exceeding dead-end values like `(7, 13)` with $f = 26 + 2(2) = 30$), all four variants expand all 64 reachable cells and return the single corridor path of length `40`.

### Experiment 6B: Multi-Path Diagnostic Grid (`HEURISTIC_TRAP_MAP`, $7 \times 11$)
To observe experimentally how the four heuristics diverge in node expansion and optimality when multiple routes exist, we ran the exact same code on `HEURISTIC_TRAP_MAP`:

```text
###########
#.........#
#S#####...#
#.....#G..#
#####.#.#.#
#.......#.#
###########
```

| Heuristic Variant | Solution Found | Path Length | States Expanded | Behavior Observed |
| :--- | :---: | :---: | :---: | :--- |
| **$h(n) = 0$** | `True` | `9` (Optimal) | `20` | Degrades to Uniform-Cost Search (BFS on unit grid); expands uniformly in all directions. |
| **Euclidean distance** | `True` | `9` (Optimal) | `16` | Admissible ($h_{\text{Euc}} \le h_{\text{Manh}} \le h^*$); prunes 4 states vs. $h=0$. |
| **Manhattan distance** | `True` | `9` (Optimal) | `16` | Tighter admissible bound on 4-connected grids; finds optimal 9-step upper route. |
| **$2 \times \text{Manhattan}$** | `True` | **`11` (Suboptimal)** | **`12`** | **Inadmissible ($h > h^*$):** Expands fewer nodes (`12`), but greedily commits to the lower detour and misses the 9-step shortest path! |

> **Think About It (Task 6):**  
> *"What happens to the behaviour of A\* when the heuristic becomes too optimistic or too aggressive?"*  
> - **Too optimistic ($h(n) \ll h^*(n)$, e.g., $h(n) = 0$):** A\* remains **optimal**, but loses directional guidance and degrades toward blind Uniform-Cost Search / BFS, expanding many unnecessary states (`20` vs `16`).  
> - **Too aggressive ($h(n) > h^*(n)$, e.g., $2 \times \text{Manhattan}$):** Admissibility is violated. Search behaves greedily—expanding fewer states (`12`) by chasing states that look close to `G`—but **loses optimality**, returning a `11`-step suboptimal detour instead of the true `9`-step shortest path.

---

## Task 7: Evaluate the LLM-Generated Agent

### Reflection Questions 1–8

1. **What parts of the generated code were correct immediately?**  
   Grid parsing (`_find_symbol`), boundary and obstacle validation (`is_valid`), cardinal neighbor generation (`get_neighbors`), Manhattan distance calculation, and parent-pointer path reconstruction (`reconstruct_path`).
2. **Did you find any bugs or design problems?**  
   Two common issues arise in minimal LLM A\* implementations unless explicitly guarded against: (a) omitting a tie-breaker counter in `heapq` tuples or omitting `closed_set` re-expansion guards, and (b) performing the goal check when pushing neighbors onto the frontier rather than when popping from the frontier (which breaks optimality if a shorter path to `G` exists in the heap).
3. **How did you discover those problems?**  
   By systematically inspecting the search loop (Task 4) and running structured tests (Task 3, especially Test 3 for termination and Test 4 for shortest-path guarantees, plus Task 6's `HEURISTIC_TRAP_MAP`).
4. **Did the LLM use terminology or data structures that you did not understand?**  
   The implementation uses standard Python structures (`heapq`, `collections.deque`, `set`, `dict`), type hints (`Callable`, `Optional`), and classical search terminology (`frontier`, `closed_set`, `g_score`, `came_from`).
5. **Did you modify the LLM-generated code?**  
   Yes—standardized the priority queue tuple with a monotonic `counter` tie-breaker, enforced pop-time goal checking with `closed_set`, parameterized `heuristic` as a callable argument, and added `bfs_search` and `render_path`.
6. **Which tests were most useful?**  
   Test 3 (no solution) confirmed termination without infinite loops, Test 4 (alternative paths) confirmed shortest-path selection, and Experiment 6B (`HEURISTIC_TRAP_MAP`) directly demonstrated the suboptimality failure of inadmissible heuristics.
7. **Could you have trusted the program without testing it?**  
   No. Syntactically valid code with plausible ASCII output on a single map can still contain subtle optimality bugs (like generation-time goal tests) or fail on blocked goals.
8. **What did you understand about A\* that you did not understand before implementing it?**  
   First, that `closed_set` + pop-time goal testing are essential to prevent suboptimality when stale entries exist in `heapq`; second, why an admissible heuristic still expands the whole connected component on bottlenecked spiral mazes where every dead-end cell has $f(n) < f(\text{goal})$.

### Engineering Attribution Summary

1. **What you designed yourself:**  
   The formal search formulation $\mathcal{P} = (S, A, T, s_0, G, c)$, `(row, col)` tuple state representation, `WarehouseEnvironment` boundary/obstacle rules, pop-time goal checking, tie-broken frontier structure, and the systematic test suite (Tests 1–4 and diagnostic heuristic grid).
2. **What the LLM suggested:**  
   The concrete Python module structure using `heapq`, `collections.deque`, `math.hypot`, `came_from` dictionary reconstruction, type annotations, and boilerplate test harness.
3. **What you accepted:**  
   The overall class/function decomposition (`WarehouseEnvironment`, `reconstruct_path`, `astar_search`, `bfs_search`) and dictionary-based `g_score` tracking.
4. **What you changed:**  
   Enforced a monotonic `counter` in `heapq` tuples, checked `curr in closed_set` upon popping, parameterized `heuristic` for Task 6 experiments, and added `HEURISTIC_TRAP_MAP` to expose inadmissible heuristic suboptimality.
5. **What you tested:**  
   Executed all four Task 3 maps (Original, Trivial, No Solution, Alternative Paths), Task 5 BFS vs. A\* comparison, and Task 6 heuristic comparisons ($h=0$, Euclidean, Manhattan, $2 \times \text{Manhattan}$) on both the original warehouse map and the multi-path diagnostic grid.

---

## Section 6: Final Reflection

1. **Why is it important to formulate the search problem before writing the search algorithm?**  
   Formulating $\mathcal{P} = (S, A, T, s_0, G, c)$ before coding forces a precise mathematical definition of what constitutes a state, which transitions are valid, when the goal is reached, and how path cost accumulates. Without this specification, implementation easily introduces unintended behavior—such as permitting diagonal moves, overlooking boundary conditions, or conflating coordinate conventions—that undermines correctness regardless of how clean the search loop looks. Once the problem formulation is explicit, the search algorithm follows systematically as an engine operating over well-defined states and transitions.

2. **In what sense is A\* an “informed” search algorithm?**  
   A\* is informed because it incorporates domain-specific knowledge about the target location via a heuristic function $h(n)$ that estimates the remaining cost from state $n$ to the goal. Blind algorithms such as BFS and DFS only track information about states already visited or distance $g(n)$ from the start, expanding uniformly without knowing whether a move heads toward or away from the goal. By ranking states using $f(n) = g(n) + h(n)$, A\* balances actual accumulated path cost against goal-directed guidance.

3. **Why does the choice of heuristic matter?**  
   The heuristic simultaneously governs both optimality and computational efficiency. If $h(n)$ is admissible ($h(n) \le h^*(n)$), A\* is mathematically guaranteed to return an optimal path, and a tighter admissible heuristic (such as Manhattan over Euclidean or $h=0$ on 4-connected grids) prunes more irrelevant states. Conversely, if $h(n)$ overestimates true remaining cost (as seen when doubling Manhattan distance on `HEURISTIC_TRAP_MAP`), A\* can expand fewer states at the cost of losing optimality and returning a suboptimal path.

4. **What did the LLM contribute to the engineering process?**  
   The LLM acted as a rapid software engineering assistant that translated the human-specified design into clean, idiomatic Python boilerplate using `heapq`, `deque`, and parent-pointer reconstruction. It accelerated implementation, added clear type annotations and ASCII rendering helpers, and freed time to focus on algorithmic verification, comparative testing, and experimental analysis.

5. **What could go wrong if an engineer simply accepted LLM-generated code without testing it?**  
   Unverified LLM code can look syntactically polished while harboring critical logical defects: priority queue `TypeError` failures when `f`-scores tie, infinite loops on unsolvable maps if `closed_set` is mismanaged, or silent suboptimality if the goal test is placed at neighbor generation rather than node expansion. As demonstrated in this laboratory, working output on a single example does not validate an algorithm; the human engineer remains solely responsible for correctness, edge-case testing, and interpretation.

---

## Appendix: LLM Prompts Used

### Prompt 1 — Initial A* Agent Implementation (Task 2)
```text
I am implementing a goal-based search agent in Python based on my design.
The environment is a 2D ASCII grid where '#' is an obstacle, '.' is a free cell, 'S' is the start, and 'G' is the goal.
Represent each state as an immutable (row, col) tuple and wrap the grid in a WarehouseEnvironment class with is_valid(row, col) and get_neighbors(state).
The agent can move Up, Down, Left, or Right with unit cost 1.
Implement A* search using Manhattan distance h(n) = |r - r_G| + |c - c_G|.
The program should:
- maintain a min-heap frontier using heapq storing (f_score, counter, state) to break ties safely;
- store g_score and came_from in dictionaries and track closed_set to avoid re-expanding states;
- test curr == goal when popping from the frontier;
- reconstruct the path via came_from parent pointers;
- report whether a solution was found, the path, the path length, and the number of states expanded.
```

### Prompt 2 — BFS Comparison & Heuristic Variants (Tasks 5 & 6)
```text
Extend the existing warehouse navigation module without modifying the original WarehouseEnvironment behavior:
1. Add bfs_search(env) using collections.deque with the same termination dictionary format.
2. Parameterize astar_search(env, heuristic=manhattan_distance) so we can pass zero_heuristic, euclidean_distance, manhattan_distance, and double_manhattan.
3. Explain why Manhattan distance is appropriate for 4-connected grid movement.
```
