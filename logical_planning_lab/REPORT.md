# Laboratory Report: Logical Reasoning for Planning

**Course:** Undergraduate Artificial Intelligence  
**Topic:** Logic + Search = Planning (STRIPS Representation, BFS Planning, and Prolog Verification)  
**Deliverables:**
- Python Planner & Test Suite: [`logical_planner.py`](logical_planner.py)
- Prolog Knowledge Base & Verifier: [`planner.pl`](planner.pl)
- Interactive Notebook: [`logical_planning_lab.ipynb`](logical_planning_lab.ipynb)

---

## 1. Task 0: Understand the Planning Problem

### Problem Specification $(I, A, G)$

- **(a) Initial state $I$:**
  $$I = \{\text{At}(\text{Robot}, A),\ \text{At}(\text{Package}, A)\}$$
- **(b) Goal $G$:**
  $$G = \{\text{At}(\text{Package}, C)\}$$
- **(c) Actions available to the robot:**
  - Movement between connected locations ($A \leftrightarrow B$, $B \leftrightarrow C$):
    `Move(A, B)`, `Move(B, A)`, `Move(B, C)`, `Move(C, B)`
  - Pick up package at location $X \in \{A, B, C\}$:
    `PickUp(Package, A)`, `PickUp(Package, B)`, `PickUp(Package, C)`
  - Drop package at location $X \in \{A, B, C\}$:
    `Drop(Package, A)`, `Drop(Package, B)`, `Drop(Package, C)`

- **(d) Preconditions and Effects for Each Action:**

| Action | Positive Preconditions | Negative Preconditions | Positive Effects | Negative Effects |
| :--- | :--- | :--- | :--- | :--- |
| `Move(X, Y)` *(connected $X, Y$)* | $\text{At}(\text{Robot}, X)$ | $\emptyset$ | $\text{At}(\text{Robot}, Y)$ | $\text{At}(\text{Robot}, X)$ |
| `PickUp(Package, X)` | $\text{At}(\text{Robot}, X),\ \text{At}(\text{Package}, X)$ | $\text{Holding}(\text{Package})$ | $\text{Holding}(\text{Package})$ | $\text{At}(\text{Package}, X)$ |
| `Drop(Package, X)` | $\text{At}(\text{Robot}, X),\ \text{Holding}(\text{Package})$ | $\emptyset$ | $\text{At}(\text{Package}, X)$ | $\text{Holding}(\text{Package})$ |

### Initial Applicability Question
Starting from $I = \{\text{At}(\text{Robot}, A), \text{At}(\text{Package}, A)\}$:
- **Is `PickUp(Package, A)` applicable?** **Yes.** Both preconditions $\text{At}(\text{Robot}, A)$ and $\text{At}(\text{Package}, A)$ belong to $I$ (and $\text{Holding}(\text{Package}) \notin I$), so $I \models \text{Preconditions}(\text{PickUp}(\text{Package}, A))$.
- **What about `Drop(Package, C)`?** **No.** Its preconditions are $\text{At}(\text{Robot}, C)$ and $\text{Holding}(\text{Package})$, neither of which holds in $I$.

> **Think About It (Task 0):**  
> An action being in the domain's action list only means it is syntactically defined in the world model. Logical applicability requires checking $S \models \text{Preconditions}(a)$ in the *current* state $S$—if any positive precondition is missing or any negative precondition is present, the action cannot execute.

---

## 2. Task 1: Construct a Plan by Hand

Starting from $S_0 = I$, a minimal valid 4-step plan $(a_1, a_2, a_3, a_4)$ is:

1. $a_1 = \text{PickUp}(\text{Package}, A)$
2. $a_2 = \text{Move}(A, B)$
3. $a_3 = \text{Move}(B, C)$
4. $a_4 = \text{Drop}(\text{Package}, C)$

| State | Action Applied | Facts True in State |
| :--- | :--- | :--- |
| $S_0$ | *(initial state)* | $\text{At}(\text{Robot}, A),\ \text{At}(\text{Package}, A)$ |
| $S_1$ | $\text{PickUp}(\text{Package}, A)$ | $\text{At}(\text{Robot}, A),\ \text{Holding}(\text{Package})$ |
| $S_2$ | $\text{Move}(A, B)$ | $\text{At}(\text{Robot}, B),\ \text{Holding}(\text{Package})$ |
| $S_3$ | $\text{Move}(B, C)$ | $\text{At}(\text{Robot}, C),\ \text{Holding}(\text{Package})$ |
| $S_4$ | $\text{Drop}(\text{Package}, C)$ | $\text{At}(\text{Robot}, C),\ \text{At}(\text{Package}, C)$ |

Since $\text{At}(\text{Package}, C) \in S_4$, we have $S_4 \models G$.

---

## 3. Task 2: Ask an LLM to Implement the Planner

### Exact Prompt Used
```text
I want to implement a simple planning agent in Python.
Represent a state as a set of logical propositions (frozenset[str]).
Each action should contain:
- a name;
- positive preconditions;
- negative preconditions;
- positive effects;
- negative effects.
An action is applicable if all of its preconditions are satisfied by the current state.
When an action is applied:
1. remove its negative effects from the state;
2. add its positive effects to the state.
Use breadth-first search to find a sequence of actions that achieves a specified goal.
The program should also:
- detect when no plan exists;
- print the resulting sequence of actions;
- print the states reached after each action.
Explain the implementation and identify any assumptions you make.
```

### Assumptions & Implementation Mapping (`logical_planner.py`)
- **Closed-World Assumption:** Any proposition not in `state` (a `frozenset[str]`) is treated as false.
- **Deterministic STRIPS Semantics:** Actions take effect instantaneously and deterministically via `(state - neg_eff) | pos_eff`.
- **Single-Robot / Single-Package Grounding:** Actions are grounded over locations `{A, B, C}` with undirected connectivity `A<->B` and `B<->C`.

> **Think About It (Task 2 — Specification-to-Code Mapping):**
> - **Preconditions $\to$ When is an action applicable?** `Action.is_applicable(state)` checks `self.pos_pre.issubset(state) and self.neg_pre.isdisjoint(state)`.
> - **Effects $\to$ How does the state change?** `Action.apply(state)` returns `(state - self.neg_eff) | self.pos_eff`.
> - **Goal $\to$ When does planning terminate?** `if goal.issubset(next_state): return new_path, states_expanded` (and `if goal.issubset(initial_state)` at start).
> - **BFS $\to$ How are alternative plans explored?** `plan_bfs` maintains a FIFO `collections.deque` (`queue`) and a `visited` set of `frozenset` states, expanding plans strictly in increasing action length order.

---

## 4. Task 3: Test the Generated Planner

All three tests were executed in `logical_planner.py` with the following observed results:

| Test Case | Initial State | Goal | Plan Found? | Resulting Plan | Valid? |
| :--- | :--- | :--- | :---: | :--- | :---: |
| **Test A: Solvable Problem** | `{'At(Package, A)', 'At(Robot, A)'}` | `{'At(Package, C)'}` | **Yes** (`6` states expanded) | `['PickUp(Package, A)', 'Move(A, B)', 'Move(B, C)', 'Drop(Package, C)']` | **Yes** (verified by `verify_plan`) |
| **Test B: Impossible Problem** *(PickUp removed)* | `{'At(Package, A)', 'At(Robot, A)'}` | `{'At(Package, C)'}` | **No** (`3` states expanded) | `No plan found` | **Yes** (did not invent an action) |
| **Test C: Irrelevant Actions** *(Move-only vs. full set)* | `{'At(Package, A)', 'At(Robot, A)'}` | `{'At(Package, C)'}` | Move-only: **No** (`3` expanded)<br/>Full set: **Yes** (`6` expanded) | Move-only reaches `At(Robot, C)` without solving goal; Full set executes the valid 4-step delivery plan | **Yes** (`At(Robot, C)` not confused with `At(Package, C)`) |

---

## 5. Task 4: Logic and Search

### Completed Process Flow
```text
       Current state (S)
               ↓
  Check action preconditions
               ↓
Is S |= Preconditions(a)?  (Action applicable?)
               ↓
   Generate successor state: S' = Apply(S, a)
               ↓
    Search over alternatives (BFS queue)
               ↓
         S' |= Goal?
```

### How Logical Reasoning and Search Work Together
1. **Logical Reasoning (`is_applicable` and `apply`)** acts on individual states and actions: it tests whether $S \models \text{Preconditions}(a)$ (filtering out impossible actions) and computes the logical successor state $S' = (S \setminus \text{Del}(a)) \cup \text{Add}(a)$.
2. **Search (`plan_bfs`)** operates at the trajectory level: among all logically applicable actions at each state, BFS systematically explores alternative sequences in a queue without revisiting identical states until a state satisfying $S_n \models G$ is reached (or the search space is exhausted).

> **Think About It (Task 4):**  
> *"Logic determines what is possible; search determines what to try."* Logic defines the legal edges of the state graph; search traverses that graph to discover a sequence of edges reaching the goal.

---

## 6. Task 5 (Optional): Can the LLM Verify Its Own Plan?

### Verification Prompt Used
```text
For every action in the plan [PickUp(Package, A), Move(A, B), Move(B, C), Drop(Package, C)],
identify its preconditions and show that those preconditions are satisfied in the state in which the action is executed.
```

### Independent Execution Trace (`verify_plan` in `logical_planner.py`)
```text
S0 = ['At(Package, A)', 'At(Robot, A)']
Step 1: PickUp(Package, A) -> S1 = ['At(Robot, A)', 'Holding(Package)']
Step 2: Move(A, B)         -> S2 = ['At(Robot, B)', 'Holding(Package)']
Step 3: Move(B, C)         -> S3 = ['At(Robot, C)', 'Holding(Package)']
Step 4: Drop(Package, C)   -> S4 = ['At(Package, C)', 'At(Robot, C)']
Goal ['At(Package, C)'] satisfied: True
```

### Question: Which should you trust more—(a) the LLM's explanation or (b) the independently executed state transitions?
**Trust (b), the independently executed state transitions.** An LLM produces probable text tokens and can hallucinate that a precondition holds (or skip a deleted proposition) in a plausible-sounding narrative. By contrast, `verify_plan()` deterministically checks set inclusion/disjointness and executes state updates on exact data structures—a generated explanation is never a substitute for independent formal or programmatic verification.

---

## 7. Section 5: Reflection Questions

1. **Why is it useful to specify action preconditions and effects before asking an LLM to write the planner?**  
   Writing down preconditions and effects pins down the exact domain semantics (such as requiring `At(Robot, X)` and `At(Package, X)` before picking up, and deleting `At(Package, X)` upon pickup). Without an explicit schema, an LLM may allow teleportation, permit dropping a package that isn't held, or forget to delete old robot locations.
2. **Give an example of an error that could occur if the planner failed to check an action's preconditions.**  
   If preconditions were not checked, the planner could immediately execute `Drop(Package, C)` in $S_0$ (creating `At(Package, C)` in one step while the robot and package are still at $A$), or execute `Move(A, C)` directly even though $A$ and $C$ are only connected through $B$.
3. **Why is a plan that “looks reasonable” not necessarily a valid plan?**  
   A plan like `Move(A, B) -> Move(B, C) -> Drop(Package, C)` reads plausibly in English if a reader forgets that the robot never picked up the package at $A$, or if an intermediate action violates a negative precondition or lacks connectivity. Validity requires formal satisfaction of every precondition at every step.
4. **What did the LLM contribute to the implementation?**  
   The LLM translated the propositional STRIPS design into clean Python boilerplate: the `Action` class structure, `frozenset` precondition/effect operations, BFS queue management with `visited` state tracking, and test-harness scaffolding.
5. **What did you have to verify independently?**  
   We independently verified that `is_applicable` checks both positive and negative preconditions, `apply` removes negative effects before adding positive effects, `Move` only connects valid pairs (`A<->B`, `B<->C`), `No plan found` triggers cleanly on impossible tasks (Test B), irrelevant moves don't confuse robot and package locations (Test C), and every step in Test A passes `verify_plan`.
6. **In this laboratory, where is logical reasoning being used?**  
   Logical reasoning is used in precondition entailment ($S \models \text{Preconditions}(a)$), STRIPS state progression ($S' = (S \setminus \text{Del}(a)) \cup \text{Add}(a)$), goal entailment ($S_n \models G$), and Horn-clause inference in the Prolog verifier (Tasks 6–8).
7. **How is planning related to the search algorithms studied in the previous module?**  
   Classical planning is state-space search where states are structured sets of logical propositions and edges are defined implicitly by applicable STRIPS actions rather than explicit grid coordinates. Running BFS over those logical transitions finds the shortest-step plan just as BFS on a warehouse grid finds the shortest-step path.

### Provenance: Human vs. LLM Contribution
- **Human-designed / specified:** Planning tuple $(I, A, G)$, action schemas, manual plan trace (Task 1), BFS specification prompt, and systematic validation suite (Tests A, B, C + `verify_plan`).
- **LLM-assisted / generated:** Python `Action` dataclass, `plan_bfs` boilerplate, and `planner.pl` skeleton.
- **Human-verified / modified:** Confirmed exact grounded action connectivity (`A<->B`, `B<->C`), added negative precondition `Holding(Package)` on `PickUp` to avoid redundant re-pickups, added independent `verify_plan`, and added a Python Horn-clause verifier for local cross-checking.

---

## 8. Section 7 (Optional Extension): Prolog as a Logical Verifier

All Prolog facts, rules, and queries are provided in [`planner.pl`](planner.pl), and mirrored locally in `run_prolog_equivalent_checks()` inside [`logical_planner.py`](logical_planner.py).

### Task 6: Prolog as a Plan Verifier
- `?- can_move(a, b).` $\implies$ `true.`
- `?- can_move(a, c).` $\implies$ `false.`
- **(a) Why does Prolog return `true` for `can_move(a, b)`?** Because the fact `connected(a, b).` is in the knowledge base and matches the body of rule `can_move(X, Y) :- connected(X, Y).` with `X = a, Y = b`.
- **(b) Why does it not establish `can_move(a, c)`?** Because `connected(a, c).` is neither asserted as a fact nor derivable from any rule in `planner.pl` (under Prolog's closed-world assumption, unprovable goals fail as `false`).
- **(c) Relationship between `can_move(X, Y) :- connected(X, Y).` and $\text{Connected}(X, Y) \to \text{CanMove}(X, Y)$:** The Prolog clause is a definite Horn clause encoding the logical implication: if $\text{Connected}(X, Y)$ can be proved, then $\text{CanMove}(X, Y)$ holds.

### Task 7: Using Prolog to Check a Proposed Plan
- `?- valid_move(a, b).` $\implies$ `true.`
- `?- valid_move(b, c).` $\implies$ `true.`
- `?- valid_move(a, c).` $\implies$ `false.`
- **Challenge (`Move(a, c)`):** Querying `?- valid_move(a, c).` returns `false.`, catching that a direct jump from `a` to `c` is unsupported by the warehouse connectivity facts.

> **Think About It (Task 7):**  
> Even if a Python planner or LLM proposes `Move(a, c)`, a separate declarative verifier (`planner.pl`) rejects it independently against ground-truth domain axioms (*Generate $\to$ Independent Verification*).

### Task 8: Connect Prolog to Logical Reasoning
Query `?- reduce_speed.` succeeds because Prolog resolves backward from the goal through the rules to the ground fact:
$$\text{wet\_road} \text{ (Fact)} \implies (\text{wet\_road} \to \text{slippery}) \text{ (Rule)} \implies (\text{slippery} \to \text{reduce\_speed}) \text{ (Rule)} \implies \text{reduce\_speed} \text{ (Conclusion)}$$

### Section 7.2 Reflection
1. **Difference between a Prolog fact and a Prolog rule:** A **fact** (e.g., `wet_road.`) asserts an unconditional truth in the knowledge base, whereas a **rule** (e.g., `slippery :- wet_road.`) expresses a conditional implication whose head holds whenever its body conditions are satisfied.
2. **How a Prolog query corresponds to entailment:** Issuing `?- Q.` asks whether $Q$ is logically derivable from the facts and rules in the knowledge base via backward-chaining unification (operationalizing $\text{KB} \models Q$ within Prolog's Horn-clause semantics).
3. **Why use Prolog to verify a Python plan:** It decouples plan *generation* (imperative search in Python) from plan *validation* (declarative rules in Prolog), ensuring bugs in search code don't silently pass validation.
4. **Advantage of an independent verifier for LLM-generated plans:** LLMs generate plausible text rather than formal proofs; an independent symbolic verifier checks every proposed action against explicit domain constraints before execution.
