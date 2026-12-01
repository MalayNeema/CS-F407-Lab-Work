# Logical Reasoning for Planning (STRIPS + BFS + Prolog Verifier)

A complete laboratory implementation and formal report for **Logical Reasoning for Planning** (`Logic + Search = Planning`), combining STRIPS propositional planning in Python with an optional SWI-Prolog logical verifier.

## Repository Structure

```
logical_planning_lab/
├── logical_planner.py            # STRIPS Action model, BFS planner, Tests A/B/C, plan verifier
├── planner.pl                    # SWI-Prolog knowledge base & verification rules (Tasks 6-8)
├── logical_planning_lab.ipynb    # Interactive Jupyter Notebook covering all tasks
├── REPORT.md                     # Complete written report (Tasks 0-8 & Reflections)
├── requirements.txt              # Standard library only (Python 3.9+)
├── .gitignore                    # Python/Jupyter ignore rules
└── README.md                     # Documentation
```

## Quick Start

Run the planner, full test suite (Tests A, B, C), independent plan verifier, and Horn-clause checks:

```bash
python logical_planner.py
```

### Optional SWI-Prolog Verification
If SWI-Prolog (`swipl`) is installed:
```bash
swipl -s planner.pl -g "can_move(a,b), valid_move(b,c), reduce_speed, halt."
```

## Summary of Observed Results

- **Test A (Solvable Problem):** Found 4-step optimal plan (`6` states expanded):
  `PickUp(Package, A) -> Move(A, B) -> Move(B, C) -> Drop(Package, C)`
- **Test B (Impossible Problem — `PickUp` removed):** Reports `No plan found` after expanding `3` states.
- **Test C (Irrelevant Actions):** Move-only robot reachability (`At(Robot, C)`) correctly returns `False` (`3` expanded); full action set finds the valid 4-step package delivery plan (`6` expanded).
- **Prolog Verifier Checks:** `can_move(a, b) = True`, `can_move(a, c) = False`, `valid_move(a, c) = False`, `reduce_speed = True`.

For full answers to Tasks 0–8, "Think About It" questions, and Reflection Questions, see [`REPORT.md`](REPORT.md).
