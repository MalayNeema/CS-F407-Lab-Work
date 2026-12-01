"""
Laboratory: Logical Reasoning for Planning
Logic + Search = Planning

Implements a STRIPS-style propositional planning agent using Breadth-First Search (BFS),
an independent forward state-transition plan verifier, and a minimal Horn-clause verifier
mirroring the optional Prolog tasks (Tasks 6-8).
"""

from collections import deque
from dataclasses import dataclass
from typing import FrozenSet, List, Optional, Set, Tuple


@dataclass(frozen=True)
class Action:
    """STRIPS action schema with positive/negative preconditions and effects."""

    name: str
    pos_pre: FrozenSet[str]
    neg_pre: FrozenSet[str]
    pos_eff: FrozenSet[str]
    neg_eff: FrozenSet[str]

    def is_applicable(self, state: FrozenSet[str]) -> bool:
        """Logical check: S |= Preconditions(a)."""
        return self.pos_pre.issubset(state) and self.neg_pre.isdisjoint(state)

    def apply(self, state: FrozenSet[str]) -> FrozenSet[str]:
        """State transition: S' = (S \\ neg_eff) U pos_eff."""
        if not self.is_applicable(state):
            raise ValueError(f"Action {self.name} is not applicable in state {sorted(state)}")
        return (state - self.neg_eff) | self.pos_eff


def build_warehouse_actions(include_pickup: bool = True) -> List[Action]:
    """Builds the grounded action set for the 3-location warehouse (A, B, C)."""
    actions: List[Action] = []

    # Connected edges: A<->B and B<->C
    edges = [("A", "B"), ("B", "A"), ("B", "C"), ("C", "B")]
    for src, dst in edges:
        actions.append(
            Action(
                name=f"Move({src}, {dst})",
                pos_pre=frozenset({f"At(Robot, {src})"}),
                neg_pre=frozenset(),
                pos_eff=frozenset({f"At(Robot, {dst})"}),
                neg_eff=frozenset({f"At(Robot, {src})"}),
            )
        )

    locations = ["A", "B", "C"]
    if include_pickup:
        for loc in locations:
            actions.append(
                Action(
                    name=f"PickUp(Package, {loc})",
                    pos_pre=frozenset({f"At(Robot, {loc})", f"At(Package, {loc})"}),
                    neg_pre=frozenset({"Holding(Package)"}),
                    pos_eff=frozenset({"Holding(Package)"}),
                    neg_eff=frozenset({f"At(Package, {loc})"}),
                )
            )

    for loc in locations:
        actions.append(
            Action(
                name=f"Drop(Package, {loc})",
                pos_pre=frozenset({f"At(Robot, {loc})", "Holding(Package)"}),
                neg_pre=frozenset(),
                pos_eff=frozenset({f"At(Package, {loc})"}),
                neg_eff=frozenset({"Holding(Package)"}),
            )
        )

    return actions


def plan_bfs(
    initial_state: FrozenSet[str],
    goal: FrozenSet[str],
    actions: List[Action],
) -> Tuple[Optional[List[Tuple[Action, FrozenSet[str]]]], int]:
    """
    Breadth-first search over logical states.
    Returns (plan_with_states, states_expanded), where plan_with_states is None if no plan exists.
    """
    if goal.issubset(initial_state):
        return [], 0

    queue: deque[Tuple[FrozenSet[str], List[Tuple[Action, FrozenSet[str]]]]] = deque(
        [(initial_state, [])]
    )
    visited: Set[FrozenSet[str]] = {initial_state}
    states_expanded = 0

    while queue:
        current_state, path = queue.popleft()
        states_expanded += 1

        for action in actions:
            if action.is_applicable(current_state):
                next_state = action.apply(current_state)
                new_path = path + [(action, next_state)]

                if goal.issubset(next_state):
                    return new_path, states_expanded

                if next_state not in visited:
                    visited.add(next_state)
                    queue.append((next_state, new_path))

    return None, states_expanded


def verify_plan(
    initial_state: FrozenSet[str],
    goal: FrozenSet[str],
    plan: Optional[List[Action]],
) -> Tuple[bool, List[str]]:
    """Independently executes each action and verifies preconditions and goal satisfaction."""
    if plan is None:
        return False, ["No plan provided."]

    trace: List[str] = [f"S0 = {sorted(initial_state)}"]
    state = initial_state

    for idx, action in enumerate(plan, start=1):
        if not action.is_applicable(state):
            trace.append(
                f"FAILED at step {idx}: {action.name} preconditions "
                f"{sorted(action.pos_pre)} not satisfied in {sorted(state)}"
            )
            return False, trace
        state = action.apply(state)
        trace.append(f"Step {idx}: {action.name} -> S{idx} = {sorted(state)}")

    goal_satisfied = goal.issubset(state)
    trace.append(f"Goal {sorted(goal)} satisfied: {goal_satisfied}")
    return goal_satisfied, trace


def run_prolog_equivalent_checks() -> None:
    """Simulates the Horn-clause queries from Section 7 (Tasks 6-8) for local verification."""
    connected = {("a", "b"), ("b", "a"), ("b", "c"), ("c", "b")}
    can_move = lambda x, y: (x, y) in connected
    valid_move = lambda x, y: (x, y) in connected

    print("\n" + "=" * 72)
    print("SECTION 7: PROLOG-EQUIVALENT LOGICAL VERIFIER CHECKS (TASKS 6-8)")
    print("=" * 72)
    print(f"Task 6: can_move(a, b) -> {can_move('a', 'b')}")
    print(f"Task 6: can_move(a, c) -> {can_move('a', 'c')}")
    print(f"Task 7: valid_move(a, b) -> {valid_move('a', 'b')}")
    print(f"Task 7: valid_move(b, c) -> {valid_move('b', 'c')}")
    print(f"Task 7 Challenge: valid_move(a, c) -> {valid_move('a', 'c')}")

    facts = {"wet_road"}
    rules = [("slippery", "wet_road"), ("reduce_speed", "slippery")]
    inferred = set(facts)
    changed = True
    while changed:
        changed = False
        for head, body in rules:
            if body in inferred and head not in inferred:
                inferred.add(head)
                changed = True
    print(f"Task 8: reduce_speed -> {'reduce_speed' in inferred} (inferred={sorted(inferred)})")


def main() -> None:
    initial_state = frozenset({"At(Robot, A)", "At(Package, A)"})
    goal = frozenset({"At(Package, C)"})

    print("=" * 72)
    print("TASK 3: TEST SUITE FOR LOGICAL PLANNING AGENT")
    print("=" * 72)

    # Test A: Solvable Problem
    actions_a = build_warehouse_actions(include_pickup=True)
    plan_a, expanded_a = plan_bfs(initial_state, goal, actions_a)
    print("\n--- Test A: Solvable Problem ---")
    print(f"Initial State: {sorted(initial_state)}")
    print(f"Goal:          {sorted(goal)}")
    if plan_a is not None:
        print(f"Plan Found:    True ({len(plan_a)} actions, {expanded_a} states expanded)")
        for idx, (act, st) in enumerate(plan_a, start=1):
            print(f"  Step {idx}: {act.name:<18s} -> {sorted(st)}")
        valid, _ = verify_plan(initial_state, goal, [a for a, _ in plan_a])
        print(f"Independent Verification Valid: {valid}")
    else:
        print("No plan found")

    # Test B: Impossible Problem (PickUp removed)
    actions_b = build_warehouse_actions(include_pickup=False)
    plan_b, expanded_b = plan_bfs(initial_state, goal, actions_b)
    print("\n--- Test B: Impossible Problem (PickUp removed) ---")
    print(f"Initial State: {sorted(initial_state)}")
    print(f"Goal:          {sorted(goal)}")
    if plan_b is not None:
        print(f"Plan Found: True -> {[a.name for a, _ in plan_b]}")
    else:
        print(f"Plan Found:    False (Output: No plan found, {expanded_b} states expanded)")

    # Test C: Irrelevant Actions / Robot at C without Package
    # Sub-check 1: Verify Move(A, B) -> Move(B, C) alone does NOT satisfy goal At(Package, C)
    robot_only_actions = [a for a in actions_a if a.name.startswith("Move")]
    plan_robot_only, exp_ro = plan_bfs(initial_state, goal, robot_only_actions)
    # Sub-check 2: Full action set with extra irrelevant moves available (e.g. Move(A, B) while package at A)
    plan_c, expanded_c = plan_bfs(initial_state, goal, actions_a)
    print("\n--- Test C: Irrelevant Actions & Goal Separation ---")
    print(
        f"Move-only actions (robot reaches C, package stays at A): "
        f"Plan Found = {plan_robot_only is not None} ({exp_ro} states expanded)"
    )
    if plan_c is not None:
        print(f"Full action set plan: {[a.name for a, _ in plan_c]} ({expanded_c} states expanded)")
        final_state_c = plan_c[-1][1]
        print(f"Final State reaches At(Package, C): {'At(Package, C)' in final_state_c}")

    run_prolog_equivalent_checks()


if __name__ == "__main__":
    main()
