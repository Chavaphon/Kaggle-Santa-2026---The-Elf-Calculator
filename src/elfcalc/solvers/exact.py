"""Exact solver: layered BFS over sets of held values, proves minimal programs for tiny puzzles.

Why sets of values are enough: if len(starting_values) + L <= registers, any valid program of
length L can be rewritten so that instruction k writes the fresh register len(starting_values) + k.
The set of held values then only grows, so every operand is still available and every target is
still produced. A program that writes a value already held can drop that instruction. So the
search state is the set of values held, and a move adds one new value v = a op b with
0 < v <= value_limit.

Layered BFS returns at the first layer whose state holds every target, which is the minimum
over programs of length <= registers - len(starting_values). Any shorter program is under that
cap too, so a solution found there is minimal over all programs.

Pruning: + and * only for a <= b, - only for a > b, / only when exact, results already held are
skipped, and states are sets (reordered independent instructions collapse into one state).
h = number of missing targets is admissible (one instruction makes at most one new value): a
child is dropped when depth + h exceeds the depth limit.

The search gives up (returns None) when the time budget or the state cap runs out. Scored
puzzles with value_limit <= 16 take milliseconds; the next smallest scored puzzle (limit 7,571,
33 instructions) is far out of reach.
"""

from __future__ import annotations

import time

from ..builder import ProgramBuilder
from ..puzzle import Puzzle
from ..submission import Program

_CHECK_EVERY = 1024


def _moves(state: frozenset[int], limit: int):
    """Yield (op, a, b, v) for every instruction that adds a new value to `state`."""
    vals = sorted(state)
    for i, a in enumerate(vals):
        for b in vals[i:]:  # a <= b
            v = a + b
            if v <= limit and v not in state:
                yield "+", a, b, v
            v = a * b
            if v <= limit and v not in state:
                yield "*", a, b, v
            if b > a:
                v = b - a
                if v not in state:
                    yield "-", b, a, v
            if b % a == 0:
                v = b // a
                if v not in state:
                    yield "/", b, a, v


def _build(puzzle: Puzzle, steps: list[tuple[str, int, int, int]]) -> Program:
    """Turn value-level steps into a register program (each new value gets a fresh register)."""
    reg: dict[int, int] = {}
    for k, v in enumerate(puzzle.starting_values):
        reg.setdefault(v, k)
    free = len(puzzle.starting_values)
    b = ProgramBuilder(puzzle)
    for op, x, y, v in steps:
        got = b.emit(op, reg[x], reg[y], free)
        assert got == v, (op, x, y, v, got)
        reg[v] = free
        free += 1
    assert b.done
    return b.program


def solve_exact(
    puzzle: Puzzle,
    budget: float = 10.0,
    max_states: int = 300_000,
    upper: int | None = None,
) -> Program | None:
    """Provably minimal program for `puzzle`, or None if unsolved within budget.

    budget: seconds before giving up. max_states: cap on visited states (memory).
    upper: only look for programs shorter than this (e.g. a known solution's length);
    None is then also returned when no shorter program exists.
    """
    targets = frozenset(puzzle.targets)
    start = frozenset(puzzle.starting_values)
    if targets <= start:
        return []

    limit = puzzle.value_limit
    max_depth = puzzle.registers - len(puzzle.starting_values)
    if upper is not None:
        max_depth = min(max_depth, upper - 1)

    deadline = time.perf_counter() + budget
    parent: dict[frozenset[int], tuple[frozenset[int], tuple[str, int, int, int]] | None] = {start: None}
    frontier = [start]
    expanded = 0
    depth = 0
    while frontier and depth < max_depth:
        depth += 1
        nxt: list[frozenset[int]] = []
        for state in frontier:
            expanded += 1
            if expanded % _CHECK_EVERY == 0 and time.perf_counter() > deadline:
                return None
            for op, a, b, v in _moves(state, limit):
                child = state | {v}
                if child in parent:
                    continue
                missing = len(targets - child)
                if depth + missing > max_depth:
                    continue
                parent[child] = (state, (op, a, b, v))
                if not missing:
                    steps = []
                    node = child
                    while parent[node] is not None:
                        node, step = parent[node]
                        steps.append(step)
                    return _build(puzzle, steps[::-1])
                nxt.append(child)
                if len(parent) > max_states:
                    return None
        frontier = nxt
    return None
