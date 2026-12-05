"""Beam search over the reuse solver's target order (issue #11).

Reuse v2+ builds targets greedily: at each step the remaining target with the lowest estimated
cost given the current registers (solvers/reuse.py, order "greedy"). That is a beam of width 1.
Here a beam keeps the `width` best partial programs. Each depth expands every node with its
`branch` cheapest next targets (same estimate, same tie-break as greedy), and scores a child by

  f = instructions so far + Σ estimated cost of the remaining targets.

The estimate ignores that building one target can make others cheaper, so it overestimates,
but all nodes of a depth have built the same number of targets. Children with the same
(length, remaining targets, registers) are merged. With width = branch = 1 the beam is
exactly greedy. Past the deadline the best node of the beam is finished greedily, so a
complete program always comes back.

beam_solve() runs the beam on the reuse v5 configurations (reuse.ranked_configs: refined
(m, mode) and per-puzzle tables) with a larger mixed-radix budget, widening the beam 4× per
round until the time budget is spent or no beam was cut to its width any more.
"""

from __future__ import annotations

import time

from ..builder import IllegalStep
from ..puzzle import Puzzle
from ..submission import Program
from .hidden import mine_plan
from .mixed import MixedRadix
from .reuse import V5, _Build, _new_build, ranked_configs
from .table import TableSpec

WIDTH = 4  # start width of beam_solve
BRANCH = 4  # next targets tried per node
SEARCH_BUDGET = 20_000  # mixed-radix node expansions per value (the reuse solver uses mixed.BUDGET)
GROWTH = 4  # width factor between rounds


def _price(node: _Build) -> tuple[list[int], list[float]]:
    """Remaining targets (ascending) and their estimated costs in this node's registers."""
    K = node.known()
    Ks = sorted(K)
    ts = sorted(node.b.remaining)
    if node._jit:
        return ts, node.est_costs(ts, K, Ks)
    return ts, [node.est_cost(t, K, Ks) for t in ts]


def _finish(node: _Build) -> Program | None:
    try:
        return node.finish()
    except IllegalStep:
        return None


def beam_build(root: _Build, width: int, branch: int, deadline: float | None = None,
               stats: dict | None = None) -> Program | None:
    """Shortest complete program the beam finds from root (a set-up greedy _Build), or None.
    root is left untouched. `stats["cut"]` is set when some depth had more children than width."""
    if root.order != "greedy":
        raise ValueError("beam_build needs a greedy-order build (deadline fallback)")
    if not root.b.remaining:
        return root.b.program
    best: Program | None = None
    beam = [(0.0, root, _price(root))]
    while beam:
        children: dict[tuple, tuple] = {}
        for _, node, (ts, costs) in beam:
            if deadline is not None and time.monotonic() > deadline:
                prog = _finish(beam[0][1].fork())
                return prog if best is None or (prog is not None and len(prog) < len(best)) else best
            for _, t in sorted(zip(costs, ts))[:branch]:
                child = node.fork()
                try:
                    child.build_target(t)
                except IllegalStep:
                    continue
                n = len(child.b.program)
                if best is not None and n >= len(best):
                    continue
                if not child.b.remaining:
                    best = child.b.program
                    continue
                key = (n, frozenset(child.b.remaining), tuple(child.b.regs))
                if key in children:
                    continue
                price = _price(child)
                children[key] = (n + sum(price[1]), child, price)
        ranked = sorted(children.values(), key=lambda e: e[0])  # stable: ties keep expansion order
        if len(ranked) > width and stats is not None:
            stats["cut"] = True
        beam = ranked[:width]
    return best


def spec_to_json(spec: TableSpec) -> list:
    return [spec.m, spec.balanced, [list(e) for e in spec.extras]]


def spec_from_json(obj) -> TableSpec:
    m, balanced, extras = obj
    return TableSpec(int(m), bool(balanced), tuple(tuple(e) for e in extras))


def beam_solve(puzzle: Puzzle, seconds: float, width: int = WIDTH, branch: int = BRANCH,
               search_budget: int = SEARCH_BUDGET, configs: list[TableSpec] | None = None,
               max_width: int | None = None) -> tuple[Program | None, list[TableSpec]]:
    """Beam over the target order on every configuration, widths width, 4·width, … until
    `seconds` are spent, the width passes max_width, or no beam was cut any more.
    `configs` (from an earlier call) skips the configuration sweep. Returns (shortest program
    or None, configurations)."""
    deadline = time.monotonic() + seconds
    plan = mine_plan(puzzle)
    best: Program | None = None
    if configs is None:
        best, configs = ranked_configs(puzzle, plan)
    planners: dict[TableSpec, MixedRadix] = {}
    w = width
    while max_width is None or w <= max_width:
        stats = {"cut": False}
        for spec in configs:
            if time.monotonic() > deadline:
                return best, configs
            mixed = planners.get(spec)
            if mixed is None:
                mixed = planners[spec] = MixedRadix(spec.m, spec.balanced, puzzle.value_limit,
                                                    budget=search_budget, extras=spec.values)
            root = _new_build(puzzle, spec.m, spec.balanced, "greedy", V5, plan, mixed, True, spec)
            if root is None:
                continue
            try:
                prog = beam_build(root, w, branch, deadline, stats)
            except IllegalStep:
                prog = None
            if prog is not None and (best is None or len(prog) < len(best)):
                best = prog
        if not stats["cut"]:
            break  # every beam kept all its children: a wider beam finds nothing new
        w *= GROWTH
    return best, configs
