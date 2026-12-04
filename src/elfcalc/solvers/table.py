"""Per-puzzle table selection (issue #8): extra table values for mixed-radix plans.

The fixed table is the digits 1..m and the base B. Mixed radix (solvers/mixed.py) gains most
from more *large* multipliers: every step t = q·x ± r writes log2(x) bits, and with more
multipliers to choose from, more steps find an x that divides q or leaves a remainder in 1..m.
Practice experiments (sum of target plan costs, no reuse, m = 32): adding the starting values
and their products with B and themselves, or B·k for the top digits k, cuts the cost by ~15%.

A TableSpec is the digit table plus `extras`, each a one-instruction recipe (value, op, a, b)
from values already in the table, or (s, None, None, None) for a starting value s kept in its
register. Every extra is pinned in a register for the whole program and used by the planner
as a multiplier and as the start of a chain (k ± r).

Candidate extras, per (m, mode):
  S    starting values above m (free: they already sit in registers)
  SB   s·B for every starting value s
  S2   s² for every starting value s
  B2   B²
  BK   B·k for k = m, m-1, ..., 2, then B²·k

rank_tables() prices candidate tables with a cheap planner (low search budget) by setup cost
plus the sum of the target plan costs, in two stages: first the table size m (family BK at a
few m), then every family at the best m. The best few are rebuilt in full by the solvers.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from ..builder import ProgramBuilder
from ..puzzle import Puzzle
from .mixed import MixedRadix

Extra = tuple[int, str | None, int | None, int | None]  # (value, op, a, b); op None: kept start

PROXY_BUDGET = 300  # planner budget used to rank tables (full builds use mixed.BUDGET)
TABLES = 3  # ranked tables rebuilt in full
M_GRID = (12, 16, 20, 24, 28, 32, 36)
TOP_M = 2  # table sizes that get every family in stage 2


@dataclass(frozen=True)
class TableSpec:
    m: int
    balanced: bool
    extras: tuple[Extra, ...] = ()

    @property
    def B(self) -> int:
        return 2 * self.m if self.balanced else self.m + 1

    @property
    def values(self) -> frozenset[int]:
        return frozenset(e[0] for e in self.extras)

    @property
    def members(self) -> tuple[int, ...]:
        """Starting values kept in their registers as table values."""
        return tuple(e[0] for e in self.extras if e[1] is None)

    @property
    def built(self) -> int:
        """Instructions (and registers) the built extras cost."""
        return sum(1 for e in self.extras if e[1] is not None)

    def planner(self, limit: int, budget: int | None = None) -> MixedRadix:
        kw = {} if budget is None else {"budget": budget}
        return MixedRadix(self.m, self.balanced, limit, extras=self.values, **kw)


def make_spec(puzzle: Puzzle, m: int, balanced: bool, items, cap: int) -> TableSpec:
    """Table with the candidate extras `items` in order, at most `cap` of them. Skips values
    above value_limit, values already in the table, starting values at most m, and recipes
    whose operands are not in the table yet. A built value that is a starting value is kept
    from its register instead (free)."""
    B = 2 * m if balanced else m + 1
    starts = set(puzzle.starting_values)
    have = set(range(1, m + 1)) | {B}
    extras: list[Extra] = []
    for value, op, a, b in items:
        if len(extras) >= cap:
            break
        if value in have or value > puzzle.value_limit or value < 2:
            continue
        if value in starts:
            extras.append((value, None, None, None))
        elif op is None or a not in have or b not in have:
            continue
        else:
            extras.append((value, op, a, b))
        have.add(value)
    return TableSpec(m, balanced, tuple(extras))


def families(puzzle: Puzzle, m: int, balanced: bool) -> dict[str, list[Extra]]:
    B = 2 * m if balanced else m + 1
    S = sorted({s for s in puzzle.starting_values if s > 1})
    bk = [(B * k, "*", B, k) for k in range(m, 1, -1)] + [(B * B, "*", B, B)]
    bk += [(B * B * k, "*", B * B, k) for k in range(m, 1, -1)]
    return {
        "S": [(s, None, None, None) for s in S],
        "SB": [(s * B, "*", s, B) for s in S],
        "S2": [(s * s, "*", s, s) for s in S],
        "B2": [(B * B, "*", B, B)],
        "BK": bk,
    }


def candidate_tables(puzzle: Puzzle, m: int, balanced: bool, cap: int) -> list[TableSpec]:
    """Distinct non-empty candidate tables at (m, mode) with at most `cap` extras."""
    f = families(puzzle, m, balanced)
    combos = [
        f["BK"],
        f["S"],
        f["S"] + f["SB"] + f["S2"],
        f["S"] + f["SB"] + f["S2"] + f["B2"],
        f["S"] + f["BK"],
    ]
    out: dict[tuple, TableSpec] = {}
    for items in combos:
        for c in (cap, cap // 2):
            spec = make_spec(puzzle, m, balanced, items, c)
            if spec.extras:
                out.setdefault(spec.extras, spec)
    return list(out.values())


def max_extras(puzzle: Puzzle, m: int, reserve: int) -> int:
    """Registers left for extras beside the digits (1 shared with a starting 1), the base and
    `reserve` working registers (non-member starting values may be overwritten)."""
    return puzzle.registers - (m - (1 in puzzle.starting_values)) - 1 - reserve


def setup_cost(puzzle: Puzzle, spec: TableSpec) -> int:
    return (spec.m - 1) + (1 not in puzzle.starting_values) + 1 + spec.built


def proxy_cost(puzzle: Puzzle, spec: TableSpec, budget: int = PROXY_BUDGET) -> float:
    """Setup plus the sum of the target plan costs (no reuse) at a low search budget."""
    mr = spec.planner(puzzle.value_limit, budget)
    total = setup_cost(puzzle, spec)
    for t in puzzle.missing_targets:
        total += mr.cost(t)
        if math.isinf(total):
            break
    return total


def rank_tables(puzzle: Puzzle, ms, balanced: bool, reserve: int, top: int = TABLES,
                budget: int = PROXY_BUDGET, max_m: int | None = None) -> list[TableSpec]:
    """The `top` cheapest candidate tables by proxy_cost. Stage 1 picks the TOP_M best table
    sizes from M_GRID ∪ ms (up to max_m) with family BK; stage 2 prices every family at those
    sizes. `reserve` registers stay free of the table (accumulator / reuse pool)."""
    if top <= 0:
        return []
    limit = puzzle.value_limit
    scored: dict[TableSpec, float] = {}

    def price(spec: TableSpec) -> float:
        if spec not in scored:
            scored[spec] = proxy_cost(puzzle, spec, budget)
        return scored[spec]

    by_m = []
    for m in sorted(set(M_GRID) | set(ms)):
        cap = max_extras(puzzle, m, reserve)
        if (max_m is not None and m > max_m) or cap < 1 or (2 * m if balanced else m + 1) > limit:
            continue
        spec = make_spec(puzzle, m, balanced, families(puzzle, m, balanced)["BK"], cap)
        if spec.extras:
            by_m.append((price(spec), m))
    by_m.sort()
    for _, m in by_m[:TOP_M]:
        for spec in candidate_tables(puzzle, m, balanced, max_extras(puzzle, m, reserve)):
            price(spec)
    ranked = sorted((e for e in scored.items() if not math.isinf(e[1])),
                    key=lambda e: (e[1], e[0].m, len(e[0].extras), e[0].extras))
    return [spec for spec, _ in ranked[:top]]


def emit_extras(b: ProgramBuilder, spec: TableSpec, reg_of: dict[int, int], free) -> list[int]:
    """Emit the built extras into registers from `free` (an iterator) and map every extra in
    reg_of. Kept starting values must already be in reg_of. Returns the registers written."""
    used = []
    for value, op, a, bb in spec.extras:
        if op is None:
            if value not in reg_of:
                raise ValueError(f"kept start {value} has no register")
            continue
        r = next(free)
        b.emit(op, reg_of[a], reg_of[bb], r)
        reg_of[value] = r
        used.append(r)
    return used


def start_regs(puzzle: Puzzle, spec: TableSpec) -> dict[int, int]:
    """value -> register for the starting values the table keeps (first register holding it)."""
    out: dict[int, int] = {}
    members = set(spec.members)
    for r, v in enumerate(puzzle.starting_values):
        if v in members and v not in out:
            out[v] = r
    return out
