"""Mixed-radix from-scratch encoding (issue #7): t = q·x ± r with a best-first search on q.

Fixed-base Horner always writes t = q·B + d. Mixed radix lets every step pick its own multiplier
x from the table registers (2..m and the base B) and a remainder r from the digits 1..m:

  t = q·x        (1 instruction)  when x divides t
  t = q·x ± r    (2 instructions) when t ≡ ±r (mod x)
  t = x ± r      (1 instruction)  when q = 1
  t = k ± r      (1 instruction)  when k is a table value

A weighted best-first search walks down from t over the quotients q (memoized: each q keeps its
cheapest cost from t) until it reaches a table value. The Horner chain is the starting incumbent,
so a plan is never longer than Horner. Every intermediate respects value_limit.

A plan is (q0, steps): start from table value q0, then for each step (x, sign, r) set
cur = cur·x + sign·r, where x == 1 means "no multiply" and r == 0 means "no add".

Multipliers and remainders are only the pinned table registers, so a plan depends on
(m, balanced, value_limit) alone and can be cached across builds and target orders.
"""

from __future__ import annotations

import heapq
import math

from ..builder import IllegalStep, ProgramBuilder
from ..puzzle import Puzzle
from ..submission import Program
from .baseline import _build as _horner_build
from .baseline import _digits, _double_and_add

Step = tuple[int, int, int]  # (x, sign, r)
Plan = tuple[int, tuple[Step, ...]]

BUDGET = 3000  # node expansions per value
WEIGHT = 2.0  # priority g + WEIGHT * h; plain A* (1.0) rarely beats Horner inside the budget


def plan_cost(plan: Plan) -> int:
    return sum((x != 1) + (r != 0) for x, _, r in plan[1])


def plan_value(plan: Plan) -> int:
    cur = plan[0]
    for x, s, r in plan[1]:
        cur = cur * x + s * r
    return cur


def plan_peak(plan: Plan) -> int:
    """Largest value the chain writes (the product before a subtraction can exceed the result)."""
    cur, peak = plan[0], 0
    for x, s, r in plan[1]:
        if x != 1:
            cur *= x
            peak = max(peak, cur)
        cur += s * r
        peak = max(peak, cur)
    return peak


class MixedRadix:
    """Mixed-radix planner over the digit table 1..m and base B (balanced: 2m, plain: m + 1)."""

    def __init__(self, m: int, balanced: bool, limit: int, budget: int = BUDGET, weight: float = WEIGHT):
        self.m, self.balanced, self.limit = m, balanced, limit
        self.B = 2 * m if balanced else m + 1
        self.budget, self.weight = budget, weight
        self.known = frozenset(range(1, m + 1)) | {self.B}
        self.mults = sorted(x for x in self.known if x >= 2)
        self.rems = frozenset(range(1, m + 1))
        self.kmax = max(self.known)
        self._lm = math.log2(max(m, 1))
        self._lx = math.log2(max(self.mults))
        self._plans: dict[int, Plan | None] = {}

    # ------------------------------------------------------------ Horner incumbent

    def horner_plan(self, v: int) -> Plan:
        ds = _digits(v, self.B, self.m, self.balanced)
        steps = [(self.B, (d > 0) - (d < 0), abs(d)) for d in ds[1:]]
        if ds[0] == 1 and steps:  # 1·B is B itself: start there and drop the multiply
            _, s, r = steps[0]
            steps[0] = (1, s, r)
            if r == 0:
                steps.pop(0)
            return self.B, tuple(steps)
        return ds[0], tuple(steps)

    # ------------------------------------------------------------ search

    def _h(self, q: int) -> float:
        return max(1.0, (math.log2(q) - self._lm) / self._lx)

    def _search(self, v: int) -> Plan | None:
        known, rems, limit = self.known, self.rems, self.limit
        if v in known:
            return v, ()
        inc = self.horner_plan(v)
        best_plan = inc if plan_peak(inc) <= limit else None
        UB = plan_cost(inc) if best_plan is not None else math.inf

        # came[q] = (parent, step): parent = q·x + s·r, cheapest g found so far
        g_of: dict[int, int] = {v: 0}
        came: dict[int, tuple[int, Step]] = {}

        def chain(q: int) -> list[Step]:
            steps = []
            while q != v:
                q, st = came[q]
                steps.append(st)
            return steps

        w, h = self.weight, self._h
        pq = [(w * h(v), 0, v)]
        n = 0
        while pq and n < self.budget:
            _, g, q = heapq.heappop(pq)
            if g > g_of[q] or g + 1 >= UB:
                continue
            n += 1
            if q <= self.kmax + self.m:  # q = k ± r with k a table value
                hit = next(((k, s, r) for r in rems for k, s in ((q - r, 1), (q + r, -1))
                            if k in known), None)
                if hit is not None:
                    k, s, r = hit
                    UB, best_plan = g + 1, (k, ((1, s, r),) + tuple(chain(q)))
                    continue  # nothing below q can beat g + 1
            for x in self.mults:
                if x > q:
                    break
                res = q % x
                if res == 0:
                    kids = ((q // x, 1, 0),)
                else:
                    kids = []
                    if res in rems:
                        kids.append(((q - res) // x, 1, res))
                    if x - res in rems and q + x - res <= limit:
                        kids.append(((q + x - res) // x, -1, x - res))
                for c, s, r in kids:
                    cost = 1 + (r != 0)
                    if c == 1:  # q = x ± r directly
                        ng = g + cost - 1
                        if ng < UB and r:
                            UB, best_plan = ng, (x, ((1, s, r),) + tuple(chain(q)))
                        continue
                    ng = g + cost
                    if c in known:
                        if ng < UB:
                            UB, best_plan = ng, (c, ((x, s, r),) + tuple(chain(q)))
                        continue
                    if ng + 1 >= UB or ng >= g_of.get(c, math.inf):
                        continue
                    g_of[c] = ng
                    came[c] = (q, (x, s, r))
                    heapq.heappush(pq, (ng + w * h(c), ng, c))
        return best_plan

    def plan(self, v: int) -> Plan | None:
        """Shortest chain found for v, or None if neither search nor Horner stays within the limit."""
        p = self._plans.get(v, False)
        if p is False:
            p = self._plans[v] = self._search(v)
        return p

    def cost(self, v: int) -> float:
        p = self.plan(v)
        return math.inf if p is None else plan_cost(p)


def emit_plan(b: ProgramBuilder, plan: Plan, reg_of, dest: int) -> None:
    """Emit plan into dest; reg_of maps each table value to its register. Raises IllegalStep."""
    q0, steps = plan
    cur = reg_of[q0]
    for x, s, r in steps:
        if x != 1:
            b.emit("*", cur, reg_of[x], dest)
            cur = dest
        if r:
            b.emit("+" if s > 0 else "-", cur, reg_of[r], dest)
            cur = dest


# ---------------------------------------------------------------- standalone solver


def _build(puzzle: Puzzle, m: int, balanced: bool, mr: MixedRadix) -> Program | None:
    """Baseline register layout (digits r0..r(m-1), base r(m), accumulator r(m+1)), every target
    built with its mixed-radix plan; double-and-add if the plan does not fit."""
    nreg, limit = puzzle.registers, puzzle.value_limit
    base = mr.B
    if m + 2 > nreg or m > limit or base > limit:
        return None
    b = ProgramBuilder(puzzle)
    try:
        if b.regs[0] != 1:
            b.emit("/", 0, 0, 0)
        for k in range(2, m + 1):
            b.emit("+", k - 2, 0, k - 1)
        base_reg, acc = m, m + 1
        b.emit("+", m - 1, m - 1 if balanced else 0, base_reg)
        reg_of = {k: k - 1 for k in range(1, m + 1)}
        reg_of[base] = base_reg
        for t in sorted(b.remaining):
            if t not in b.remaining:
                continue
            plan = mr.plan(t)
            cp = b.checkpoint()
            try:
                if plan is None:
                    raise IllegalStep("no plan within value_limit")
                emit_plan(b, plan, reg_of, acc)
            except IllegalStep:
                b.rollback(cp)
                _double_and_add(b, t, 0, acc)
            b.remaining.discard(t)
    except IllegalStep:
        return None
    return b.program


def solve_mixed(puzzle: Puzzle, max_m: int | None = None, refine: int = 4,
                budget: int = BUDGET, weight: float = WEIGHT) -> Program:
    """Rank every table size m and digit mode by its Horner program length (cheap), rebuild the
    best `refine` configurations with mixed-radix plans and keep the shortest program overall."""
    top = min(puzzle.registers - 2, max_m or puzzle.registers)
    ranked = []
    for m in range(1, top + 1):
        for balanced in (True, False):
            prog = _horner_build(puzzle, m, balanced)
            if prog is not None:
                ranked.append((len(prog), m, not balanced, prog))
    if not ranked:
        raise RuntimeError(f"{puzzle.id}: mixed solver found no program")
    ranked.sort(key=lambda e: e[:3])
    best = ranked[0][3]
    for _, m, plain, _ in ranked[:refine]:
        mr = MixedRadix(m, not plain, puzzle.value_limit, budget, weight)
        prog = _build(puzzle, m, not plain, mr)
        if prog is not None and len(prog) < len(best):
            best = prog
    return best
