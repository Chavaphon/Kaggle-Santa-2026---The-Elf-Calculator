"""Reuse solver v1: digit table + LRU register pool + cheapest-construction choice per target.

Layout (registers):
  starting values   keep their registers and join the pool
  digit table       1..m in the next free registers (a starting 1 is reused as digit 1)
  base B            next register (balanced: B = 2m, digits in [-m, m]; plain: B = m + 1)
  pool              every other register; holds starting values, targets and intermediates and
                    is recycled least-recently-used first once full

Every value sitting in a register is *known*. For each target t (ascending) the solver prices

  scratch    Horner(t) in base B                      cost = Horner instruction count
  delta      u ± R          u known, R = |t - u|      cost = 1 + cost(R)
  multiple   u * x ± R      u, x known, R small       cost = 1 + [R != 0] * (1 + cost(R))
  division   u / x          u, x known                cost = 1

where cost(R) is 0 if R is known, else its Horner count. A residual R that has to be built is
kept in the pool as an intermediate. Candidates are tried cheapest first; an IllegalStep (an
intermediate above value_limit) rolls back and tries the next; double-and-add is the always-legal
last resort.

Target order:
  sorted     ascending target value (v1)
  greedy     at each step build the remaining target with the lowest estimated cost given the
             current register contents (ties -> smaller target), so cheap targets become
             building blocks for later ones

Like the baseline, every table size m and both digit modes are tried, here also with every
target order, and the shortest program is kept.
"""

from __future__ import annotations

from collections import OrderedDict

from ..builder import IllegalStep, ProgramBuilder
from ..puzzle import Puzzle
from ..submission import Program
from .baseline import _digits

MIN_POOL = 4  # one construction protects up to 3 pool registers and needs one more to write
ORDERS = ("sorted", "greedy")


class _Build:
    def __init__(self, puzzle: Puzzle, m: int, balanced: bool, order: str = "sorted"):
        if order not in ORDERS:
            raise ValueError(f"unknown target order {order!r}")
        self.m, self.balanced, self.order = m, balanced, order
        self.B = 2 * m if balanced else m + 1
        self.b = ProgramBuilder(puzzle)
        self.lru: OrderedDict[int, None] = OrderedDict()  # pool registers, least recent first
        self._cost: dict[int, int] = {}

    # ------------------------------------------------------------ setup / registers

    def setup(self) -> None:
        b, m = self.b, self.m
        starts = list(self.b.puzzle.starting_values)
        free = iter(range(len(starts), len(b.regs)))
        if 1 in starts:
            one = starts.index(1)
        else:
            one = next(free)
            b.emit("/", 0, 0, one)
        self.digit = [None, one]  # digit[k] = register holding k
        for k in range(2, m + 1):
            r = next(free)
            b.emit("+", self.digit[k - 1], one, r)
            self.digit.append(r)
        self.base = next(free)
        b.emit("+", self.digit[m], self.digit[m] if self.balanced else one, self.base)
        pinned = set(self.digit[1:]) | {self.base}
        self.lru = OrderedDict.fromkeys(r for r in range(len(b.regs)) if r not in pinned)

    def known(self) -> dict[int, int]:
        """value -> register for every value currently in a register."""
        out: dict[int, int] = {}
        for r, v in enumerate(self.b.regs):
            if v is not None and v not in out:
                out[v] = r
        return out

    def alloc(self, protect=()) -> int:
        """Pool register to write: an empty one, else the least recently used unprotected one."""
        victim = None
        for r in self.lru:
            if r in protect:
                continue
            if self.b.regs[r] is None:
                victim = r
                break
            if victim is None:
                victim = r
        self.lru.move_to_end(victim)
        return victim

    def touch(self, *regs: int) -> None:
        for r in regs:
            if r in self.lru:
                self.lru.move_to_end(r)

    # ------------------------------------------------------------ from-scratch building

    def horner_cost(self, v: int) -> int:
        c = self._cost.get(v)
        if c is None:
            ds = _digits(v, self.B, self.m, self.balanced)
            c = 0 if len(ds) == 1 else len(ds) - 1 - (ds[0] == 1) + sum(1 for d in ds[1:] if d)
            self._cost[v] = c
        return c

    def horner(self, v: int, dest: int) -> None:
        b, base = self.b, self.base
        ds = _digits(v, self.B, self.m, self.balanced)
        cur = None
        for k, d in enumerate(ds[1:]):
            if k == 0 and ds[0] == 1:
                cur = base
            else:
                b.emit("*", cur if cur is not None else self.digit[ds[0]], base, dest)
                cur = dest
            if d > 0:
                b.emit("+", cur, self.digit[d], dest)
                cur = dest
            elif d < 0:
                b.emit("-", cur, self.digit[-d], dest)
                cur = dest

    def double_and_add(self, v: int, dest: int) -> None:
        one, cur = self.digit[1], self.digit[1]
        for bit in bin(v)[3:]:
            self.b.emit("+", cur, cur, dest)
            cur = dest
            if bit == "1":
                self.b.emit("+", dest, one, dest)

    # ------------------------------------------------------------ constructions

    def candidates(self, t: int, K: dict[int, int]) -> list[tuple]:
        cands = [(self.horner_cost(t), 0, ("scratch",))]
        tb = t.bit_length()
        for u in K:
            R = abs(t - u)
            if R in K:
                cands.append((1, 1, ("delta", u, R)))
            elif R.bit_length() < tb:
                cands.append((1 + self.horner_cost(R), 1, ("delta", u, R)))
            if 2 <= u <= t:  # u as multiplier x: t = v * u + R
                q = t // u
                for v in (q, q + 1):
                    if v >= 2 and v in K:
                        R = t - v * u
                        c = 1 if R == 0 else 2 + (0 if abs(R) in K else self.horner_cost(abs(R)))
                        cands.append((c, 2, ("mul", v, u, R)))
            elif u > t and u % t == 0 and u // t in K:
                cands.append((1, 3, ("div", u, u // t)))
        cands.sort(key=lambda c: (c[0], c[1]))
        return cands

    def operand(self, v: int, K: dict[int, int], protect: set[int]) -> int:
        """Register holding v, building v into a fresh pool register if it is not known."""
        r = K.get(v)
        if r is None:
            r = self.alloc(protect)
            self.horner(v, r)
        protect.add(r)
        return r

    def realize(self, t: int, cand: tuple, K: dict[int, int]) -> None:
        b, kind = self.b, cand[0]
        if kind == "scratch":
            self.horner(t, self.alloc())
            return
        if kind == "delta":
            _, u, R = cand
            ur = K[u]
            protect = {ur}
            rr = self.operand(R, K, protect)
            b.emit("+" if t > u else "-", ur, rr, self.alloc(protect))
            self.touch(ur, rr)
        elif kind == "mul":
            _, u, x, R = cand
            ur, xr = K[u], K[x]
            protect = {ur, xr}
            rr = self.operand(abs(R), K, protect) if R else None
            d = self.alloc(protect)
            b.emit("*", ur, xr, d)
            if R:
                b.emit("+" if R > 0 else "-", d, rr, d)
            self.touch(ur, xr, *([rr] if R else []))
        else:  # div
            _, u, x = cand
            ur, xr = K[u], K[x]
            b.emit("/", ur, xr, self.alloc({ur, xr}))
            self.touch(ur, xr)

    def est_cost(self, t: int, K: dict[int, int]) -> int:
        """Cheapest priced construction of t (what candidates() would try first)."""
        best = self.horner_cost(t)
        tb = t.bit_length()
        for u in K:
            if best <= 1:
                break
            R = abs(t - u)
            if R in K:
                best = 1
                break
            if R.bit_length() < tb:
                best = min(best, 1 + self.horner_cost(R))
            if 2 <= u <= t:
                q = t // u
                for v in (q, q + 1):
                    if v >= 2 and v in K:
                        R = t - v * u
                        c = 1 if R == 0 else 2 + (0 if abs(R) in K else self.horner_cost(abs(R)))
                        best = min(best, c)
            elif u > t and u % t == 0 and u // t in K:
                best = 1
        return best

    def build_target(self, t: int) -> None:
        b = self.b
        K = self.known()
        for _, _, cand in self.candidates(t, K):
            cp, lru = b.checkpoint(), list(self.lru)
            try:
                self.realize(t, cand, K)
                break
            except IllegalStep:
                b.rollback(cp)
                self.lru = OrderedDict.fromkeys(lru)
        else:
            self.double_and_add(t, self.alloc())
        if t in b.remaining:
            raise AssertionError(f"{b.puzzle.id}: construction did not produce {t}")

    def run(self) -> Program:
        b = self.b
        self.setup()
        if self.order == "sorted":
            for t in sorted(b.remaining):
                if t in b.remaining:
                    self.build_target(t)
        else:
            while b.remaining:
                K = self.known()
                self.build_target(min(b.remaining, key=lambda t: (self.est_cost(t, K), t)))
        return b.program


def _build(puzzle: Puzzle, m: int, balanced: bool, order: str = "sorted") -> Program | None:
    starts, limit = puzzle.starting_values, puzzle.value_limit
    base = 2 * m if balanced else m + 1
    table_regs = m - (1 in starts)
    if len(starts) + table_regs + 1 + MIN_POOL > puzzle.registers or base > limit:
        return None
    try:
        return _Build(puzzle, m, balanced, order).run()
    except IllegalStep:
        return None


def solve_reuse(puzzle: Puzzle, max_m: int | None = None, orders=ORDERS) -> Program:
    """Return the shortest reuse-aware program over all table sizes m, both digit modes and
    the given target orders ("sorted" alone reproduces reuse v1)."""
    best: Program | None = None
    top = min(puzzle.registers, max_m or puzzle.registers)
    for m in range(1, top + 1):
        for balanced in (True, False):
            for order in orders:
                prog = _build(puzzle, m, balanced, order)
                if prog is not None and (best is None or len(prog) < len(best)):
                    best = prog
    if best is None:
        raise RuntimeError(f"{puzzle.id}: reuse solver found no program")
    return best
