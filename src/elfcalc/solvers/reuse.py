"""Reuse solver: digit table + LRU register pool + cheapest-construction choice per target.

Layout (registers):
  starting values   keep their registers and join the pool
  digit table       1..m in the next free registers (a starting 1 is reused as digit 1)
  base B            next register (balanced: B = 2m, digits in [-m, m]; plain: B = m + 1)
  pool              every other register; holds starting values, targets and intermediates and
                    is recycled least-recently-used first once full

Every value sitting in a register is *known*. ``c(x)`` is 0 if x is known, else its Horner count.
For each target t the solver prices

  scratch    Horner(t) in base B                      cost = Horner instruction count
  delta      u ± R          u known, R = |t - u|      cost = 1 + c(R)
  mul        u * x ± R      u, x known, R small       cost = 1 + [R != 0] * (1 + c(R))
  division   u / x          u, x known                cost = 1

and, with the v3 constructions (issue #6, ranked by the structure-mining notebook):

  scale      u * k ± R      u known, k built          cost = c(k) + mul cost
  sum        u ± v ± r      u, v known                cost = 1 + [r != 0] * (1 + c(r))
  two_step   (h ± w) ± r    h = one step from known values (u*k, u±v, u*v), mined per puzzle
                                                      cost = 2 + c(leaves) + tail
  hidden     h * k ± r      h a hidden shared factor of several targets (mined per puzzle); h is
                            built once and stays in the pool. Priced with build(h) split over
                            the group's remaining targets, so the target order sees the sharing.

A value that has to be built is kept in the pool as an intermediate. Candidates are tried
cheapest first; an IllegalStep (an intermediate above value_limit, or no pool register left)
rolls back and tries the next; double-and-add is the always-legal last resort.

Target order:
  sorted     ascending target value (v1)
  greedy     at each step build the remaining target with the lowest estimated cost given the
             current register contents (ties -> smaller target), so cheap targets become
             building blocks for later ones

Like the baseline, every table size m and both digit modes are tried, here also with every
target order, and the shortest program is kept. ``constructions=V2`` reproduces reuse v2,
``V3`` reuse v3.

v4 (``V4``, issue #7) adds "mixed": from-scratch builds use mixed-radix plans (solvers/mixed.py,
t = q·x ± r over the table registers) instead of fixed-base Horner. The search is too slow for
the whole sweep, so the `refine` best (m, mode) configurations of the Horner sweep are rebuilt
with it and the shortest program of both phases is kept. Mixed radix gains most with big tables
(more multipliers), so v4 also sweeps "wide" tables that overwrite the starting values and leave
as little as one pool register.

v5 (``V5``, issue #8) adds "tables": per-puzzle tables with extra values (solvers/table.py:
starting values kept in place, s·B, s², B·k, B²·k), pinned beside the digits. rank_tables()
prices candidates with a cheap planner around the refined configurations and the best `tables`
are built in full; the shortest program of all phases is kept, so v5 is never longer than v4.
"""

from __future__ import annotations

import copy
import heapq
from collections import OrderedDict

from .. import _jit
from ..analysis.structure import _nearest
from ..builder import IllegalStep, ProgramBuilder
from ..puzzle import Puzzle
from ..submission import Program
from .baseline import _digits
from .hidden import Plan, mine_plan
from .mixed import MixedRadix, emit_plan
from .table import TABLES, TableSpec, emit_extras, rank_tables, start_regs

MIN_POOL = 4  # one construction protects up to 3 pool registers and needs one more to write
WIDE_MIN_POOL = 1  # wide tables: constructions that run out of pool roll back; scratch needs one
ORDERS = ("sorted", "greedy")
V2 = frozenset({"delta", "mul", "div"})
V3 = V2 | {"scale", "sum", "two_step", "hidden"}
V4 = V3 | {"mixed"}
V5 = V4 | {"tables"}
REFINE = 4  # (m, mode) configurations rebuilt with mixed-radix scratch plans
INNER_OP = {"scale": "*", "product": "*", "sum": "+", "diff": "-"}  # two-step hidden value h


def _core_rows(rows):
    """(cost, priority, candidate) for the rows of _jit.core_candidates."""
    for cost, prio, a, b, c, d in rows.tolist():
        if prio == 1:
            yield cost, 1, ("delta", a, b)
        elif prio == 2:
            yield cost, 2, ("mul", a, b, c)
        elif prio == 3:
            yield cost, 3, ("div", a, b)
        else:
            yield cost, 4, ("sum", a, b, c, d)


class _Build:
    def __init__(self, puzzle: Puzzle, m: int, balanced: bool, order: str = "sorted",
                 constructions=V2, plan: Plan | None = None, mixed: MixedRadix | None = None,
                 overwrite_starts: bool = False, table: TableSpec | None = None):
        if order not in ORDERS:
            raise ValueError(f"unknown target order {order!r}")
        self.m, self.balanced, self.order = m, balanced, order
        self.overwrite_starts = overwrite_starts
        self.kinds = frozenset(constructions)
        self.plan = plan or Plan()
        self.mixed = mixed if "mixed" in self.kinds else None
        self.table = table or TableSpec(m, balanced)
        if (self.table.m, self.table.balanced) != (m, balanced):
            raise ValueError("table spec built for another (m, mode)")
        if self.mixed is not None and (self.mixed.m, self.mixed.balanced, self.mixed.extras) != (
                m, balanced, self.table.values):
            raise ValueError("mixed-radix planner built for another table")
        self.B = 2 * m if balanced else m + 1
        self.b = ProgramBuilder(puzzle)
        self.lru: OrderedDict[int, None] = OrderedDict()  # pool registers, least recent first
        self._cost: dict[int, int] = {}
        self._jit = _jit.usable(puzzle.value_limit)  # numba pricing kernel (issue #10)
        self._ks: tuple[list[int] | None, object] = (None, None)  # (Ks, Ks as int64 array)
        self._hc = _jit.hc_cache(m, balanced) if _jit.AVAILABLE else None  # horner_cost memo of the kernels
        self._memo: tuple[list[int] | None, dict] = (None, {})  # (Ks, {h: est_cost without hidden})

    def fork(self) -> "_Build":
        """Independent copy of the build state (program, registers, pool order) for beam search.
        Caches and planners are pure and stay shared; _ks/_memo are keyed by the Ks object."""
        new = copy.copy(self)
        new.b = self.b.copy()
        new.lru = OrderedDict(self.lru)
        return new

    # ------------------------------------------------------------ setup / registers

    def setup(self) -> None:
        b, m = self.b, self.m
        starts = list(self.b.puzzle.starting_values)
        one = starts.index(1) if 1 in starts else None
        kept = start_regs(b.puzzle, self.table)  # starting values that are table extras
        order = list(range(len(starts), len(b.regs)))
        if self.overwrite_starts:  # table too big to fit beside the starts: reuse their registers
            order += [r for r in reversed(range(len(starts))) if r != one and r not in kept.values()]
        free = iter(order)
        if one is None:
            one = next(free)
            b.emit("/", 0, 0, one)
        self.digit = [None, one]  # digit[k] = register holding k
        for k in range(2, m + 1):
            r = next(free)
            b.emit("+", self.digit[k - 1], one, r)
            self.digit.append(r)
        self.base = next(free)
        b.emit("+", self.digit[m], self.digit[m] if self.balanced else one, self.base)
        self.table_reg = {k: r for k, r in enumerate(self.digit) if k} | {self.B: self.base} | kept
        built = emit_extras(b, self.table, self.table_reg, free)
        pinned = set(self.digit[1:]) | {self.base} | set(kept.values()) | set(built)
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
        if victim is None:
            raise IllegalStep("no unprotected pool register left")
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

    def scratch_cost(self, v: int) -> float:
        """From-scratch cost: the mixed-radix plan when enabled, else Horner."""
        return self.horner_cost(v) if self.mixed is None else self.mixed.cost(v)

    def horner(self, v: int, dest: int) -> None:
        """Build v from scratch into dest (mixed-radix plan when enabled, else Horner)."""
        if self.mixed is not None:
            p = self.mixed.plan(v)
            if p is None:
                raise IllegalStep(f"no from-scratch plan for {v} within value_limit")
            emit_plan(self.b, p, self.table_reg, dest)
            return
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

    def c(self, x: int, K: dict[int, int]) -> int:
        """Instructions to have x in a register: 0 if known, else its Horner count."""
        return 0 if x in K else self.horner_cost(x)

    def tail(self, r: int, K: dict[int, int]) -> int:
        """Instructions for a final "± r" step (none when r == 0)."""
        return 0 if r == 0 else 1 + self.c(abs(r), K)

    def gen(self, t: int, K: dict[int, int], Ks: list[int], allow_hidden: bool = True):
        """Yield (cost, priority, candidate) for every priced construction of t."""
        scratch = self.scratch_cost(t)
        yield scratch, 0, ("scratch",)
        yield from self._gen_core(t, K, Ks, scratch)
        yield from self._gen_extra(t, K, Ks, scratch, allow_hidden)

    def _gen_core(self, t: int, K: dict[int, int], Ks: list[int], scratch: float):
        """delta / mul / div / sum constructions (priced in bulk by _jit.price_core)."""
        kinds, hc = self.kinds, self.horner_cost
        tb = t.bit_length()
        scale = "scale" in kinds
        for u in K:
            R = abs(t - u)
            if R in K:
                yield 1, 1, ("delta", u, R)
            elif R.bit_length() < tb:
                yield 1 + hc(R), 1, ("delta", u, R)
            if 2 <= u <= t:  # u as multiplier x: t = v * u + R
                q = t // u
                for v in (q, q + 1):
                    if v < 2:
                        continue
                    if v in K:
                        cv = 0
                    elif scale and hc(v) < scratch:  # v is built (scale chains, h * k)
                        cv = hc(v)
                    else:
                        continue
                    R = t - v * u
                    yield cv + (1 if R == 0 else 2 + self.c(abs(R), K)), 2, ("mul", v, u, R)
            elif u > t and u % t == 0 and u // t in K:
                yield 1, 3, ("div", u, u // t)
        if "sum" in kinds:  # t = u + v + r  or  u - v + r, u and v known
            for u in Ks:
                if u < t:
                    v, sign = _nearest(Ks, t - u), 1
                elif u > t:
                    v, sign = _nearest(Ks, u - t), -1
                    if v >= u:
                        continue
                else:
                    continue
                r = t - u - sign * v
                cost = 1 + self.tail(r, K)
                if cost < scratch:
                    yield cost, 4, ("sum", u, v, sign, r)

    def _gen_extra(self, t: int, K: dict[int, int], Ks: list[int], scratch: float,
                   allow_hidden: bool):
        """two_step / hidden constructions (mined per puzzle, few per target)."""
        kinds = self.kinds
        if "two_step" in kinds:  # t = h ± w + r  or  w - h + r, h one step from known values
            for w in self.plan.two_steps.get(t, ()):
                if w.u in K:
                    continue  # h is known: the sum construction covers it
                inner = w.inner
                cost = 2 + self.c(inner.u, K) + self.c(inner.v, K) + self.c(abs(w.v), K) + self.tail(w.r, K)
                if cost < scratch:
                    yield cost, 5, ("two", w)
        if allow_hidden and "hidden" in kinds:  # t = h * k + r, h hidden and shared
            remaining = self.b.remaining
            for h in self.plan.by_target.get(t, ()):
                if h in K:
                    continue  # h is known: the mul construction covers it
                members = self.plan.groups[h]
                n = sum(1 for m in members if m[0] in remaining)
                h_cost = None
                for tt, k, r in members:
                    if tt != t:
                        continue
                    if h_cost is None:
                        h_cost = self.est_cost(h, K, Ks, allow_hidden=False)
                    cost = h_cost / max(n, 1) + 1 + self.c(k, K) + self.tail(r, K)
                    if cost < scratch:
                        yield cost, 6, ("hidden", h, k, r)

    def candidates(self, t: int, K: dict[int, int], Ks: list[int] | None = None,
                   allow_hidden: bool = True) -> list[tuple]:
        return list(self.iter_candidates(t, K, Ks, allow_hidden))

    def iter_candidates(self, t: int, K: dict[int, int], Ks: list[int] | None = None,
                        allow_hidden: bool = True):
        """Priced constructions of t, cheapest first (stable by (cost, priority) in gen order).
        With the numba kernel the delta/mul/div/sum part comes presorted and is turned into
        tuples lazily: build_value usually stops at the first or second."""
        if Ks is None:
            Ks = sorted(K)
        key = lambda c: (c[0], c[1])  # noqa: E731
        if not self._jit:
            return iter(sorted(self.gen(t, K, Ks, allow_hidden), key=key))
        np = _jit.np
        if self._ks[0] is not Ks:
            self._ks = (Ks, np.array(Ks, dtype=np.int64))
        scratch = self.scratch_cost(t)
        rows = _jit.core_candidates(t, scratch, np.array(list(K), dtype=np.int64), self._ks[1],
                                    self.B, self.m, self.balanced,
                                    "scale" in self.kinds, "sum" in self.kinds, self._hc)
        extra = sorted(self._gen_extra(t, K, Ks, scratch, allow_hidden), key=key)
        # Priorities differ between the three groups (scratch 0, core 1-4, extra 5-6), so no
        # two groups tie on the key and merging them equals the stable sort of gen().
        return heapq.merge([(scratch, 0, ("scratch",))], _core_rows(rows), extra, key=key)

    def operands(self, vals, K: dict[int, int]) -> tuple[list[int], set[int]]:
        """Registers holding vals, building unknown ones from scratch into fresh pool registers.
        Every known operand is protected before anything is written, so no build evicts one."""
        protect = {K[v] for v in vals if v in K}
        built: dict[int, int] = {}
        regs = []
        for v in vals:
            r = K.get(v, built.get(v))
            if r is None:
                r = self.alloc(protect)
                self.horner(v, r)
                protect.add(r)
                built[v] = r
            regs.append(r)
        return regs, protect

    def realize(self, t: int, cand: tuple, K: dict[int, int]) -> None:
        b, kind = self.b, cand[0]
        if kind == "scratch":
            self.horner(t, self.alloc())
        elif kind == "delta":
            _, u, R = cand
            (ur, rr), protect = self.operands((u, R), K)
            b.emit("+" if t > u else "-", ur, rr, self.alloc(protect))
            self.touch(ur, rr)
        elif kind == "mul":  # t = u * x + R
            _, u, x, R = cand
            regs, protect = self.operands((u, x) + ((abs(R),) if R else ()), K)
            d = self.alloc(protect)
            b.emit("*", regs[0], regs[1], d)
            if R:
                b.emit("+" if R > 0 else "-", d, regs[2], d)
            self.touch(*regs)
        elif kind == "div":
            _, u, x = cand
            ur, xr = K[u], K[x]
            b.emit("/", ur, xr, self.alloc({ur, xr}))
            self.touch(ur, xr)
        elif kind == "sum":  # t = u + sign * v + r
            _, u, v, sign, r = cand
            regs, protect = self.operands((u, v) + ((abs(r),) if r else ()), K)
            d = self.alloc(protect)
            b.emit("+" if sign > 0 else "-", regs[0], regs[1], d)
            if r:
                b.emit("+" if r > 0 else "-", d, regs[2], d)
            self.touch(*regs)
        elif kind == "two":
            w = cand[1]
            inner, r = w.inner, w.r
            regs, protect = self.operands((inner.u, inner.v, abs(w.v)) + ((abs(r),) if r else ()), K)
            hr = self.alloc(protect)
            b.emit(INNER_OP[inner.kind], regs[0], regs[1], hr)
            protect.add(hr)
            d = self.alloc(protect)
            if w.kind == "two_step":  # t = h + sv + r
                b.emit("+" if w.v > 0 else "-", hr, regs[2], d)
            else:  # two_step_neg: t = w - h + r
                b.emit("-", regs[2], hr, d)
            if r:
                b.emit("+" if r > 0 else "-", d, regs[3], d)
            self.touch(hr, *regs)
        elif kind == "hidden":  # build h once (it stays in the pool), then t = h * k + r
            _, h, k, r = cand
            self.build_value(h, allow_hidden=False)
            self.realize(t, ("mul", k, h, r), self.known())
        else:
            raise ValueError(f"unknown construction {kind!r}")

    def est_cost(self, t: int, K: dict[int, int], Ks: list[int] | None = None,
                 allow_hidden: bool = True) -> float:
        """Cheapest priced construction of t (what candidates() would try first)."""
        if Ks is None:
            Ks = sorted(K)
        if self._jit:
            if allow_hidden:
                return self.est_costs([t], K, Ks, True)[0]
            # Without hidden constructions the cost depends on the known values alone, and
            # every member of a hidden group asks for the same h: memo per Ks (same K).
            if self._memo[0] is not Ks:
                self._memo = (Ks, {})
            c = self._memo[1].get(t)
            if c is None:
                c = self._memo[1][t] = self.est_costs([t], K, Ks, False)[0]
            return c
        best = float("inf")
        for c, _, _ in self.gen(t, K, Ks, allow_hidden):
            if c < best:
                best = c
                if best <= 1:
                    break
        return best

    def est_costs(self, ts: list[int], K: dict[int, int], Ks: list[int],
                  allow_hidden: bool = True) -> list[float]:
        """est_cost for every t in ts, with the numba kernel for the scratch/delta/mul/div/sum
        part (one call) and Python for two_step/hidden. Same values as est_cost."""
        np = _jit.np
        if self._ks[0] is not Ks:
            self._ks = (Ks, np.array(Ks, dtype=np.int64))
        scratch = [self.scratch_cost(t) for t in ts]
        core = _jit.price_core(np.array(ts, dtype=np.int64), np.array(scratch, dtype=np.float64),
                               self._ks[1], self.B, self.m, self.balanced,
                               "scale" in self.kinds, "sum" in self.kinds, self._hc).tolist()
        two, hidden = self.plan.two_steps, self.plan.by_target
        for i, t in enumerate(ts):
            if t in two or (allow_hidden and t in hidden):
                for c, _, _ in self._gen_extra(t, K, Ks, scratch[i], allow_hidden):
                    if c < core[i]:
                        core[i] = c
        return core

    def build_value(self, v: int, allow_hidden: bool = True) -> None:
        """Put v in a register: cheapest legal candidate, double-and-add as the last resort."""
        b = self.b
        K = self.known()
        for _, _, cand in self.iter_candidates(v, K, allow_hidden=allow_hidden):
            cp, lru = b.checkpoint(), list(self.lru)
            try:
                self.realize(v, cand, K)
                return
            except IllegalStep:
                b.rollback(cp)
                self.lru = OrderedDict.fromkeys(lru)
        self.double_and_add(v, self.alloc())

    def build_target(self, t: int) -> None:
        self.build_value(t)
        if t in self.b.remaining:
            raise AssertionError(f"{self.b.puzzle.id}: construction did not produce {t}")

    def run(self) -> Program:
        self.setup()
        return self.finish()

    def finish(self) -> Program:
        """Build every remaining target in this build's order (after setup())."""
        b = self.b
        if self.order == "sorted":
            for t in sorted(b.remaining):
                if t in b.remaining:
                    self.build_target(t)
        else:
            while b.remaining:
                K = self.known()
                Ks = sorted(K)
                if self._jit:  # one kernel call prices every remaining target
                    ts = list(b.remaining)
                    self.build_target(min(zip(self.est_costs(ts, K, Ks), ts))[1])
                else:
                    self.build_target(min(b.remaining, key=lambda t: (self.est_cost(t, K, Ks), t)))
        return b.program


def _new_build(puzzle: Puzzle, m: int, balanced: bool, order: str = "sorted", constructions=V2,
               plan: Plan | None = None, mixed: MixedRadix | None = None,
               wide: bool = False, table: TableSpec | None = None) -> _Build | None:
    """A _Build with its table set up, or None if the layout does not fit. With `wide`, a table
    too big to fit beside the starting values overwrites their registers and may leave as little
    as WIDE_MIN_POOL pool registers (the standalone mixed layout does the same); smaller tables
    keep the starting values. `table` adds per-puzzle extras (issue #8): kept starting values
    and built values, all pinned."""
    starts, limit = puzzle.starting_values, puzzle.value_limit
    table = table or TableSpec(m, balanced)
    base = 2 * m if balanced else m + 1
    table_regs = m - (1 in starts) + table.built  # registers written by the table setup
    overwrite = len(starts) + table_regs + 1 + MIN_POOL > puzzle.registers
    pinned = table_regs + 1 + len(table.members)  # kept starts can never be overwritten
    if base > limit or (overwrite and (not wide or pinned + WIDE_MIN_POOL > puzzle.registers)):
        return None
    if "mixed" in constructions and mixed is None:
        mixed = MixedRadix(m, balanced, limit, extras=table.values)
    build = _Build(puzzle, m, balanced, order, constructions, plan, mixed, overwrite, table)
    try:
        build.setup()
    except IllegalStep:
        return None
    return build


def _build(puzzle: Puzzle, m: int, balanced: bool, order: str = "sorted", constructions=V2,
           plan: Plan | None = None, mixed: MixedRadix | None = None,
           wide: bool = False, table: TableSpec | None = None) -> Program | None:
    """One build (see _new_build for the layout), or None if it does not fit."""
    build = _new_build(puzzle, m, balanced, order, constructions, plan, mixed, wide, table)
    if build is None:
        return None
    try:
        return build.finish()
    except IllegalStep:
        return None


def _check_kinds(constructions) -> frozenset:
    kinds = frozenset(constructions)
    if not kinds <= V5 or not V2 <= kinds or ("tables" in kinds and "mixed" not in kinds):
        raise ValueError(f"constructions must include {sorted(V2)} and be within {sorted(V5)}"
                         " (tables needs mixed)")
    return kinds


def ranked_configs(puzzle: Puzzle, plan: Plan | None = None, constructions=V5, orders=ORDERS,
                   refine: int = REFINE, tables: int = TABLES, max_m: int | None = None
                   ) -> tuple[Program | None, list[TableSpec]]:
    """The Horner sweep of solve_reuse over every table size m, digit mode and order (mixed-radix
    and per-puzzle tables off), and the configurations worth rebuilding with mixed radix: the
    `refine` best (m, mode) as plain tables, then (with "tables") the `tables` best per-puzzle
    tables of rank_tables. Returns (shortest sweep program or None, configurations in that order)."""
    kinds = _check_kinds(constructions)
    wide = "mixed" in kinds  # v4 also sweeps tables that overwrite the starting values
    best: Program | None = None
    per_config: dict[tuple[int, bool], int] = {}
    top = min(puzzle.registers, max_m or puzzle.registers)
    for m in range(1, top + 1):
        for balanced in (True, False):
            for order in orders:
                prog = _build(puzzle, m, balanced, order, kinds - {"mixed", "tables"}, plan, wide=wide)
                if prog is None:
                    continue
                key = (m, balanced)
                per_config[key] = min(per_config.get(key, len(prog)), len(prog))
                if best is None or len(prog) < len(best):
                    best = prog
    configs: list[TableSpec] = []
    if "mixed" in kinds:
        ranked = sorted(per_config, key=lambda k: (per_config[k], k[0], not k[1]))
        configs += [TableSpec(m, balanced) for m, balanced in ranked[:refine]]
        if "tables" in kinds and per_config:
            top_m = [m for m, _ in ranked[:refine]]
            configs += rank_tables(puzzle, top_m, ranked[0][1], reserve=MIN_POOL, top=tables, max_m=top)
    return best, configs


def solve_reuse(puzzle: Puzzle, max_m: int | None = None, orders=ORDERS, constructions=V5,
                refine: int = REFINE, tables: int = TABLES) -> Program:
    """Return the shortest reuse-aware program over all table sizes m, both digit modes and
    the given target orders. ``constructions=V3`` reproduces reuse v3, ``V2`` reuse v2
    ("sorted" alone: v1).

    With "mixed" the sweep runs twice: first with Horner scratch builds, then the `refine` best (m, mode) configurations are rebuilt with
    mixed-radix scratch plans. The shortest program of both phases is kept. Both phases also
    sweep tables too big to sit beside the starting values (they overwrite them, see _build).

    With "tables" (v5, issue #8) the `tables` best per-puzzle tables with extras
    (table.rank_tables, ranked around the refined configurations) are built as well."""
    kinds = _check_kinds(constructions)
    plan = mine_plan(puzzle) if kinds & {"two_step", "hidden"} else None
    best, configs = ranked_configs(puzzle, plan, kinds, orders, refine, tables, max_m)
    wide = "mixed" in kinds  # v4 also sweeps tables that overwrite the starting values
    for spec in configs:
        mixed = spec.planner(puzzle.value_limit)  # shared by both orders
        for order in orders:
            prog = _build(puzzle, spec.m, spec.balanced, order, kinds, plan, mixed, wide, spec)
            if prog is not None and (best is None or len(prog) < len(best)):
                best = prog
    if best is None:
        raise RuntimeError(f"{puzzle.id}: reuse solver found no program")
    return best
