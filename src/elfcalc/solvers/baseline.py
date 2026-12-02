"""Baseline solver: shared digit table + Horner evaluation in base B.

Layout (registers):
  r0 .. r(m-1)  digit table, r(k-1) = k        (r0 = 1 from x / x)
  r(m)          base B (balanced: B = 2m, digits in [-m, m]; plain: B = m + 1, digits in [0, m])
  r(m+1)        accumulator

Each target t is evaluated as ((d_n * B + d_{n-1}) * B + ...) using one multiply and at
most one add/sub per digit. The table costs ~m instructions once per puzzle, so the solver
tries every m (and both digit modes) and keeps the shortest program. If an intermediate would
exceed value_limit it falls back to double-and-add for that target (never exceeds t).

Sample submission: 1,490,379. This baseline is intentionally simple; it is a starting point.
"""

from __future__ import annotations

from ..builder import IllegalStep, ProgramBuilder
from ..puzzle import Puzzle
from ..submission import Program


def _digits(t: int, base: int, m: int, balanced: bool) -> list[int]:
    """Most-significant-first digits of t."""
    out = []
    while t:
        r = t % base
        if balanced and r > m:
            r -= base
        out.append(r)
        t = (t - r) // base
    return out[::-1]


def _double_and_add(b: ProgramBuilder, t: int, one: int, acc: int) -> None:
    cur = one
    for bit in bin(t)[3:]:
        b.emit("+", cur, cur, acc)
        cur = acc
        if bit == "1":
            b.emit("+", acc, one, acc)


def _horner(b: ProgramBuilder, t: int, m: int, base_reg: int, acc: int, balanced: bool) -> None:
    base = b.regs[base_reg]
    ds = _digits(t, base, m, balanced)
    lead = ds[0]
    # Prefix value lead*B: if lead == 1 it is already sitting in base_reg.
    cur = None
    for k, d in enumerate(ds[1:]):
        if k == 0 and lead == 1:
            cur = base_reg
        else:
            b.emit("*", cur if cur is not None else lead - 1, base_reg, acc)
            cur = acc
        if d > 0:
            b.emit("+", cur, d - 1, acc)
            cur = acc
        elif d < 0:
            b.emit("-", cur, -d - 1, acc)
            cur = acc


def _build(puzzle: Puzzle, m: int, balanced: bool) -> Program | None:
    nreg, limit = puzzle.registers, puzzle.value_limit
    base = 2 * m if balanced else m + 1
    if m + 2 > nreg or m > limit or base > limit or (balanced and m < 1):
        return None
    b = ProgramBuilder(puzzle)
    try:
        if b.regs[0] != 1:
            b.emit("/", 0, 0, 0)
        for k in range(2, m + 1):
            b.emit("+", k - 2, 0, k - 1)
        base_reg, acc = m, m + 1
        if balanced:
            b.emit("+", m - 1, m - 1, base_reg)
        else:
            b.emit("+", m - 1, 0, base_reg)
        for t in sorted(b.remaining):
            if t not in b.remaining:
                continue
            n0, acc0, rem0 = len(b.program), b.regs[acc], set(b.remaining)
            try:
                _horner(b, t, m, base_reg, acc, balanced)
            except IllegalStep:
                # Roll back partial work (only acc is written) and use the always-safe method.
                del b.program[n0:]
                b.regs[acc], b.remaining = acc0, rem0
                _double_and_add(b, t, 0, acc)
            b.remaining.discard(t)  # covered by the last write (or earlier)
    except IllegalStep:
        return None
    return b.program


def solve_baseline(puzzle: Puzzle, max_m: int | None = None) -> Program:
    """Return the shortest program over all table sizes m and both digit modes."""
    best: Program | None = None
    top = min(puzzle.registers - 2, max_m or puzzle.registers)
    for m in range(1, top + 1):
        for balanced in (True, False):
            prog = _build(puzzle, m, balanced)
            if prog is not None and (best is None or len(prog) < len(best)):
                best = prog
    if best is None:
        raise RuntimeError(f"{puzzle.id}: baseline found no program")
    return best
