"""ProgramBuilder: emit instructions while tracking register values and covered targets.

Solvers should build programs through this class so that illegal steps fail fast at
construction time instead of at validation time.
"""

from __future__ import annotations

from .puzzle import Puzzle
from .submission import Program


class IllegalStep(ValueError):
    pass


class ProgramBuilder:
    def __init__(self, puzzle: Puzzle):
        self.puzzle = puzzle
        self.limit = puzzle.value_limit
        self.regs: list[int | None] = [None] * puzzle.registers
        for k, v in enumerate(puzzle.starting_values):
            self.regs[k] = v
        self.program: Program = []
        self.remaining: set[int] = set(puzzle.targets) - set(puzzle.starting_values)

    def __len__(self) -> int:
        return len(self.program)

    @property
    def done(self) -> bool:
        return not self.remaining

    def copy(self) -> "ProgramBuilder":
        """Independent copy (instructions are never mutated, so the program list is copied shallowly)."""
        new = object.__new__(ProgramBuilder)
        new.puzzle, new.limit = self.puzzle, self.limit
        new.regs, new.program, new.remaining = self.regs.copy(), self.program.copy(), self.remaining.copy()
        return new

    def checkpoint(self) -> tuple:
        """Snapshot to pass to rollback() if a multi-step construction hits an IllegalStep."""
        return len(self.program), self.regs.copy(), self.remaining.copy()

    def rollback(self, cp: tuple) -> None:
        n, regs, remaining = cp
        del self.program[n:]
        self.regs, self.remaining = regs.copy(), remaining.copy()

    def peek(self, op: str, i: int, j: int) -> int:
        """Value the instruction would produce, or raise IllegalStep."""
        a, b = self.regs[i], self.regs[j]
        if a is None or b is None:
            raise IllegalStep(f"undefined source r{i}={a} r{j}={b}")
        if op == "+":
            v = a + b
        elif op == "-":
            if a <= b:
                raise IllegalStep(f"{a} - {b} not positive")
            v = a - b
        elif op == "*":
            v = a * b
        elif op == "/":
            if a % b:
                raise IllegalStep(f"{a} / {b} not exact")
            v = a // b
        else:
            raise IllegalStep(f"bad op {op!r}")
        if v > self.limit:
            raise IllegalStep(f"{v} > value_limit {self.limit}")
        return v

    def emit(self, op: str, i: int, j: int, d: int) -> int:
        v = self.peek(op, i, j)
        self.regs[d] = v
        self.program.append([op, i, j, d])
        self.remaining.discard(v)
        return v
