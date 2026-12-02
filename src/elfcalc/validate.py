"""Exact local replay of the Elf Calculator rules (see the competition Data/Evaluation pages).

A program is valid only if every instruction is legal and every target appears in some
register at some point (including at the start). Score = number of instructions.
"""

from __future__ import annotations

import json

from .puzzle import Puzzle
from .submission import Program, read_submission

OPS = ("+", "-", "*", "/")
MAX_INSTRUCTIONS = 4096
MAX_CELL_BYTES = 131_072


class InvalidProgram(ValueError):
    def __init__(self, puzzle_id: str, step: int | None, msg: str):
        where = f"{puzzle_id}" + (f" step {step}" if step is not None else "")
        super().__init__(f"{where}: {msg}")
        self.puzzle_id, self.step, self.msg = puzzle_id, step, msg


def _is_int(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def parse_program(puzzle_id: str, cell: str) -> Program:
    if len(cell.encode("utf-8")) > MAX_CELL_BYTES:
        raise InvalidProgram(puzzle_id, None, f"program cell exceeds {MAX_CELL_BYTES} bytes")
    try:
        prog = json.loads(cell)
    except json.JSONDecodeError as e:
        raise InvalidProgram(puzzle_id, None, f"invalid JSON: {e}") from None
    if not isinstance(prog, list):
        raise InvalidProgram(puzzle_id, None, "program must be a JSON array")
    return prog


def run_program(puzzle: Puzzle, program: Program | str) -> int:
    """Replay `program` on `puzzle`. Returns the instruction count or raises InvalidProgram."""
    pid = puzzle.id
    if isinstance(program, str):
        program = parse_program(pid, program)
    if len(program) > MAX_INSTRUCTIONS:
        raise InvalidProgram(pid, None, f"{len(program)} instructions > {MAX_INSTRUCTIONS}")

    nreg, limit = puzzle.registers, puzzle.value_limit
    regs: list[int | None] = [None] * nreg
    if len(puzzle.starting_values) > nreg:
        raise InvalidProgram(pid, None, "more starting values than registers")
    for k, v in enumerate(puzzle.starting_values):
        regs[k] = v

    remaining = set(puzzle.targets) - set(puzzle.starting_values)

    for step, ins in enumerate(program):
        if not isinstance(ins, list) or len(ins) != 4:
            raise InvalidProgram(pid, step, f"instruction must be a 4-element array, got {ins!r}")
        op, i, j, d = ins
        if op not in OPS:
            raise InvalidProgram(pid, step, f"unknown operator {op!r}")
        for name, r in (("source", i), ("source", j), ("destination", d)):
            if not _is_int(r) or not 0 <= r < nreg:
                raise InvalidProgram(pid, step, f"{name} register {r!r} out of range 0..{nreg - 1}")
        a, b = regs[i], regs[j]
        if a is None or b is None:
            raise InvalidProgram(pid, step, f"undefined source register ({i}={a}, {j}={b})")
        if op == "+":
            v = a + b
        elif op == "-":
            if a <= b:
                raise InvalidProgram(pid, step, f"subtraction {a} - {b} is not positive")
            v = a - b
        elif op == "*":
            v = a * b
        else:
            if a % b:
                raise InvalidProgram(pid, step, f"division {a} / {b} is not exact")
            v = a // b
        if v > limit:
            raise InvalidProgram(pid, step, f"result {v} exceeds value_limit {limit}")
        regs[d] = v
        remaining.discard(v)

    if remaining:
        sample = sorted(remaining)[:5]
        raise InvalidProgram(pid, None, f"{len(remaining)} target(s) never produced, e.g. {sample}")
    return len(program)


def validate_submission(path, puzzles: dict[str, Puzzle], require_all: bool = True) -> dict[str, int]:
    """Validate a submission CSV against `puzzles`. Returns {id: length}; raises on any error.

    With require_all=True (the Kaggle setting) the ids must match the puzzle ids exactly.
    """
    cells = read_submission(path)
    unknown = set(cells) - set(puzzles)
    if unknown:
        raise ValueError(f"{len(unknown)} unknown id(s), e.g. {sorted(unknown)[:3]}")
    if require_all:
        missing = set(puzzles) - set(cells)
        if missing:
            raise ValueError(f"{len(missing)} missing id(s), e.g. {sorted(missing)[:3]}")
    return {pid: run_program(puzzles[pid], cell) for pid, cell in cells.items()}
