"""Reading and writing submission CSVs (columns: id, program)."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

Instruction = list  # ["op", i, j, d]
Program = list[Instruction]

# Program cells can be ~100 KiB; raise the csv module's default field limit.
csv.field_size_limit(min(sys.maxsize, 2**31 - 1))


def encode_program(program: Program) -> str:
    """Compact JSON, matching the format of sample_submission.csv."""
    return json.dumps([[op, int(i), int(j), int(d)] for op, i, j, d in program], separators=(",", ":"))


def read_submission(path: str | Path) -> dict[str, str]:
    """Return {id: raw JSON program cell}. Raises ValueError on a bad header or duplicate id."""
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if header != ["id", "program"]:
            raise ValueError(f"header must be exactly ['id', 'program'], got {header!r}")
        out: dict[str, str] = {}
        for lineno, row in enumerate(reader, start=2):
            if len(row) != 2:
                raise ValueError(f"line {lineno}: expected 2 columns, got {len(row)}")
            pid, cell = row
            if pid in out:
                raise ValueError(f"duplicate id {pid!r} on line {lineno}")
            out[pid] = cell
    return out


def write_submission(path: str | Path, programs: dict[str, Program | str]) -> None:
    """Write {id: program} (program as a list or an already-encoded JSON string)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "program"])
        for pid, prog in programs.items():
            w.writerow([pid, prog if isinstance(prog, str) else encode_program(prog)])
