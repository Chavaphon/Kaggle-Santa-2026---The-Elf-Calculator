"""Puzzle data model and CSV loading."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Puzzle:
    id: str
    starting_values: tuple[int, ...]
    targets: tuple[int, ...]
    value_limit: int
    registers: int = 48
    # Practice-only metadata (None for scored puzzles).
    family: str | None = None
    design_tier: str | None = None
    lower_bound: int | None = None
    extra: dict = field(default_factory=dict, compare=False, repr=False)

    @property
    def missing_targets(self) -> set[int]:
        """Targets not already present in the starting registers."""
        return set(self.targets) - set(self.starting_values)

    @classmethod
    def from_row(cls, row: dict) -> "Puzzle":
        lb = row.get("lower_bound")
        return cls(
            id=row["id"],
            starting_values=tuple(int(v) for v in json.loads(row["starting_values"])),
            targets=tuple(int(v) for v in json.loads(row["targets"])),
            value_limit=int(row["value_limit"]),
            registers=int(row.get("registers") or 48),
            family=row.get("family") or None,
            design_tier=row.get("design_tier") or None,
            lower_bound=int(lb) if lb not in (None, "") else None,
        )


def load_puzzles(path: str | Path) -> dict[str, Puzzle]:
    """Load puzzles.csv / practice_puzzles.csv into {id: Puzzle}, preserving file order."""
    with open(path, newline="", encoding="utf-8") as f:
        return {p.id: p for p in (Puzzle.from_row(r) for r in csv.DictReader(f))}
