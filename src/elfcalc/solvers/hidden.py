"""Per-puzzle detection of hidden intermediates for the reuse solver (issue #6).

Run once per puzzle, before the table-size / digit-mode / order sweep. It mines, over the
starting values and all targets (as ``analysis.structure`` does):

  groups      hidden values h (never a target or starting value) with t = h*k + r for several
              targets: shifted shared factors (|r| <= A, k <= KMAX) and exact gcd factors
              (r = 0, any k). Building h once pays for every member.
  two_steps   per target, the best few witnesses t = h +- w + r / w - h + r where h is one exact
              step (u*k, u+v, u-v, u*v) from other known values.

Witnesses use future targets too; the solver only uses one when all its operands are in
registers at that point.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

from ..analysis.structure import Params, Witness, find_two_steps, hidden_candidates, hidden_factors
from ..puzzle import Puzzle

TWO_STEP_TOP = 4  # witnesses kept per target


@dataclass
class Plan:
    groups: dict[int, list[tuple[int, int, int]]] = field(default_factory=dict)  # h -> [(t, k, r)]
    by_target: dict[int, list[int]] = field(default_factory=dict)  # t -> [h]
    two_steps: dict[int, list[Witness]] = field(default_factory=dict)  # t -> witnesses


def mine_plan(puzzle: Puzzle, p: Params = Params()) -> Plan:
    known = sorted(set(puzzle.starting_values) | set(puzzle.targets))
    known_set = set(known)
    missing = sorted(puzzle.missing_targets)

    groups: dict[int, set] = defaultdict(set)
    for A, gmin, kmax in ((p.A, p.GMIN, p.KMAX), (0, p.FGMIN, 1 << 64)):
        for h, members in hidden_factors(missing, A, gmin, kmax).items():
            if h not in known_set:
                groups[h].update(members)
    by_target: dict[int, list[int]] = defaultdict(list)
    for h, members in groups.items():
        for t, _, _ in members:
            by_target[t].append(h)

    two_steps: dict[int, list[Witness]] = {}
    if missing:
        hs, hmap = hidden_candidates(known, min(puzzle.value_limit, 2 * known[-1] + p.R), p)
        for t in missing:
            ws = find_two_steps(t, [v for v in known if v != t], hs, hmap, p, TWO_STEP_TOP)
            if ws:
                two_steps[t] = ws

    return Plan({h: sorted(m) for h, m in groups.items()}, dict(by_target), two_steps)
