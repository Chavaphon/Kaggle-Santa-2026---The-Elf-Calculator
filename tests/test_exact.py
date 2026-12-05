import random

import pytest

from elfcalc import Puzzle, run_program
from elfcalc.solvers import solve_baseline, solve_exact

EXAMPLE = Puzzle(id="example_0001", starting_values=(3,), targets=(1, 2, 5, 8), value_limit=9)


def test_worked_example_is_four_instructions():
    prog = solve_exact(EXAMPLE)
    assert prog is not None
    assert run_program(EXAMPLE, prog) == 4


def test_targets_already_present():
    assert solve_exact(Puzzle("t", (3, 5), (5,), 100)) == []


def test_known_optimum():
    p = Puzzle("t", (2,), (1, 4), 10)  # 2/2 = 1, 2+2 = 4
    prog = solve_exact(p)
    assert run_program(p, prog) == 2


def test_upper_bound_excludes_longer_programs():
    assert solve_exact(EXAMPLE, upper=4) is None
    assert len(solve_exact(EXAMPLE, upper=5)) == 4


def test_unsolved_within_budget():
    p = Puzzle("big", (3, 7), (123_456_789_012, 987_654_321_098, 555_555_555_555), 10**12)
    assert solve_exact(p, budget=0.05) is None


def test_state_cap_gives_up():
    p = Puzzle("big", (3, 7), (123_456_789_012, 987_654_321_098), 10**12)
    assert solve_exact(p, max_states=500) is None


def _brute_force(p: Puzzle, max_depth: int) -> int | None:
    """Register-level iterative deepening (overwrites allowed): the shortest program length."""
    targets = set(p.targets)
    lim = p.value_limit

    def dfs(regs: list[int | None], seen: frozenset[int], left: int) -> bool:
        if targets <= seen:
            return True
        if left == 0:
            return False
        defined = [r for r in regs if r is not None]
        first_free = next((k for k, r in enumerate(regs) if r is None), None)
        dests = [k for k, r in enumerate(regs) if r is not None] + ([first_free] if first_free is not None else [])
        for a in defined:
            for b in defined:
                for v in (a + b, a * b, a - b if a > b else 0, a // b if a % b == 0 else 0):
                    if not 0 < v <= lim:
                        continue
                    for d in dests:
                        new = regs.copy()
                        new[d] = v
                        if dfs(new, seen | {v}, left - 1):
                            return True
        return False

    start = [None] * p.registers
    for k, v in enumerate(p.starting_values):
        start[k] = v
    for depth in range(max_depth + 1):
        if dfs(start, frozenset(p.starting_values), depth):
            return depth
    return None


@pytest.mark.parametrize("seed", range(40))
def test_matches_register_level_brute_force(seed):
    rng = random.Random(seed)
    limit = rng.randint(4, 10)
    starts = tuple(rng.randint(1, limit) for _ in range(rng.randint(1, 2)))
    targets = tuple(sorted({rng.randint(1, limit) for _ in range(rng.randint(1, 3))}))
    p = Puzzle(f"rand_{seed}", starts, targets, limit, registers=4)
    cap = p.registers - len(starts)
    expected = _brute_force(p, cap)
    prog = solve_exact(p)
    if expected is None:
        assert prog is None
    else:
        assert prog is not None and run_program(p, prog) == expected


@pytest.mark.parametrize("seed", range(20))
def test_never_longer_than_baseline(seed):
    rng = random.Random(seed)
    limit = rng.randint(6, 16)
    starts = tuple(rng.randint(1, limit) for _ in range(rng.randint(1, 3)))
    targets = tuple(sorted({rng.randint(1, limit) for _ in range(rng.randint(1, 4))}))
    p = Puzzle(f"tiny_{seed}", starts, targets, limit)
    prog = solve_exact(p)
    assert prog is not None
    assert run_program(p, prog) <= run_program(p, solve_baseline(p))
