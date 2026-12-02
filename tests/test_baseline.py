import random

import pytest

from elfcalc import Puzzle, run_program
from elfcalc.solvers import solve_baseline


def random_puzzle(rng: random.Random, k: int) -> Puzzle:
    bits = rng.choice([3, 10, 30, 50, 59])
    limit = rng.randint(2 ** bits, 2 ** (bits + 1))
    if rng.random() < 0.3:
        limit = rng.randint(2, 40)  # tight limits exercise the fallbacks
    starts = tuple(rng.randint(1, min(limit, 2000)) for _ in range(rng.randint(1, 8)))
    targets = tuple(sorted({rng.randint(1, limit) for _ in range(rng.randint(1, 32))}))
    return Puzzle(f"rand_{k}", starts, targets, limit)


@pytest.mark.parametrize("seed", range(5))
def test_baseline_always_valid(seed):
    rng = random.Random(seed)
    for k in range(60):
        p = random_puzzle(rng, k)
        prog = solve_baseline(p)
        assert run_program(p, prog) == len(prog)


def test_baseline_tiny_limit():
    p = Puzzle("tiny", (3,), (1, 2, 5, 8), 9)
    prog = solve_baseline(p)
    assert run_program(p, prog) == len(prog)
    assert len(prog) <= 6
