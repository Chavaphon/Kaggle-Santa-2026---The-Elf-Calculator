import random

import pytest

from elfcalc import Puzzle, run_program
from elfcalc.builder import IllegalStep, ProgramBuilder
from elfcalc.solvers import solve_baseline, solve_reuse
from test_baseline import random_puzzle


@pytest.mark.parametrize("orders", [("sorted",), ("greedy",), ("sorted", "greedy")])
@pytest.mark.parametrize("seed", range(5))
def test_reuse_always_valid(seed, orders):
    rng = random.Random(seed)
    for k in range(60):
        p = random_puzzle(rng, k)
        prog = solve_reuse(p, orders=orders)
        assert run_program(p, prog) == len(prog)


def test_reuse_tiny_limit():
    p = Puzzle("tiny", (3,), (1, 2, 5, 8), 9)
    prog = solve_reuse(p)
    assert run_program(p, prog) == len(prog)
    assert len(prog) <= 6


def test_reuse_beats_baseline_on_planted_relations():
    a = 987_654_321_123_457
    targets = (a - 300, a, a + 5, 7 * a + 2, 3 * a, 2 * a + a - 300)
    p = Puzzle("planted", (2, 5), tuple(sorted(set(targets))), 2**60)
    prog = solve_reuse(p)
    assert run_program(p, prog) == len(prog)
    assert len(prog) < len(solve_baseline(p)) - 20


def test_reuse_uses_division():
    # 6a is a starting value, so a = 6a / 6 is one instruction after the table.
    a = 123_456_789_012_345
    p = Puzzle("div", (6 * a,), (a,), 2**60)
    prog = solve_reuse(p)
    assert run_program(p, prog) == len(prog)
    assert prog[-1][0] == "/"
    assert len(prog) <= 8


def test_greedy_builds_cheap_target_first():
    # 7a = start + 1 is one instruction and then a = 7a / 7 another; ascending order builds the
    # small target a from scratch first.
    a = 123_456_789_012_345
    p = Puzzle("greedy", (7 * a - 1,), (a, 7 * a), 2**60)
    greedy = solve_reuse(p, orders=("greedy",))
    plain = solve_reuse(p, orders=("sorted",))
    both = solve_reuse(p)
    for prog in (greedy, plain, both):
        assert run_program(p, prog) == len(prog)
    assert len(greedy) < len(plain) - 5
    assert len(both) == min(len(greedy), len(plain))


def test_reuse_rejects_unknown_order():
    with pytest.raises(ValueError):
        solve_reuse(Puzzle("bad", (3,), (5,), 9), orders=("random",))


def test_builder_checkpoint_rollback():
    p = Puzzle("cp", (5,), (10, 25), 100)
    b = ProgramBuilder(p)
    b.emit("+", 0, 0, 1)  # 10
    cp = b.checkpoint()
    b.emit("*", 1, 0, 2)  # 50
    with pytest.raises(IllegalStep):
        b.emit("*", 2, 2, 3)  # 2500 > limit
    b.rollback(cp)
    assert b.program == [["+", 0, 0, 1]]
    assert b.regs[2] is None and b.regs[1] == 10
    assert b.remaining == {25}
