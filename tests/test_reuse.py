import random

import pytest

from elfcalc import Puzzle, run_program
from elfcalc.builder import IllegalStep, ProgramBuilder
from elfcalc.solvers import solve_baseline, solve_reuse
from elfcalc.solvers.reuse import V3
from test_baseline import random_puzzle


@pytest.mark.parametrize("orders", [("sorted",), ("greedy",), ("sorted", "greedy")])
@pytest.mark.parametrize("seed", range(5))
def test_reuse_always_valid(seed, orders):
    rng = random.Random(seed)
    for k in range(60):
        p = random_puzzle(rng, k)
        prog = solve_reuse(p, max_m=10, orders=orders, constructions=V3)  # v4: test_mixed.py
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


# ---------------------------------------------------------------- v3: hidden intermediates

from elfcalc.solvers.hidden import mine_plan  # noqa: E402
from elfcalc.solvers.reuse import MIN_POOL, ORDERS, V2, _build  # noqa: E402


def random_structured_puzzle(rng: random.Random, k: int) -> Puzzle:
    """Targets planted around a hidden value h (h*k + r, anchor h + a) plus sums and two-steps."""
    bits = rng.choice([20, 40, 59])
    limit = rng.randint(2**bits, 2 ** (bits + 1))
    if rng.random() < 0.3:
        limit = rng.randint(50, 5000)  # tight: planted values overflow, rollbacks run
    starts = tuple(rng.randint(1, min(limit, 2000)) for _ in range(rng.randint(1, 6)))
    h = rng.randint(max(2, limit // 4000), max(3, limit // 40))
    ts = {h + rng.randint(-8, 8)}
    for _ in range(rng.randint(1, 10)):
        ts.add(h * rng.randint(2, 80) + rng.randint(-8, 8))
    vals = sorted(ts)
    for _ in range(rng.randint(0, 8)):
        a, b = rng.choice(vals), rng.choice(vals)
        ts.add(a + b + rng.randint(-600, 600))
        ts.add(a * rng.randint(2, 60) + b + rng.randint(-60, 60))
        ts.add(abs(a - b) + rng.randint(1, 300))
    targets = tuple(sorted(t for t in ts if 1 <= t <= limit))[:32] or (1,)
    return Puzzle(f"struct_{k}", starts, targets, limit)


@pytest.mark.parametrize("constructions", [V2, V3], ids=["v2", "v3"])
@pytest.mark.parametrize("seed", range(4))
def test_every_build_valid_including_tight_pool(seed, constructions):
    # Single builds at random configurations, always including the largest feasible table
    # (fewest pool registers), where constructions run out of unprotected registers.
    rng = random.Random(100 + seed)
    for k in range(40):
        p = random_puzzle(rng, k) if k % 2 else random_structured_puzzle(rng, k)
        plan = mine_plan(p)
        feasible = [m for m in range(1, p.registers + 1)
                    if len(p.starting_values) + m + 1 + MIN_POOL <= p.registers]
        for m in {feasible[-1], *rng.sample(feasible, min(3, len(feasible)))}:
            for order in ORDERS:
                prog = _build(p, m, rng.random() < 0.5, order, constructions, plan)
                if prog is not None:
                    assert run_program(p, prog) == len(prog)


@pytest.mark.parametrize("orders", [("sorted",), ("greedy",)])
@pytest.mark.parametrize("seed", range(5))
def test_v3_always_valid_on_structured(seed, orders):
    rng = random.Random(200 + seed)
    for k in range(40):
        p = random_structured_puzzle(rng, k)
        prog = solve_reuse(p, max_m=10, orders=orders, constructions=V3)
        assert run_program(p, prog) == len(prog)


H = 123_456_789_012  # hidden value, never a target
HIDDEN_KS = (101, 257, 643, 997)  # primes <= KMAX


def planted_hidden_puzzle() -> Puzzle:
    # practice_0006 shape: h = target + 4, several targets h*k + r with unrelated k.
    targets = (H - 4,) + tuple(H * k + r for k, r in zip(HIDDEN_KS, (3, -2, 0, 7)))
    return Puzzle("hidden", (2, 9, 12, 13, 15), tuple(sorted(targets)), 2**60)


def test_mine_plan_detects_planted_hidden_value():
    plan = mine_plan(planted_hidden_puzzle())
    assert H in plan.groups
    assert {k for _, k, _ in plan.groups[H]} == set(HIDDEN_KS)
    for t, k, r in plan.groups[H]:
        assert H in plan.by_target[t] and H * k + r == t


def test_v3_builds_planted_hidden_value_once():
    p = planted_hidden_puzzle()
    v2 = solve_reuse(p, constructions=V2)
    v3 = solve_reuse(p, constructions=V3)
    assert run_program(p, v2) == len(v2)
    assert run_program(p, v3) == len(v3)
    assert len(v3) < len(v2) - 10


def test_v3_sum_of_two_known_values():
    a, b = 987_654_321_123_457, 456_789_123_456_789
    p = Puzzle("sum", (3, 7), (b, a, a + b + 3), 2**60)
    v2, v3 = solve_reuse(p, constructions=V2), solve_reuse(p, constructions=V3)
    assert run_program(p, v3) == len(v3)
    assert len(v3) < len(v2)


def test_v3_two_step_through_hidden_scale():
    a, b = 59_021_881_234, 10_974_352_123_456
    t = 37 * a + b - 11  # h = 37a is never a target
    p = Puzzle("two", (3, 7), (a, b, t), 2**60)
    v2, v3 = solve_reuse(p, constructions=V2), solve_reuse(p, constructions=V3)
    assert run_program(p, v3) == len(v3)
    assert len(v3) < len(v2)
