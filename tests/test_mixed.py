import random

import pytest

from elfcalc import Puzzle, run_program
from elfcalc.builder import ProgramBuilder
from elfcalc.solvers import solve_baseline, solve_mixed, solve_reuse
from elfcalc.solvers.hidden import mine_plan
from elfcalc.solvers.mixed import MixedRadix, emit_plan, plan_cost, plan_peak, plan_value
from elfcalc.solvers.reuse import ORDERS, V3, V4, WIDE_MIN_POOL, _build
from test_baseline import random_puzzle
from test_reuse import random_structured_puzzle


@pytest.mark.parametrize("balanced", [True, False])
@pytest.mark.parametrize("m", [1, 2, 7, 20, 40])
def test_plan_reaches_value_and_is_never_longer_than_horner(m, balanced):
    rng = random.Random(m * 2 + balanced)
    mr = MixedRadix(m, balanced, 2**60, budget=500)
    for _ in range(40):
        v = rng.randint(1, 2 ** rng.choice([5, 20, 59]))
        p = mr.plan(v)
        assert plan_value(p) == v
        assert plan_peak(p) <= 2**60
        assert plan_cost(p) <= plan_cost(mr.horner_plan(v))


@pytest.mark.parametrize("limit", [7, 40, 333, 5000])
def test_plans_respect_tight_limits(limit):
    for m in (2, 3, 6):
        for balanced in (True, False):
            if (2 * m if balanced else m + 1) > limit:
                continue
            mr = MixedRadix(m, balanced, limit, budget=300)
            for v in range(1, limit + 1):
                p = mr.plan(v)
                if p is not None:
                    assert plan_value(p) == v and plan_peak(p) <= limit


def test_emit_plan_replays_in_builder():
    m, limit = 12, 2**60
    p = Puzzle("emit", (1,), (987_654_321_987_654,), limit)
    b = ProgramBuilder(p)
    for k in range(2, m + 1):
        b.emit("+", k - 2, 0, k - 1)
    b.emit("+", m - 1, m - 1, m)  # base 2m
    reg_of = {k: k - 1 for k in range(1, m + 1)} | {2 * m: m}
    mr = MixedRadix(m, True, limit)
    emit_plan(b, mr.plan(p.targets[0]), reg_of, m + 1)
    assert b.done and run_program(p, b.program) == len(b.program)


def test_divisible_value_is_shorter_than_horner():
    # 5^20 * 7^5: base-14 Horner needs ~2 instructions per digit; mixed radix only multiplies.
    v = 5**20 * 7**5
    mr = MixedRadix(7, True, 2**63)
    assert plan_cost(mr.plan(v)) < plan_cost(mr.horner_plan(v)) - 5


@pytest.mark.parametrize("seed", range(5))
def test_mixed_always_valid(seed):
    rng = random.Random(seed)
    for k in range(40):
        p = random_puzzle(rng, k)
        prog = solve_mixed(p, max_m=12, refine=3)
        assert run_program(p, prog) == len(prog)
        assert len(prog) <= len(solve_baseline(p, max_m=12))


@pytest.mark.parametrize("seed", range(4))
def test_v4_every_build_valid_including_tight_pool(seed):
    rng = random.Random(300 + seed)
    for k in range(20):
        p = random_puzzle(rng, k) if k % 2 else random_structured_puzzle(rng, k)
        plan = mine_plan(p)
        # wide: tables up to the whole register file, overwriting the starting values
        feasible = [m for m in range(1, p.registers + 1) if m + 1 + WIDE_MIN_POOL <= p.registers]
        for m in {feasible[-1], *rng.sample(feasible, min(2, len(feasible)))}:
            balanced = rng.random() < 0.5
            mr = MixedRadix(m, balanced, p.value_limit, budget=200)  # small budget: validity only
            for order in ORDERS:
                prog = _build(p, m, balanced, order, V4, plan, mr, wide=True)
                if prog is not None:
                    assert run_program(p, prog) == len(prog)


def test_wide_table_overwrites_starting_values():
    # 10 starting values leave room for m <= 33 beside them; the wide layout reaches m = 46
    # (46 digits incl. a new 1, base, one pool register).
    starts = tuple(range(101, 111))
    p = Puzzle("wide", starts, (123_456_789_012_345_678, 987_654_321_987_654), 2**60)
    assert _build(p, 46, True, "sorted", V4) is None
    for order in ORDERS:
        prog = _build(p, 46, True, order, V4, wide=True)
        assert prog is not None and run_program(p, prog) == len(prog)
    assert _build(p, 47, True, "sorted", V4, wide=True) is None  # no pool register left


@pytest.mark.parametrize("seed", range(3))
def test_v4_valid_and_never_longer_than_v3(seed):
    rng = random.Random(400 + seed)
    for k in range(20):
        p = random_puzzle(rng, k) if k % 2 else random_structured_puzzle(rng, k)
        v3 = solve_reuse(p, max_m=10, constructions=V3)
        v4 = solve_reuse(p, max_m=10, constructions=V4, refine=2)
        assert run_program(p, v4) == len(v4)
        assert len(v4) <= len(v3)
