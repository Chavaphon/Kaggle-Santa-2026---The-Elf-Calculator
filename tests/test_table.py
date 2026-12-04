import random

import pytest

from elfcalc import Puzzle, run_program
from elfcalc.builder import ProgramBuilder
from elfcalc.solvers import solve_mixed, solve_reuse
from elfcalc.solvers.hidden import mine_plan
from elfcalc.solvers.mixed import MixedRadix, _build_table, plan_cost, plan_peak, plan_value
from elfcalc.solvers.reuse import ORDERS, V4, V5, MIN_POOL, _build
from elfcalc.solvers.table import (TableSpec, candidate_tables, emit_extras, families, make_spec,
                                   max_extras, proxy_cost, rank_tables, start_regs)
from test_baseline import random_puzzle
from test_reuse import random_structured_puzzle


def _random_extras(rng, m, B, limit):
    pool = [B * k for k in range(2, m + 1)] + [B * B, rng.randint(m + 1, 5000), rng.randint(2, 2**20)]
    return frozenset(v for v in rng.sample(pool, min(len(pool), rng.randint(1, 10))) if v <= limit)


@pytest.mark.parametrize("balanced", [True, False])
@pytest.mark.parametrize("m", [2, 7, 20, 32])
def test_plan_with_extras_reaches_value_and_never_longer(m, balanced):
    rng = random.Random(m * 2 + balanced)
    B = 2 * m if balanced else m + 1
    for _ in range(4):
        extras = _random_extras(rng, m, B, 2**60)
        plain = MixedRadix(m, balanced, 2**60, budget=300)
        mr = MixedRadix(m, balanced, 2**60, budget=300, extras=extras)
        for _ in range(15):
            v = rng.randint(1, 2 ** rng.choice([5, 20, 59]))
            p = mr.plan(v)
            assert plan_value(p) == v and plan_peak(p) <= 2**60
            assert plan_cost(p) <= plan_cost(mr.horner_plan(v))
            assert p[0] in mr.known


@pytest.mark.parametrize("limit", [7, 40, 333, 5000])
def test_plan_with_extras_respects_tight_limits(limit):
    rng = random.Random(limit)
    for m in (2, 3, 6):
        for balanced in (True, False):
            B = 2 * m if balanced else m + 1
            if B > limit:
                continue
            mr = MixedRadix(m, balanced, limit, budget=300, extras=_random_extras(rng, m, B, limit))
            for v in range(1, limit + 1):
                p = mr.plan(v)
                if p is not None:
                    assert plan_value(p) == v and plan_peak(p) <= limit


def test_no_extras_is_the_old_planner():
    rng = random.Random(7)
    for m, balanced in ((5, True), (16, False), (30, True)):
        a = MixedRadix(m, balanced, 2**60, budget=400)
        b = MixedRadix(m, balanced, 2**60, budget=400, extras=frozenset())
        for _ in range(30):
            v = rng.randint(1, 2**59)
            assert a.plan(v) == b.plan(v)


def test_make_spec_filters_and_keeps_starts():
    p = Puzzle("spec", (3, 1, 700, 900), (10**12,), 10**6)
    m = 10
    B = 20
    f = families(p, m, True)
    spec = make_spec(p, m, True, f["S"] + f["SB"] + f["S2"], cap=20)
    vals = [e[0] for e in spec.extras]
    assert 3 not in vals and 1 not in vals  # digits already
    assert set(spec.members) == {700, 900}
    assert 700 * B in vals and 900 * 900 in vals and 700 * 700 in vals
    assert all(v <= p.value_limit for v in vals)
    assert len(set(vals)) == len(vals)
    assert make_spec(p, m, True, f["BK"], cap=3).built == 3
    spec2 = make_spec(p, m, True, [(920, "*", 46, B), (60, "*", 3, B)], cap=5)
    assert spec2.extras == ((60, "*", 3, B),)  # 46 is not in the table: recipe skipped
    # a built value that is a starting value is kept from its register instead
    spec3 = make_spec(p, m, True, [(900, "*", 9, 100)], cap=5)
    assert spec3.extras == ((900, None, None, None),)


def test_candidate_tables_distinct_and_capped():
    p = Puzzle("cand", (776, 1324, 1429), (10**15,), 2**50)
    specs = candidate_tables(p, 24, True, max_extras(p, 24, MIN_POOL))
    assert specs and len({s.extras for s in specs}) == len(specs)
    for s in specs:
        assert 0 < len(s.extras) <= max_extras(p, 24, MIN_POOL)


def test_emit_extras_replays_in_builder():
    p = Puzzle("emit", (5, 777), (123,), 2**40)
    spec = make_spec(p, 4, True, families(p, 4, True)["S"] + families(p, 4, True)["SB"]
                     + families(p, 4, True)["BK"], cap=8)
    b = ProgramBuilder(p)
    b.emit("/", 0, 0, 2)
    reg_of = {1: 2}
    for k in range(2, 5):
        reg_of[k] = k + 1
        b.emit("+", reg_of[k - 1], 2, reg_of[k])
    reg_of[8] = 6
    b.emit("+", reg_of[4], reg_of[4], 6)
    reg_of.update(start_regs(p, spec))
    used = emit_extras(b, spec, reg_of, iter(range(7, 48)))
    assert len(used) == spec.built
    for v in spec.values:
        assert b.regs[reg_of[v]] == v
    assert b.regs[1] == 777


def test_rank_tables_returns_cheapest_first():
    p = Puzzle("rank", (87, 554, 863), tuple(sorted(random.Random(1).sample(range(2**40, 2**41), 12))), 2**42)
    specs = rank_tables(p, [24], True, reserve=MIN_POOL, top=3, budget=100)
    assert 1 <= len(specs) <= 3
    costs = [proxy_cost(p, s, 100) for s in specs]
    assert costs == sorted(costs)
    assert rank_tables(p, [24], True, reserve=MIN_POOL, top=0) == []


@pytest.mark.parametrize("seed", range(4))
def test_reuse_builds_with_tables_valid_including_tight_pool(seed):
    rng = random.Random(500 + seed)
    for k in range(16):
        p = random_puzzle(rng, k) if k % 2 else random_structured_puzzle(rng, k)
        plan = mine_plan(p)
        for m in rng.sample(range(1, 40), 3):
            balanced = rng.random() < 0.5
            # reserve 1 register: tables that leave only the wide minimum pool, or none at all
            specs = candidate_tables(p, m, balanced, max(1, max_extras(p, m, rng.choice([0, 1, MIN_POOL]))))
            for spec in rng.sample(specs, min(2, len(specs))):
                mr = spec.planner(p.value_limit, budget=150)
                for order in ORDERS:
                    prog = _build(p, m, balanced, order, V5, plan, mr, wide=True, table=spec)
                    if prog is not None:
                        assert run_program(p, prog) == len(prog)


@pytest.mark.parametrize("seed", range(3))
def test_standalone_table_builds_valid(seed):
    rng = random.Random(600 + seed)
    for k in range(20):
        p = random_puzzle(rng, k)
        for m in rng.sample(range(1, 40), 3):
            balanced = rng.random() < 0.5
            for spec in candidate_tables(p, m, balanced, max(1, max_extras(p, m, 1)))[:3]:
                prog = _build_table(p, spec, spec.planner(p.value_limit, budget=150))
                if prog is not None:
                    assert run_program(p, prog) == len(prog)


def test_kept_start_survives_wide_overwrite():
    starts = tuple(range(1001, 1011))
    p = Puzzle("keep", starts, (123_456_789_012_345_678, 987_654_321_987_654), 2**60)
    f = families(p, 30, True)
    spec = make_spec(p, 30, True, f["S"] + f["BK"], cap=48 - 30 - 1 - 2)
    assert spec.members
    for order in ORDERS:
        prog = _build(p, 30, True, order, V5, wide=True, table=spec)
        assert prog is not None and run_program(p, prog) == len(prog)
        kept = start_regs(p, spec)
        assert not any(ins[3] in kept.values() for ins in prog)


@pytest.mark.parametrize("seed", range(3))
def test_v5_valid_and_never_longer_than_v4(seed):
    rng = random.Random(700 + seed)
    for k in range(12):
        p = random_puzzle(rng, k) if k % 2 else random_structured_puzzle(rng, k)
        v4 = solve_reuse(p, max_m=14, constructions=V4, refine=2)
        v5 = solve_reuse(p, max_m=14, constructions=V5, refine=2, tables=2)
        assert run_program(p, v5) == len(v5)
        assert len(v5) <= len(v4)


@pytest.mark.parametrize("seed", range(3))
def test_mixed_tables_valid_and_never_longer(seed):
    rng = random.Random(800 + seed)
    for k in range(15):
        p = random_puzzle(rng, k)
        fixed = solve_mixed(p, max_m=14, refine=2, tables=0)
        prog = solve_mixed(p, max_m=14, refine=2, tables=2)
        assert run_program(p, prog) == len(prog)
        assert len(prog) <= len(fixed)


def test_tables_help_on_independent_style_puzzle():
    rng = random.Random(3)
    targets = tuple(sorted(rng.randint(2**49, 2**50) for _ in range(30)))
    p = Puzzle("indep", (776, 1324, 1429), targets, 2**51)
    fixed = solve_mixed(p, refine=2, tables=0)
    prog = solve_mixed(p, refine=2, tables=2)
    assert run_program(p, prog) == len(prog)
    assert len(prog) < len(fixed)
