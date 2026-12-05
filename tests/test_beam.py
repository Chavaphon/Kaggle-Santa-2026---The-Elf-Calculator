import random
import time

import pytest

from elfcalc import Puzzle, run_program
from elfcalc.solvers.beam import beam_build, beam_solve, spec_from_json, spec_to_json
from elfcalc.solvers.hidden import mine_plan
from elfcalc.solvers.mixed import MixedRadix
from elfcalc.solvers.reuse import V5, _new_build
from elfcalc.solvers.table import TableSpec
from test_baseline import random_puzzle
from test_reuse import random_structured_puzzle


def _root(p, m=6, balanced=True, budget=300, spec=None):
    spec = spec or TableSpec(m, balanced)
    mixed = MixedRadix(spec.m, spec.balanced, p.value_limit, budget=budget, extras=spec.values)
    return _new_build(p, spec.m, spec.balanced, "greedy", V5, mine_plan(p), mixed, True, spec)


def _puzzles(seed, n):
    rng = random.Random(seed)
    for k in range(n):
        yield random_structured_puzzle(rng, k) if k % 2 else random_puzzle(rng, k)


def test_fork_is_independent():
    p = Puzzle("fork", (3, 10), (17, 1000, 123_456_789), 2**40)
    root = _root(p)
    before = (list(root.b.program), list(root.b.regs), set(root.b.remaining), list(root.lru))
    child = root.fork()
    child.build_target(1000)
    assert 1000 not in child.b.remaining and 1000 in root.b.remaining
    assert (root.b.program, root.b.regs, root.b.remaining, list(root.lru)) == before


@pytest.mark.parametrize("seed", range(3))
def test_width_one_is_greedy(seed):
    for p in _puzzles(seed, 30):
        for m, balanced in ((4, True), (9, False)):
            root = _root(p, m, balanced)
            if root is None:
                continue
            try:
                greedy = root.fork().finish()
            except Exception as e:  # noqa: BLE001 - beam must fail the same way
                with pytest.raises(type(e)):
                    beam_build(root, 1, 1)
                continue
            assert beam_build(root, 1, 1) == greedy


@pytest.mark.parametrize("seed", range(3))
def test_beam_programs_valid(seed):
    for p in _puzzles(seed, 20):
        root = _root(p, 8, True)
        if root is None:
            continue
        progs = [beam_build(root, w, 3) for w in (1, 4)]
        for prog in progs:
            if prog is not None:
                assert run_program(p, prog) == len(prog)


def test_deadline_in_the_past_still_finishes():
    p = random_structured_puzzle(random.Random(7), 0)
    root = _root(p, 10, True)
    greedy = root.fork().finish()
    assert beam_build(root, 64, 4, deadline=time.monotonic() - 1) == greedy


def test_beam_solve_valid_and_reuses_configs():
    rng = random.Random(3)
    p = random_structured_puzzle(rng, 1)
    prog, configs = beam_solve(p, seconds=5, width=2, search_budget=500, max_width=8)
    assert configs and run_program(p, prog) == len(prog)
    again, same = beam_solve(p, seconds=5, width=2, search_budget=500, max_width=8, configs=configs)
    assert same is configs and run_program(p, again) == len(again)


def test_spec_json_roundtrip():
    spec = TableSpec(12, False, ((40, None, None, None), (169, "*", 13, 13)))
    assert spec_from_json(spec_to_json(spec)) == spec
