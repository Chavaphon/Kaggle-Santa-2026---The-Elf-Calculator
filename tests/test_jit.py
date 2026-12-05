"""The numba kernels (issue #10) must give exactly what the pure-Python reference gives."""

import random
from pathlib import Path

import pytest

from elfcalc import Puzzle, _jit, load_puzzles, run_program
from elfcalc.solvers import solve_mixed, solve_reuse
from elfcalc.solvers.hidden import mine_plan
from elfcalc.solvers.mixed import MixedRadix
from elfcalc.solvers.reuse import V4, V5, _Build
from elfcalc.solvers.table import families, make_spec
from test_baseline import random_puzzle
from test_reuse import random_structured_puzzle

pytestmark = pytest.mark.skipif(not _jit.AVAILABLE, reason="numba not installed (fast extra)")

PRACTICE = Path(__file__).resolve().parents[1] / "data" / "practice_puzzles.csv"


def both(monkeypatch, fn):
    """fn() with the kernels off, then on."""
    monkeypatch.setattr(_jit, "ENABLED", False)
    a = fn()
    monkeypatch.setattr(_jit, "ENABLED", True)
    return a, fn()


def test_rems_iterate_ascending():
    # mixed_search scans remainders 1..m in ascending order, like the Python frozenset.
    for m in range(1, 49):
        assert list(frozenset(range(1, m + 1))) == list(range(1, m + 1))


@pytest.mark.parametrize("balanced", [True, False])
@pytest.mark.parametrize("m", [1, 2, 7, 20, 40])
def test_search_matches_python(monkeypatch, m, balanced):
    rng = random.Random(m * 2 + balanced)
    for limit in (2**60, 10**12, 5000):
        if (2 * m if balanced else m + 1) > limit:
            continue
        extras = frozenset(rng.randint(2, min(limit, 10**6)) for _ in range(rng.choice([0, 3, 10])))
        values = [rng.randint(1, min(limit, 2 ** rng.choice([5, 20, 40, 59]))) for _ in range(25)]
        for budget in (300, 3000):
            py, jit = both(monkeypatch, lambda: [
                MixedRadix(m, balanced, limit, budget=budget, extras=extras).plan(v) for v in values])
            assert py == jit


def test_search_matches_python_with_table_extras(monkeypatch):
    rng = random.Random(7)
    p = Puzzle("t", (631, 889, 1205), tuple(sorted(rng.randint(2**40, 2**50) for _ in range(8))), 2**60)
    for m, balanced in ((24, True), (28, False)):
        for fam in ("BK", "S"):
            spec = make_spec(p, m, balanced, families(p, m, balanced)[fam], 12)
            py, jit = both(monkeypatch, lambda: [spec.planner(p.value_limit).plan(t) for t in p.targets])
            assert py == jit


def test_limit_beyond_int64_uses_python(monkeypatch):
    monkeypatch.setattr(_jit, "ENABLED", True)
    assert not _jit.usable(2**62)
    mr = MixedRadix(8, True, 2**62, budget=200)
    assert mr.plan(2**61 + 12345) is not None and mr._arrays is None


@pytest.mark.parametrize("seed", range(4))
def test_pricing_and_candidates_match_python(seed):
    """Walk a greedy build; at every step every remaining target gets the same est_cost and the
    same candidate list from the kernels as from the Python generators."""
    rng = random.Random(seed)
    for k in range(4):
        p = random_structured_puzzle(rng, k)
        m, balanced = rng.choice([(6, True), (12, False), (20, True)])
        if (2 * m if balanced else m + 1) > p.value_limit:
            continue
        mixed = MixedRadix(m, balanced, p.value_limit, budget=300)
        b = _Build(p, m, balanced, "greedy", V4, mine_plan(p), mixed)
        b.setup()
        while b.b.remaining:
            K = b.known()
            Ks = sorted(K)
            ts = sorted(b.b.remaining)
            b._jit = False
            py = [(b.est_cost(t, K, Ks), b.candidates(t, K, Ks)) for t in ts]
            b._jit = True
            jit = [(b.est_cost(t, K, Ks), b.candidates(t, K, Ks)) for t in ts]
            assert py == jit
            assert b.est_costs(ts, K, Ks) == [c for c, _ in py]
            b.build_target(min(zip(b.est_costs(ts, K, Ks), ts))[1])


@pytest.mark.parametrize("seed", range(3))
def test_solvers_match_python(monkeypatch, seed):
    rng = random.Random(100 + seed)
    for k in range(4):
        p = (random_structured_puzzle if k % 2 else random_puzzle)(rng, k)
        kw = {"max_m": 14, "refine": 2, "tables": 1}
        py, jit = both(monkeypatch, lambda: (solve_reuse(p, **kw), solve_mixed(p, **kw)))
        assert py == jit
        assert run_program(p, jit[0]) == len(jit[0])


@pytest.mark.skipif(not PRACTICE.exists(), reason="practice data not downloaded")
def test_practice_puzzles_match_python(monkeypatch):
    puzzles = list(load_puzzles(PRACTICE).values())
    for p in [p for p in puzzles if p.family != "tiny"][:3]:
        py, jit = both(monkeypatch, lambda: solve_reuse(p, max_m=20, constructions=V5, refine=1, tables=1))
        assert py == jit
