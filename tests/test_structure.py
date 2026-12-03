import random

import pytest

from elfcalc.analysis import structure as st
from elfcalc.puzzle import Puzzle

P = st.Params(R=1000, KMAX=1000, A=8, GMIN=10_000)


def _ok(w, t):
    assert w is not None
    assert w.t == t
    assert w.value() == t


def test_delta_finds_nearest():
    pool = sorted([5, 1_000_000, 2_000_000])
    w = st.find_delta(1_000_437, pool, P)
    _ok(w, 1_000_437)
    assert (w.u, w.r) == (1_000_000, 437)
    assert st.find_delta(1_500_000, pool, P) is None


def test_scale_with_residual():
    u = 327_180
    t = 70 * u + 280
    w = st.find_scale(t, [3, u, 10**12], P)
    _ok(w, t)
    assert (w.u, w.v, w.r) == (u, 70, 280)


def test_scale_respects_kmax():
    u = 1000
    assert st.find_scale(u * 5000, [u], P) is None


def test_sum_and_diff():
    u, v = 123_456_789_000, 987_654_321
    w = st.find_sum(u + v - 7, [3, v, u], P)
    _ok(w, u + v - 7)
    assert w.kind == "sum" and w.r == -7
    w = st.find_sum(u - v, [3, v, u], P)
    _ok(w, u - v)
    assert w.kind == "diff" and w.r == 0


def test_product():
    u, v = 7_919_000, 104_729_000
    t = u * v + 12
    w = st.find_product(t, [2, u, v], P)
    _ok(w, t)
    assert {w.u, w.v} == {u, v} and w.r == 12


def test_hidden_shared_factor_anchored():
    # practice_0006 pattern: h = 327180 + 4 is never a target, two targets are multiples of it.
    h = 327_184
    targets = [45_440, 327_180, 17 * h, 70 * h]
    hid = st.hidden_factors(targets, P.A, P.GMIN, P.KMAX)
    assert h in hid
    ks = {t: k for t, k, r in hid[h]}
    assert ks == {17 * h: 17, 70 * h: 70}
    pz = Puzzle("x", (2, 9), tuple(targets), 10**9)
    res = st.mine_puzzle(pz, P)
    rec = res.targets[17 * h]
    _ok(rec.rel["hidden"], 17 * h)
    assert rec.rel["hidden"].u == h
    assert rec.hidden_anchor is not None and rec.hidden_anchor.value() == h


def test_two_step_through_hidden_scale():
    # h = 37 * u is never a target; t = h + v - 11.
    u, v = 59_021_881, 10_974_352_123
    t = 37 * u + v - 11
    known = sorted([3, 5, u, v, t])
    hs, hmap = st.hidden_candidates(known, 10**13, P)
    pool = [x for x in known if x != t]
    assert st.find_direct(t, pool, P) == dict.fromkeys(st.DIRECT)
    w = st.find_two_step(t, pool, hs, hmap, P)
    _ok(w, t)
    assert w.inner.kind == "scale" and (w.inner.u, w.inner.v) == (u, 37)


def test_two_step_negated_and_not_self_built():
    u, v, big = 1_000_000_007, 998_244_353, 5_000_000_000_017
    t = big - (u + v) + 4
    known = sorted([2, u, v, big, t])
    hs, hmap = st.hidden_candidates(known, 10**13, P)
    w = st.find_two_step(t, [x for x in known if x != t], hs, hmap, P)
    _ok(w, t)
    # Equivalent forms: big - (u + v) + 4  or  (big - u) - v + 4.
    assert w.relation == "two_step" and abs(w.r) == 4 and w.inner.kind in ("sum", "diff")
    # No witness may route through t itself.
    for x in known:
        if x != t:
            w = st.find_two_step(x, [y for y in known if y != x], hs, hmap, P)
            assert w is None or not st._uses(w.inner, x)


def test_find_two_steps_ranked_and_consistent():
    u, v = 59_021_881, 10_974_352_123
    t = 37 * u + v - 11
    known = sorted([3, 5, 7, u, v, 2 * v + 9, t])
    hs, hmap = st.hidden_candidates(known, 10**13, P)
    pool = [x for x in known if x != t]
    ws = st.find_two_steps(t, pool, hs, hmap, P, top=3)
    assert 1 <= len(ws) <= 3
    for w in ws:
        _ok(w, t)
    assert [st._rank(w) for w in ws] == sorted(st._rank(w) for w in ws)
    assert ws[0] == st.find_two_step(t, pool, hs, hmap, P)
    assert st.find_two_steps(10**12 + 39, [2, 3], *st.hidden_candidates([2, 3], 10**13, P), P) == []


def test_exact_shared_factor_any_k():
    h = 7_867 * 1_201
    targets = [h * 123_457, h * 9_999_991, 10**15 + 3]
    fac = st.hidden_factors(targets, 0, P.FGMIN, 1 << 64)
    assert {t for t, k, r in fac[h]} == {h * 123_457, h * 9_999_991}
    res = st.mine_puzzle(Puzzle("f", (3,), tuple(sorted(targets)), 10**18), P)
    _ok(res.targets[h * 9_999_991].rel["factor"], h * 9_999_991)


def test_random_large_targets_have_no_direct_hits():
    rng = random.Random(1)
    targets = sorted(rng.randrange(10**15, 10**17) for _ in range(30))
    pz = Puzzle("r", (3, 7, 11), tuple(targets), 10**18)
    res = st.mine_puzzle(pz, P)
    for rec in res.targets.values():
        assert not any(rec.rel[k] for k in st.RELATIONS)
        assert rec.best is None


def test_earlier_pool_is_acyclic():
    u = 10**12 + 39
    pz = Puzzle("e", (2,), (u, u + 5), 10**15)
    res = st.mine_puzzle(pz, P)
    # Each explains the other with the full pool, only the larger one with the earlier pool.
    assert res.targets[u].any_direct and res.targets[u + 5].any_direct
    assert not res.targets[u].any_direct_earlier
    assert res.targets[u + 5].any_direct_earlier


def test_null_puzzle_shape():
    rng = random.Random(0)
    pz = Puzzle("n", (3, 5), (100, 2_000, 10**12), 10**13)
    q = st.null_puzzle(pz, rng)
    assert q.starting_values == pz.starting_values
    assert len(q.targets) == 3 and list(q.targets) == sorted(q.targets)
    for a, b in zip(pz.targets, q.targets):
        assert a // 2 <= b <= 2 * a


def test_smooth_split():
    s, c = st.smooth_split(2**5 * 3 * 727 * 1_000_003, 1000)
    assert (s, c) == (2**5 * 3 * 727, 1_000_003)


def test_summarize_counts():
    h = 327_184
    pz = Puzzle("x", (2, 9), (327_180, 17 * h, 70 * h), 10**9, family="shared", design_tier="medium")
    rows = st.summarize([st.mine_puzzle(pz, P)], by=("family",))
    assert len(rows) == 1
    row = rows[0]
    assert row["family"] == "shared" and row["targets"] == 3
    assert 0 <= row["unexplained"] <= 100
    assert row["hidden"] == pytest.approx(200 / 3)
