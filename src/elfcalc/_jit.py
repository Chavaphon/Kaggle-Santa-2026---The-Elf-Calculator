"""Numba kernels for the solver hot loops (issue #10).

Each kernel is an exact port of a pure-Python reference that stays in place:

  mixed_search     MixedRadix._search (solvers/mixed.py): weighted best-first search over quotients
  price_core       the scratch / delta / mul / div / sum part of reuse._Build.gen reduced to the
                   cheapest cost per target (what est_cost needs), for many targets in one call
  core_candidates  the same constructions as a list, presorted by (cost, priority)

The kernels are used when numba is installed and the environment variable ELFCALC_JIT is not
"0". They work on int64, so callers use them only for values below LIMIT (every puzzle has
value_limit <= 2^60). ``ELFCALC_JIT=0`` gives the pure-Python path, which must produce
identical programs (tests/test_jit.py). No kernel relies on int64 wrap-around: signed overflow
is undefined in LLVM, and a wrapping hash once gave different slots at different call sites.

Exact speedups (no change in results): set membership by open-addressing hash sets, a
horner_cost memo per (m, mode), early exits once a target's price reaches 1, and in the search
skipping multipliers whose children are all pruned by the incumbent.
"""

from __future__ import annotations

import os

LIMIT = 1 << 61  # products and sums inside the kernels stay below 2^62
NONE = 1 << 62  # "no incumbent" bound for mixed_search

try:  # numba is optional (the `fast` extra); core tooling is stdlib-only
    import numba as _nb
    import numpy as np
except ImportError:  # pragma: no cover - exercised only without the fast extra
    _nb = None
    np = None

AVAILABLE = _nb is not None
ENABLED = AVAILABLE and os.environ.get("ELFCALC_JIT", "1") != "0"


def usable(limit: int) -> bool:
    """True if the kernels are switched on and int64 is safe for this value_limit."""
    return ENABLED and limit < LIMIT


def int_array(values):
    """Sorted int64 array of values."""
    return np.array(sorted(values), dtype=np.int64)


_HC_CACHES: dict[tuple[int, bool], object] = {}


def hc_cache(m: int, balanced: bool):
    """The pricing kernels' horner_cost memo for table (m, mode). horner_cost depends on
    (value, m, mode) alone, so one memo serves every build and puzzle of this process
    (512 KiB each, at most 2 * 48 of them)."""
    c = _HC_CACHES.get((m, balanced))
    if c is None:
        c = _HC_CACHES[(m, balanced)] = np.zeros((1 << 15, 2), dtype=np.int64)
    return c


def int_set(values):
    """values (positive ints) as the kernels' open-addressing hash set."""
    return _hset(int_array(values))


if AVAILABLE:
    import heapq
    import math

    _jit = _nb.njit(cache=True, nogil=True)

    @_jit
    def _hash(x, mask):
        """Slot hash of a positive x < 2^61. No step overflows int64: signed overflow is
        undefined in LLVM, and a wrapping hash could differ between inlined call sites."""
        z = (x & 0xFFFFFFFF) * 0x5BD1E995 + (x >> 32) * 0x27D4EB2D  # < 2^62.6 + 2^58.4
        return (z ^ (z >> 23)) & mask

    @_jit
    def _hset(arr):
        """Open-addressing set of the positive values in arr (0 = empty slot), load <= 1/4."""
        size = 16
        while size < 4 * arr.shape[0]:
            size *= 2
        tab = np.zeros(size, dtype=np.int64)
        mask = size - 1
        for x in arr:
            i = _hash(x, mask)
            while tab[i] != 0 and tab[i] != x:
                i = (i + 1) & mask
            tab[i] = x
        return tab

    @_jit
    def _hin(tab, x):
        if x <= 0:
            return False
        mask = tab.shape[0] - 1
        i = _hash(x, mask)
        while tab[i] != 0:
            if tab[i] == x:
                return True
            i = (i + 1) & mask
        return False

    # ------------------------------------------------------------------ mixed radix
    # Search nodes live in an open-addressing hash table: one int64 row per quotient q,
    # columns (q, g, parent, x, s, r); q == 0 marks an empty slot (quotients are positive).

    @_jit
    def _h(q, lm, lx):
        return max(1.0, (math.log2(float(q)) - lm) / lx)

    @_jit
    def _slot(T, q):
        """Row of q in T, or the empty row where q would go."""
        mask = T.shape[0] - 1
        i = _hash(q, mask)
        while T[i, 0] != 0 and T[i, 0] != q:
            i = (i + 1) & mask
        return i

    @_jit
    def _grow(T):
        U = np.zeros((2 * T.shape[0], 6), dtype=np.int64)
        for i in range(T.shape[0]):
            if T[i, 0] != 0:
                U[_slot(U, T[i, 0])] = T[i]
        return U

    @_jit
    def _chain(first_x, first_s, first_r, q, v, T):
        """Steps of the plan whose first step is (first_x, first_s, first_r), then q's chain up to v."""
        n = 1
        p = q
        while p != v:
            p = T[_slot(T, p), 2]
            n += 1
        out = np.empty((n, 3), dtype=np.int64)
        out[0, 0], out[0, 1], out[0, 2] = first_x, first_s, first_r
        i = 1
        while q != v:
            j = _slot(T, q)
            out[i, 0], out[i, 1], out[i, 2] = T[j, 3], T[j, 4], T[j, 5]
            q = T[j, 2]
            i += 1
        return out

    @_jit
    def mixed_search(v, known, mults, m, kmax, limit, budget, weight, lm, lx, ub):
        """Port of MixedRadix._search below the Horner incumbent (cost ub, NONE if none).
        known: table values as an int_set; mults: sorted multipliers. Returns (found, q0, steps): found is False if nothing beats ub."""
        UB = ub
        found = False
        best_q0 = np.int64(0)
        best = np.empty((0, 3), dtype=np.int64)
        T = np.zeros((1024, 6), dtype=np.int64)
        used = 1
        j = _slot(T, v)
        T[j, 0], T[j, 1] = v, 0
        pq = [(weight * _h(v, lm, lx), np.int64(0), np.int64(v))]
        n = 0
        while len(pq) > 0 and n < budget:
            _, g, q = heapq.heappop(pq)
            if g > T[_slot(T, q), 1] or g + 1 >= UB:
                continue
            n += 1
            if q <= kmax + m:  # q = k ± r with k a table value
                hit = False
                k, s = q, 1
                for r in range(1, m + 1):
                    if _hin(known, q - r):
                        k, s = q - r, 1
                        hit = True
                    elif _hin(known, q + r):
                        k, s = q + r, -1
                        hit = True
                    if hit:
                        UB, found, best_q0 = g + 1, True, k
                        best = _chain(1, s, r, q, v, T)
                        break
                if hit:
                    continue
            start = 0
            if g + 2 >= UB:
                # Every child c that is neither 1 nor a table value is pruned (ng + 1 >= UB),
                # and c >= q // x: skip the multipliers with q // x > kmax (UB only shrinks).
                start = np.searchsorted(mults, q // (kmax + 1) + 1)
            for xi in range(start, mults.shape[0]):
                x = mults[xi]
                if x > q:
                    break
                qq = q // x  # q > 0: q = qq·x + res, (q + x - res) // x = qq + 1
                res = q - qq * x
                for kid in range(2):
                    if res == 0:
                        if kid == 1:
                            break
                        c, s, r = qq, 1, 0
                    elif kid == 0:
                        if not (1 <= res <= m):
                            continue
                        c, s, r = qq, 1, res
                    else:
                        if not (1 <= x - res <= m and q + x - res <= limit):
                            continue
                        c, s, r = qq + 1, -1, x - res
                    cost = 1 + (r != 0)
                    if c == 1:  # q = x ± r directly
                        ng = g + cost - 1
                        if ng < UB and r != 0:
                            UB, found, best_q0 = ng, True, x
                            best = _chain(1, s, r, q, v, T)
                        continue
                    ng = g + cost
                    if c <= kmax and _hin(known, c):
                        if ng < UB:
                            UB, found, best_q0 = ng, True, c
                            best = _chain(x, s, r, q, v, T)
                        continue
                    if ng + 1 >= UB:
                        continue
                    j = _slot(T, c)
                    if T[j, 0] == c and ng >= T[j, 1]:
                        continue
                    if T[j, 0] == 0:
                        used += 1
                        if 2 * used > T.shape[0]:
                            T = _grow(T)
                            j = _slot(T, c)
                    T[j, 0], T[j, 1], T[j, 2], T[j, 3], T[j, 4], T[j, 5] = c, ng, q, x, s, r
                    heapq.heappush(pq, (ng + weight * _h(c, lm, lx), ng, c))
        return found, best_q0, best

    # ------------------------------------------------------------------ reuse pricing

    @_jit
    def horner_cost(v, B, m, balanced):
        """Port of reuse._Build.horner_cost (via baseline._digits), uncached."""
        n = 0
        nz = 0  # nonzero digits below the leading one
        lead = 0
        while v:
            r = v % B
            if balanced and r > m:
                r -= B
            if n > 0 and lead != 0:
                nz += 1
            lead = r
            n += 1
            v = (v - r) // B
        if n == 1:
            return 0
        return n - 1 - (lead == 1) + nz

    @_jit
    def _hc(v, B, m, balanced, cache):
        """horner_cost through a direct-mapped memo (rows (v, cost), v == 0 empty): the greedy
        order prices the same values at every step."""
        i = _hash(v, cache.shape[0] - 1)
        if cache[i, 0] == v:
            return cache[i, 1]
        c = horner_cost(v, B, m, balanced)
        cache[i, 0], cache[i, 1] = v, c
        return c

    @_jit
    def _bit_length(x):
        n = 0
        while x:
            x >>= 1
            n += 1
        return n

    @_jit
    def _c(x, H, B, m, balanced, cache):
        return 0 if _hin(H, x) else _hc(x, B, m, balanced, cache)

    @_jit
    def _nearest(Ks, x):
        """structure._nearest: element of sorted Ks closest to x, the lower one on a tie."""
        i = np.searchsorted(Ks, x)
        lo = max(i - 1, 0)
        hi = min(i + 1, Ks.shape[0])
        best = Ks[lo]
        for j in range(lo + 1, hi):
            if abs(Ks[j] - x) < abs(best - x):
                best = Ks[j]
        return best

    @_jit
    def price_core(targets, scratch, Ks, B, m, balanced, scale, use_sum, cache):
        """Cheapest of scratch / delta / mul / div / sum for every target (reuse._Build.gen
        without two_step and hidden). Ks: sorted known values; scratch: from-scratch costs.
        Every construction costs at least 1, so pricing a target stops once it reaches 1, and
        a cost is only computed in full if its lower bound beats the best so far."""
        out = np.empty(targets.shape[0], dtype=np.float64)
        H = _hset(Ks)
        for i in range(targets.shape[0]):
            t = targets[i]
            sc = scratch[i]
            best = sc
            tb = _bit_length(t)
            for u in Ks:
                if best <= 1.0:
                    break
                R = abs(t - u)
                if _hin(H, R):
                    best = 1.0
                    break
                elif _bit_length(R) < tb:
                    best = min(best, 1.0 + _hc(R, B, m, balanced, cache))
                if 2 <= u <= t:  # u as multiplier: t = v * u + R
                    q = t // u
                    for v in (q, q + 1):
                        if v < 2:
                            continue
                        if _hin(H, v):
                            cv = 0
                        elif scale:
                            cv = _hc(v, B, m, balanced, cache)
                            if not cv < sc:
                                continue
                        else:
                            continue
                        R = t - v * u
                        if R == 0:
                            best = min(best, float(cv + 1))
                        elif cv + 2 < best:
                            best = min(best, float(cv + 2 + _c(abs(R), H, B, m, balanced, cache)))
                elif u > t and u % t == 0 and _hin(H, u // t):
                    best = 1.0
                    break
            if use_sum and best > 1.0:  # t = u + v + r  or  u - v + r
                for u in Ks:
                    if u < t:
                        v, sign = _nearest(Ks, t - u), 1
                    elif u > t:
                        v, sign = _nearest(Ks, u - t), -1
                        if v >= u:
                            continue
                    else:
                        continue
                    r = t - u - sign * v
                    if r == 0:
                        cost = 1
                    elif 2.0 < best:
                        cost = 2 + _c(abs(r), H, B, m, balanced, cache)
                    else:
                        continue
                    if cost < sc:
                        best = min(best, float(cost))
                        if best <= 1.0:
                            break
            out[i] = best
        return out

    @_jit
    def core_candidates(t, scratch, Kv, Ks, B, m, balanced, scale, use_sum, cache):
        """Every delta / mul / div / sum construction of t, stably sorted by (cost, priority) from
        reuse._Build._gen_core's yield order. Kv: known values in register order (the K dict's order); Ks: the same, sorted.
        Rows: (cost, priority, a, b, c, d) with priority 1 delta (u, R), 2 mul (v, u, R),
        3 div (u, x), 4 sum (u, v, sign, r)."""
        out = np.empty((4 * Kv.shape[0], 6), dtype=np.int64)
        H = _hset(Ks)
        n = 0
        tb = _bit_length(t)
        for u in Kv:
            R = abs(t - u)
            if _hin(H, R):
                out[n, 0], out[n, 1], out[n, 2], out[n, 3] = 1, 1, u, R
                n += 1
            elif _bit_length(R) < tb:
                out[n, 0], out[n, 1], out[n, 2], out[n, 3] = 1 + _hc(R, B, m, balanced, cache), 1, u, R
                n += 1
            if 2 <= u <= t:
                q = t // u
                for v in (q, q + 1):
                    if v < 2:
                        continue
                    if _hin(H, v):
                        cv = 0
                    elif scale and _hc(v, B, m, balanced, cache) < scratch:
                        cv = _hc(v, B, m, balanced, cache)
                    else:
                        continue
                    R = t - v * u
                    out[n, 0] = cv + (1 if R == 0 else 2 + _c(abs(R), H, B, m, balanced, cache))
                    out[n, 1], out[n, 2], out[n, 3], out[n, 4] = 2, v, u, R
                    n += 1
            elif u > t and u % t == 0 and _hin(H, u // t):
                out[n, 0], out[n, 1], out[n, 2], out[n, 3] = 1, 3, u, u // t
                n += 1
        if use_sum:
            for u in Ks:
                if u < t:
                    v, sign = _nearest(Ks, t - u), 1
                elif u > t:
                    v, sign = _nearest(Ks, u - t), -1
                    if v >= u:
                        continue
                else:
                    continue
                r = t - u - sign * v
                cost = 1 + (0 if r == 0 else 1 + _c(abs(r), H, B, m, balanced, cache))
                if cost < scratch:
                    out[n, 0], out[n, 1], out[n, 2], out[n, 3], out[n, 4], out[n, 5] = cost, 4, u, v, sign, r
                    n += 1
        out = out[:n]
        return out[np.argsort(out[:, 0] * 8 + out[:, 1], kind="mergesort")]  # stable by (cost, priority)
