"""Mine puzzles for the hidden relations the generator used to build targets.

For each missing target ``t`` the *pool* is every other known value (starting values and the
other targets). ``r`` is a small residual (|r| <= R) and ``k`` a small multiplier (2..KMAX).

One step from known values (``DIRECT``):

  delta     t = u + r
  scale     t = u * k + r
  sum       t = u + v + r  or  u - v + r          (witness kind "sum" / "diff")
  product   t = u * v + r                         (u, v >= 2)

Via one hidden value h (h is never a target or starting value):

  two_step  t = h + v + r  or  v - h + r          h is one direct step from known values
                                                  (u*k, u+v, u-v, u*v), v in pool, v != 0
  hidden    t = h * k + r                         h divides (t_i - a) and (t_j - b) for two
                                                  targets, |a|, |b| <= A, h >= GMIN
  factor    t = h * k                             h = gcd(t_i, t_j) >= FGMIN, k unbounded

A hidden value is *anchored* when h itself is one direct relation away from the known values
(e.g. practice_0006: h = 327184 = target 327180 + 4, targets 17h and 70h).

Finders take ``pool`` as a sorted list. Every finder returns a ``Witness`` (or None) whose
``value()`` recomputes ``t``, so a solver can turn witnesses straight into instructions.
Everything here is stdlib only.
"""

from __future__ import annotations

import math
import random
from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass, field
from functools import lru_cache

from ..puzzle import Puzzle

DIRECT = ("delta", "scale", "sum", "product")
HIDDEN = ("two_step", "hidden", "factor")
RELATIONS = DIRECT + HIDDEN


@dataclass(frozen=True)
class Params:
    R: int = 1000          # max |residual|
    KMAX: int = 1000       # max small multiplier k
    A: int = 8             # max |shift| in the hidden-factor gcd sweep
    GMIN: int = 10_000     # min hidden factor (shifted sweep, k <= KMAX)
    FGMIN: int = 1000      # min exact shared factor (unshifted sweep, any k)
    table: int = 16        # constants <= table are treated as free (digit table)
    bits: float = 3.2      # baseline bits per instruction (cost model)


@dataclass(frozen=True)
class Witness:
    """t = value(). For two-step kinds, ``inner`` builds the hidden value ``u``."""

    kind: str  # delta | scale | sum | diff | product | hidden | two_step | two_step_neg
    t: int
    u: int
    v: int = 0  # second operand (signed for two_step), or the multiplier k for scale / hidden
    r: int = 0
    inner: "Witness | None" = None

    def value(self) -> int:
        k, u, v, r = self.kind, self.u, self.v, self.r
        if self.inner is not None and self.inner.value() != u:
            raise ValueError("inner witness does not build u")
        if k == "delta":
            return u + r
        if k in ("sum", "two_step"):
            return u + v + r
        if k == "diff":
            return u - v + r
        if k == "two_step_neg":
            return v - u + r
        if k in ("scale", "product", "hidden"):
            return u * v + r
        raise ValueError(k)

    @property
    def relation(self) -> str:
        return {"diff": "sum", "two_step_neg": "two_step"}.get(self.kind, self.kind)

    def __str__(self) -> str:
        r = f" {'+' if self.r >= 0 else '-'} {abs(self.r)}" if self.r else ""
        if self.kind == "two_step":
            body = f"({self.inner.u_expr()}) {'+' if self.v >= 0 else '-'} {abs(self.v)}"
        elif self.kind == "two_step_neg":
            body = f"{self.v} - ({self.inner.u_expr()})"
        else:
            body = self.u_expr()
        return f"{self.t} = {body}{r}  [{self.kind}]"

    def u_expr(self) -> str:
        """Expression for this witness's value without residual (used for nesting)."""
        op = {"delta": "", "sum": f" + {self.v}", "diff": f" - {self.v}"}.get(self.kind, f" * {self.v}")
        name = "h=" if self.kind == "hidden" else ""
        return f"{name}{self.u}{op}"


def _rank(w: Witness) -> tuple:
    return (abs(w.r) != 0, abs(w.r), abs(w.v))


def _best(ws):
    ws = [w for w in ws if w is not None]
    return min(ws, key=_rank) if ws else None


def _nearest(pool: list[int], x: int) -> int | None:
    """Element of sorted ``pool`` closest to x."""
    if not pool:
        return None
    i = bisect_left(pool, x)
    cands = pool[max(i - 1, 0) : i + 1]
    return min(cands, key=lambda v: abs(v - x))


# ---------------------------------------------------------------- direct relations


def find_delta(t: int, pool: list[int], p: Params) -> Witness | None:
    u = _nearest(pool, t)
    if u is not None and 0 < abs(t - u) <= p.R:
        return Witness("delta", t, u, 0, t - u)
    return None


def find_scale(t: int, pool: list[int], p: Params) -> Witness | None:
    best = None
    for u in pool:
        if u < 2 or 2 * u > t + p.R:
            continue
        k = (t + u // 2) // u
        r = t - k * u
        if 2 <= k <= p.KMAX and abs(r) <= p.R:
            best = _best([best, Witness("scale", t, u, k, r)])
    return best


def find_sum(t: int, pool: list[int], p: Params) -> Witness | None:
    best = None
    for u in pool:
        if u < t + p.R:  # t = u + v + r
            v = _nearest(pool, t - u)
            if v is not None and abs(t - u - v) <= p.R:
                best = _best([best, Witness("sum", t, max(u, v), min(u, v), t - u - v)])
        if u > t - p.R:  # t = u - v + r
            v = _nearest(pool, u - t)
            if v is not None and v < u and abs(t - u + v) <= p.R:
                best = _best([best, Witness("diff", t, u, v, t - u + v)])
    return best


def find_product(t: int, pool: list[int], p: Params) -> Witness | None:
    best = None
    for u in pool:
        if u < 2 or u * u > t + p.R:
            continue
        v = _nearest(pool, (t + u // 2) // u)
        if v is not None and v >= u and abs(t - u * v) <= p.R:
            best = _best([best, Witness("product", t, u, v, t - u * v)])
    return best


FINDERS = {"delta": find_delta, "scale": find_scale, "sum": find_sum, "product": find_product}


def find_direct(t: int, pool: list[int], p: Params) -> dict[str, Witness | None]:
    return {k: f(t, pool, p) for k, f in FINDERS.items()}


# ---------------------------------------------------------------- two-step (hidden intermediate)


def hidden_candidates(known: list[int], vmax: int, p: Params) -> tuple[list[int], dict[int, Witness]]:
    """Every value one exact step from ``known`` (u*k, u+v, u-v, u*v) up to vmax, with witness."""
    known_set = set(known)
    hmap: dict[int, Witness] = {}

    def add(w: Witness):
        if w.t not in known_set and 0 < w.t <= vmax and w.t not in hmap:
            hmap[w.t] = w

    for i, u in enumerate(known):
        for v in known[i:]:
            add(Witness("sum", u + v, v, u))
            if v > u:
                add(Witness("diff", v - u, v, u))
            if u >= 2:
                add(Witness("product", u * v, v, u))
    for u in known:
        if u < 2:
            continue
        for k in range(2, p.KMAX + 1):
            if u * k > vmax:
                break
            add(Witness("scale", u * k, u, k))
    return sorted(hmap), hmap


def _uses(w: Witness, t: int) -> bool:
    return w.u == t or (w.kind in ("sum", "diff", "product") and w.v == t)


def find_two_step(t: int, pool: list[int], hs: list[int], hmap: dict[int, Witness], p: Params) -> Witness | None:
    """t = h + v + r or v - h + r with h from ``hidden_candidates`` (not built from t itself)."""
    ws = find_two_steps(t, pool, hs, hmap, p, top=1)
    return ws[0] if ws else None


def find_two_steps(t: int, pool: list[int], hs: list[int], hmap: dict[int, Witness], p: Params,
                   top: int = 4) -> list[Witness]:
    """The ``top`` best two-step witnesses for t (at most one per outer operand and form)."""
    ws = []
    for v in pool:
        for kind, x in (("two_step", t - v), ("two_step", t + v), ("two_step_neg", v - t)):
            if x <= 0:
                continue
            # Closest h within R of x that is not built from t itself.
            i, j = bisect_left(hs, x - p.R), bisect_left(hs, x + p.R + 1)
            ok = [h for h in hs[i:j] if h != t and not _uses(hmap[h], t)]
            if not ok:
                continue
            h = min(ok, key=lambda h: abs(x - h))
            if kind == "two_step":  # t = h + sv + r with signed operand sv = +-v
                w = Witness(kind, t, h, t - x, x - h, hmap[h])
            else:
                w = Witness(kind, t, h, v, h - x, hmap[h])
            ws.append(w)
    ws.sort(key=_rank)  # stable: the first minimum is what _best would pick
    return ws[:top]


# ---------------------------------------------------------------- hidden shared factors


def hidden_factors(values, A: int, gmin: int, kmax: int) -> dict[int, list[tuple[int, int, int]]]:
    """Mine hidden values h with t_i = h*k_i + a, t_j = h*k_j + b for some pair of values.

    |a|, |b| <= A, h >= gmin, k <= kmax. Returns {h: [(t, k, r), ...]} listing members with
    k >= 2 (a member with k == 1 is h itself up to a small shift; it anchors h rather than
    being explained by it).
    """
    vals = sorted(set(values))
    shifts = range(-A, A + 1)
    out: dict[int, set] = defaultdict(set)
    gcd = math.gcd
    for i, x in enumerate(vals):
        xs = [(a, x - a) for a in shifts if x - a > 0]
        for y in vals[i + 1 :]:
            gm = max(gmin, (y - A) // kmax)
            ys = [(b, y - b) for b in shifts if y - b > 0]
            for a, xa in xs:
                if xa < gm:
                    continue
                for b, yb in ys:
                    g = gcd(xa, yb)
                    if g < gm:
                        continue
                    kx, ky = xa // g, yb // g
                    if kx > kmax or ky > kmax or (kx == 1 and ky == 1):
                        continue
                    for t, k, r in ((x, kx, a), (y, ky, b)):
                        if k >= 2:
                            out[g].add((t, k, r))
    return {h: sorted(m) for h, m in out.items()}


# ---------------------------------------------------------------- cost model


def const_cost(c: int, free: frozenset, p: Params) -> int:
    """Instructions to materialise a constant (heuristic: ~bits/instr from scratch)."""
    c = abs(c)
    if c == 0 or c <= p.table or c in free:
        return 0
    return math.ceil(c.bit_length() / p.bits)


def base_cost(t: int, p: Params) -> float:
    """Baseline-style cost of building t from scratch (~3.2 bits per instruction)."""
    return t.bit_length() / p.bits


def witness_cost(w: Witness, free: frozenset, p: Params, h_share: float = 0.0) -> float:
    tail = (1 + const_cost(w.r, free, p)) if w.r else 0
    if w.kind == "delta":
        return 1 + const_cost(w.r, free, p)
    if w.kind in ("scale", "hidden"):
        return 1 + const_cost(w.v, free, p) + tail + h_share
    if w.kind in ("two_step", "two_step_neg"):
        return witness_cost(w.inner, free, p) + 1 + tail
    return 1 + tail  # sum / diff / product


# ---------------------------------------------------------------- per puzzle


@dataclass
class TargetRecord:
    t: int
    rel: dict[str, Witness | None]
    any_direct: bool
    any_direct_earlier: bool
    hidden_anchor: Witness | None
    base: float
    best: Witness | None
    best_cost: float
    best_earlier_cost: float
    rel_cost: dict[str, float] = field(default_factory=dict)


@dataclass
class PuzzleResult:
    id: str
    family: str | None
    tier: str | None
    targets: dict[int, TargetRecord]
    hidden: dict[int, list[tuple[int, int, int]]]
    factors: dict[int, list[tuple[int, int, int]]]


def _group_index(groups, anchors, free, p):
    """{t: [(witness, anchor, per-member share of building h)]} for a hidden-factor sweep."""
    by_target = defaultdict(list)
    for h, members in groups.items():
        anchor = anchors[h]
        h_cost = witness_cost(anchor, free, p) if anchor else base_cost(h, p)
        for t, k, r in members:
            by_target[t].append((Witness("hidden", t, h, k, r), anchor, h_cost / len(members)))
    return by_target


def mine_puzzle(pz: Puzzle, p: Params = Params()) -> PuzzleResult:
    free = frozenset(pz.starting_values)
    known = sorted(set(pz.starting_values) | set(pz.targets))
    missing = sorted(pz.missing_targets)

    hidden = hidden_factors(missing, p.A, p.GMIN, p.KMAX)
    factors = hidden_factors(missing, 0, p.FGMIN, 1 << 64)
    anchors = {}
    for h in set(hidden) | set(factors):
        ws = find_direct(h, [v for v in known if v != h], p)
        anchors[h] = min((w for w in ws.values() if w), key=lambda w: witness_cost(w, free, p), default=None)
    idx = {"hidden": _group_index(hidden, anchors, free, p), "factor": _group_index(factors, anchors, free, p)}
    vmax = min(pz.value_limit, 2 * known[-1] + p.R)
    hs, hmap = hidden_candidates(known, vmax, p)

    recs = {}
    for t in missing:
        pool = [v for v in known if v != t]
        rel = find_direct(t, pool, p)
        rel["two_step"] = find_two_step(t, pool, hs, hmap, p)
        earlier = find_direct(t, [v for v in known if v < t], p)
        rel_cost = {k: witness_cost(w, free, p) for k, w in rel.items() if w}
        anchor = None
        for name in ("hidden", "factor"):
            rel[name] = None
            if idx[name][t]:
                w, a, share = min(idx[name][t], key=lambda e: (witness_cost(e[0], free, p, e[2]), e[1] is None))
                rel[name] = w
                rel_cost[name] = witness_cost(w, free, p, share)
                if name == "hidden":
                    anchor = a
        b = base_cost(t, p)
        best_k = min(rel_cost, key=rel_cost.get, default=None)
        e_costs = [witness_cost(w, free, p) for w in earlier.values() if w]
        recs[t] = TargetRecord(
            t=t,
            rel=rel,
            any_direct=any(rel[k] for k in DIRECT),
            any_direct_earlier=any(earlier.values()),
            hidden_anchor=anchor,
            base=b,
            best=rel[best_k] if best_k else None,
            best_cost=min(b, rel_cost[best_k]) if best_k else b,
            best_earlier_cost=min([b, *e_costs]),
            rel_cost=rel_cost,
        )
    return PuzzleResult(pz.id, pz.family, pz.design_tier, recs, hidden, factors)


def null_puzzle(pz: Puzzle, rng: random.Random) -> Puzzle:
    """Same puzzle with each target replaced by a uniform random integer in [t/2, 2t]."""
    out, seen = [], set(pz.starting_values)
    for t in pz.targets:
        lo, hi = max(1, (t + 1) // 2), max(1, min(2 * t, pz.value_limit))
        for _ in range(100):
            v = rng.randint(lo, hi)
            if v not in seen:
                break
        seen.add(v)
        out.append(v)
    return Puzzle(pz.id, pz.starting_values, tuple(sorted(out)), pz.value_limit, pz.registers,
                  pz.family, pz.design_tier, pz.lower_bound)


# ---------------------------------------------------------------- summaries


def summarize(results, by=("family",)) -> list[dict]:
    """Percent of missing targets explained per relation, grouped by result attributes.

    ``save_*`` columns: estimated % of the from-scratch cost saved (cost model above). The
    full-pool numbers ignore dependency cycles (upper bound); ``save_best_earlier`` only lets a
    target use starting values and smaller targets, so it is acyclic (direct relations only).
    """
    groups: dict[tuple, list[PuzzleResult]] = defaultdict(list)
    for res in results:
        groups[tuple(getattr(res, k) or "-" for k in by)].append(res)
    rows = []
    for key in sorted(groups):
        recs = [r for res in groups[key] for r in res.targets.values()]
        n = len(recs)
        if not n:
            continue
        base = sum(r.base for r in recs)
        pct = lambda c: 100 * sum(1 for r in recs if c(r)) / n  # noqa: E731
        row = dict(zip(by, key))
        row["puzzles"] = len(groups[key])
        row["targets"] = n
        for k in RELATIONS:
            row[k] = pct(lambda r, k=k: r.rel[k] is not None)
            row[f"save_{k}"] = 100 * sum(max(0.0, r.base - r.rel_cost[k]) for r in recs if k in r.rel_cost) / base
        row["any_direct"] = pct(lambda r: r.any_direct)
        row["any_direct_earlier"] = pct(lambda r: r.any_direct_earlier)
        row["two_step_only"] = pct(lambda r: r.rel["two_step"] is not None and not r.any_direct)
        row["hidden_anchored"] = pct(lambda r: r.hidden_anchor is not None and r.rel["hidden"] is not None)
        row["hidden_only"] = pct(lambda r: (r.rel["hidden"] or r.rel["factor"]) and not r.any_direct and not r.rel["two_step"])
        row["explained"] = pct(lambda r: r.best is not None)
        row["unexplained"] = 100 - row["explained"]
        row["save_best"] = 100 * sum(r.base - r.best_cost for r in recs) / base
        row["save_best_earlier"] = 100 * sum(r.base - r.best_earlier_cost for r in recs) / base
        rows.append(row)
    return rows


def markdown_table(rows: list[dict], cols: list[str], fmt: str = "{:.1f}") -> str:
    def cell(v):
        return fmt.format(v) if isinstance(v, float) else str(v)

    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(cell(r.get(c, "")) for c in cols) + " |" for r in rows]
    return "\n".join(lines)


# ---------------------------------------------------------------- smoothness


@lru_cache(maxsize=None)
def primes_upto(n: int) -> tuple[int, ...]:
    sieve = bytearray([1]) * (n + 1)
    sieve[:2] = b"\x00\x00"
    for i in range(2, math.isqrt(n) + 1):
        if sieve[i]:
            sieve[i * i :: i] = bytearray(len(sieve[i * i :: i]))
    return tuple(i for i, f in enumerate(sieve) if f)


def smooth_split(n: int, B: int = 10_000) -> tuple[int, int]:
    """n = smooth * cofactor, where smooth has every prime factor <= B."""
    smooth = 1
    for q in primes_upto(B):
        if q * q > n:
            break
        while n % q == 0:
            n //= q
            smooth *= q
    if 1 < n <= B:
        smooth, n = smooth * n, 1
    return smooth, n
