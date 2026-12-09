"""Exam improver (2026-12-09): rebuild one target's private cone with fewer instructions.

  python scripts/exam_cone_rebuild.py IN.csv OUT.csv [--ids ids.txt] [-j 16] [--rounds 3]

For each target T of a program, its private cone = the instructions that only T depends on.
Remove the cone; search a cheaper derivation of T from every value left in the program
(starting values + shared nodes) in 1, 2 or 3 instructions:
    a∘b,  (a∘b)∘c,  c∘(a∘b),  (a∘b)∘(c∘d),  ((a∘b)∘c)∘d
(meet in the middle: all a∘b in a dict, then one lookup per partner and per needed value).
The new nodes go right after their last operand; registers are re-allocated greedily by
liveness. A rewrite is kept only if `run_program` accepts it and it is strictly shorter.
"""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor

import _path  # noqa: F401
from elfcalc import InvalidProgram, load_puzzles, read_submission, run_program, write_submission


def apply(op, a, b):
    if op == "+":
        return a + b
    if op == "-":
        return a - b
    if op == "*":
        return a * b
    return a // b if b and a % b == 0 else 0


def decode(p, prog):
    """nodes[n] = (value, op, x, y) with x/y = node index, or -1-k for starting value k."""
    regs, src = [None] * p.registers, [None] * p.registers
    for k, v in enumerate(p.starting_values):
        regs[k], src[k] = v, -1 - k
    nodes = []
    for op, i, j, d in prog:
        v = apply(op, regs[i], regs[j])
        nodes.append((v, op, src[i], src[j]))
        regs[d], src[d] = v, len(nodes) - 1
    return nodes


def allocate(p, nodes):
    """Greedy register allocation of a topologically ordered node list. None if > registers."""
    nstart = len(p.starting_values)
    last = {}
    for n, (_, _, x, y) in enumerate(nodes):
        last[x] = n
        last[y] = n
    reg_of = {-1 - k: k for k in range(nstart)}
    free = [r for r in range(p.registers - 1, nstart - 1, -1)]
    for k in range(nstart):  # starting values never read can be overwritten at once
        if -1 - k not in last:
            free.append(k)
    prog = []
    for n, (_, op, x, y) in enumerate(nodes):
        i, j = reg_of[x], reg_of[y]
        for s in {x, y}:
            if last.get(s) == n:
                free.append(reg_of[s])
        if not free:
            return None
        d = free.pop()
        prog.append([op, i, j, d])
        reg_of[n] = d
        if n not in last:  # never read: its register is free again right away
            free.append(d)
    return prog


def owners(p, nodes):
    targets = p.missing_targets
    first = {}
    for n, (v, *_) in enumerate(nodes):
        if v in targets and v not in first:
            first[v] = n
    own = [set() for _ in nodes]
    for t, n in first.items():
        stack, seen = [n], set()
        while stack:
            m = stack.pop()
            if m in seen or m < 0:
                continue
            seen.add(m)
            own[m].add(t)
            stack += [nodes[m][2], nodes[m][3]]
    return first, own


def pair_table(vals, limit):
    """{value: (op, a, b)} for one instruction over the pool (keys = pool ids)."""
    S = {}
    items = list(vals.items())
    for ia, (ka, a) in enumerate(items):
        for kb, b in items[ia:]:
            for op, v in (("+", a + b), ("*", a * b)):
                if 0 < v <= limit and v not in S:
                    S[v] = (op, ka, kb)
            for (x, kx), (y, ky) in (((a, ka), (b, kb)), ((b, kb), (a, ka))):
                if x > y and x - y not in S:
                    S[x - y] = ("-", kx, ky)
                if y and x % y == 0 and x // y not in S:
                    S[x // y] = ("/", kx, ky)
    return S


def needed(T, c, limit):
    """(op, s, c-side) such that s op c == T or c op s == T, for all ops: yields (s, op, s_first)."""
    out = [(T - c, "+", True), (T + c, "-", True)]  # s + c, s - c
    if c > T:
        out.append((c - T, "-", False))  # c - s
    if T % c == 0:
        out.append((T // c, "*", True))  # s * c
    if T * c <= limit:
        out.append((T * c, "/", True))  # s / c
    if c % T == 0:
        out.append((c // T, "/", False))  # c / s
    return [(s, op, f) for s, op, f in out if 0 < s <= limit]


def search(T, vals, S, limit, max_cost):
    """Cheapest derivation of T (list of (op, x, y) with x/y pool ids or ('new', k))."""
    if max_cost >= 1 and T in S:
        op, a, b = S[T]
        return [(op, a, b)]
    if max_cost >= 2:
        for kc, c in vals.items():
            for s, op, sf in needed(T, c, limit):
                if s in S:
                    o2, a, b = S[s]
                    return [(o2, a, b), (op, ("new", 0), kc) if sf else (op, kc, ("new", 0))]
    if max_cost >= 3:
        for s1, (o1, a, b) in S.items():  # (a∘b) ∘ (c∘d)
            for s2, op, sf in needed(T, s1, limit):
                if s2 in S:
                    o2, c, d = S[s2]
                    last = (op, ("new", 1), ("new", 0)) if sf else (op, ("new", 0), ("new", 1))
                    return [(o1, a, b), (o2, c, d), last]
        for kd, dv in vals.items():  # ((a∘b)∘c)∘d
            for u, op, uf in needed(T, dv, limit):
                for kc, c in vals.items():
                    for s, o2, sf in needed(u, c, limit):
                        if s in S:
                            o1, a, b = S[s]
                            mid = (o2, ("new", 0), kc) if sf else (o2, kc, ("new", 0))
                            last = (op, ("new", 1), kd) if uf else (op, kd, ("new", 1))
                            return [(o1, a, b), mid, last]
    if max_cost >= 4:  # any 3-instruction derivation of u, then u∘e
        for ke, e in vals.items():
            for u, op, uf in needed(T, e, limit):
                inner = search(u, vals, S, limit, 3)
                if inner is not None:
                    h = ("new", len(inner) - 1)
                    return inner + [(op, h, ke) if uf else (op, ke, h)]
    return None


def improve(p, prog, deadline):
    nodes = decode(p, prog)
    first, own = owners(p, nodes)
    order = sorted(first, key=lambda t: -sum(1 for o in own if o == {t}))
    for T in order:
        if time.time() > deadline:
            break
        cone = {n for n, o in enumerate(own) if o == {T}}
        k = len(cone)
        if k < 2:
            continue
        keep = [n for n in range(len(nodes)) if n not in cone]
        vals = {-1 - i: v for i, v in enumerate(p.starting_values)}
        vals.update({n: nodes[n][0] for n in keep})
        S = pair_table(vals, p.value_limit)
        der = search(T, vals, S, p.value_limit, min(MAX_DEPTH, k - 1))
        if der is None:
            continue
        # rebuild the node list: keep order, insert the new chain after its last operand
        def pos(ref):
            return -1 if ref < 0 else keep.index(ref)
        operand_pos = [pos(x) for step in der for x in step[1:] if not isinstance(x, tuple)]
        at = max(operand_pos) + 1
        seq = keep[:at] + [("new", i) for i in range(len(der))] + keep[at:]
        index = {ref: i for i, ref in enumerate(seq)}
        new_nodes = []
        for ref in seq:
            if isinstance(ref, tuple):
                op, x, y = der[ref[1]]
                v = 0
            else:
                v, op, x, y = nodes[ref]
            fx = x if (not isinstance(x, tuple) and x < 0) else index[x]
            fy = y if (not isinstance(y, tuple) and y < 0) else index[y]
            new_nodes.append((v, op, fx, fy))
        cand = allocate(p, new_nodes)
        if cand is None:
            continue
        try:
            n = run_program(p, cand)
        except InvalidProgram:
            continue
        if n < len(prog):
            return cand, T, k, len(der)
    return None


MAX_DEPTH = 3


def work(task):
    global MAX_DEPTH
    p, cell, secs, rounds, MAX_DEPTH = task
    prog = json.loads(cell)
    start, log = len(prog), []
    deadline = time.time() + secs
    for _ in range(rounds):
        r = improve(p, prog, deadline)
        if r is None:
            break
        prog, T, k, c = r
        log.append(f"T={T} cone {k} -> {c}")
    return p.id, json.dumps(prog, separators=(",", ":")), start, len(prog), log


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("inp")
    ap.add_argument("out")
    ap.add_argument("--ids")
    ap.add_argument("-j", "--jobs", type=int, default=16)
    ap.add_argument("--seconds", type=float, default=300)
    ap.add_argument("--rounds", type=int, default=20)
    ap.add_argument("--depth", type=int, default=3, help="max instructions of a rebuilt target (3 or 4)")
    a = ap.parse_args()
    P = load_puzzles(_path.ROOT / "data" / "puzzles.csv")
    sub = read_submission(a.inp)
    ids = [l.strip() for l in open(a.ids) if l.strip()] if a.ids else list(P)
    out = dict(sub)
    saved = 0
    t0 = time.time()
    with ProcessPoolExecutor(a.jobs) as ex:
        for pid, cell, before, after, log in ex.map(work, [(P[i], sub[i], a.seconds, a.rounds, a.depth) for i in ids]):
            if after < before:
                out[pid] = cell
                saved += before - after
                print(f"{pid}: {before} -> {after}  " + "; ".join(log), flush=True)
    write_submission(a.out, {pid: out[pid] for pid in P})
    print(f"saved {saved} instructions on {len(ids)} puzzles in {time.time() - t0:.0f}s -> {a.out}")
