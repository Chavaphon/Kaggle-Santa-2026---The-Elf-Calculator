"""Exam analysis: how many instructions serve only one target (its private cone)?

  python scripts/exam_cones.py submissions/exam_merge_public.csv [ids...]

A target's private cone = instructions whose results feed only that target (transitively).
Rebuilding a target more cheaply than its cone is the only way a single-target rewrite saves.
"""

import json
import sys
from collections import Counter

import _path  # noqa: F401
from elfcalc import load_puzzles, read_submission


def dag(p, prog):
    """Value-level DAG: per instruction (value, operand instruction indices or -1 for start)."""
    regs = [None] * p.registers
    src = [None] * p.registers  # instruction index that wrote the register, -1 = start value
    for k, v in enumerate(p.starting_values):
        regs[k], src[k] = v, -1
    nodes = []
    for n, (op, i, j, d) in enumerate(prog):
        a, b = regs[i], regs[j]
        v = {"+": a + b, "-": a - b, "*": a * b, "/": a // b if b else 0}[op]
        nodes.append((v, src[i], src[j]))
        regs[d], src[d] = v, n
    return nodes


def cones(p, prog):
    nodes = dag(p, prog)
    targets = set(p.missing_targets)
    first = {}
    for n, (v, _, _) in enumerate(nodes):
        if v in targets and v not in first:
            first[v] = n
    users = [set() for _ in nodes]
    for n, (_, a, b) in enumerate(nodes):
        for s in (a, b):
            if s >= 0:
                users[s].add(n)
    # owner(n) = set of targets whose first-hit instruction depends on n
    owner = [set() for _ in nodes]
    for t, n in first.items():
        stack = [n]
        seen = set()
        while stack:
            m = stack.pop()
            if m in seen:
                continue
            seen.add(m)
            owner[m].add(t)
            _, a, b = nodes[m]
            stack += [s for s in (a, b) if s >= 0]
    size = Counter()
    for n, o in enumerate(owner):
        if len(o) == 1:
            size[next(iter(o))] += 1
    shared = sum(1 for o in owner if len(o) > 1)
    dead = sum(1 for o in owner if not o)
    return [size[t] for t in first], shared, dead


P = load_puzzles(_path.ROOT / "data" / "puzzles.csv")
S = read_submission(sys.argv[1])
ids = sys.argv[2:] or list(P)
hist, tot_shared, tot_dead, tot = Counter(), 0, 0, 0
for pid in ids:
    prog = json.loads(S[pid])
    sizes, shared, dead = cones(P[pid], prog)
    hist.update(sizes)
    tot_shared += shared
    tot_dead += dead
    tot += len(prog)
print(f"puzzles {len(ids)}  instructions {tot}  shared {tot_shared}  dead {tot_dead}")
print("private cone size per target: " + "  ".join(f"{k}:{v}" for k, v in sorted(hist.items())))
