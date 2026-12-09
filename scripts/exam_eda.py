"""Exam EDA (2026-12-09): features of all 1,000 scored puzzles vs. the public frontier.

  python scripts/exam_eda.py PUBLIC_DIR [--ours submissions/best.csv] [--out runs/exam/eda.csv]

PUBLIC_DIR holds one sub-folder per public notebook output (submission*.csv), downloaded at the
start of the exam with `kaggle kernels output`. For every puzzle it records size features, the
lower bound (missing targets), the shortest public length, how much the public notebooks disagree
(a proxy for puzzles that are still moving), and our own solver's length.
"""

import argparse
import csv
import math
from pathlib import Path

import numpy as np

import _path  # noqa: F401
from elfcalc import load_puzzles, read_submission, run_program

ASSIGNED = [f"scored_{n:04d}" for n in (40, 98, 108, 154, 234, 248, 260, 261, 315, 323, 410, 434,
                                         489, 503, 544, 576, 585, 713, 765, 863)]

ap = argparse.ArgumentParser()
ap.add_argument("public_dir")
ap.add_argument("--ours", default=str(_path.ROOT / "submissions" / "best.csv"))
ap.add_argument("--puzzles", default=str(_path.ROOT / "data" / "puzzles.csv"))
ap.add_argument("--out", default=str(_path.ROOT / "runs" / "exam" / "eda.csv"))
args = ap.parse_args()

puzzles = load_puzzles(args.puzzles)
pub_files = sorted(Path(args.public_dir).glob("*/submission*.csv"))
pub = {}
for f in pub_files:
    lens = {}
    for pid, cell in read_submission(f).items():
        if pid in puzzles:
            lens[pid] = run_program(puzzles[pid], cell)
    pub[f.parent.name + "/" + f.name] = lens
ours = {pid: run_program(puzzles[pid], c) for pid, c in read_submission(args.ours).items() if pid in puzzles}

rows = []
for pid, p in puzzles.items():
    miss = sorted(p.missing_targets)
    lb = len(miss)
    bits = [math.log2(t) for t in miss] or [0.0]
    gaps = np.diff([0] + miss) if miss else np.array([0])
    publens = [d[pid] for d in pub.values() if pid in d]
    best_pub = min(publens)
    # share of missing targets within +-max(start) of another target or of a start value: reuse structure
    near = 0
    m = max(p.starting_values)
    for i, t in enumerate(miss):
        others = miss[:i] + miss[i + 1:]
        if any(abs(t - o) <= 64 * m for o in others):
            near += 1
    rows.append(dict(
        id=pid, assigned=int(pid in ASSIGNED),
        n_start=len(p.starting_values), max_start=m, n_targets=len(p.targets), lower_bound=lb,
        limit_bits=round(math.log2(p.value_limit), 1), mean_target_bits=round(float(np.mean(bits)), 1),
        sum_target_bits=round(float(np.sum(bits)), 0),
        near_dup_share=round(near / lb, 2) if lb else 0.0,
        public_best=best_pub, public_worst=max(publens), public_spread=max(publens) - best_pub,
        public_per_target=round(best_pub / lb, 2) if lb else 0.0,
        public_bits_per_instr=round(float(np.sum(bits)) / best_pub, 2) if best_pub else 0.0,
        ours=ours.get(pid), ours_minus_public=(ours.get(pid) or 0) - best_pub,
        slack=best_pub - lb,
    ))

out = Path(args.out)
out.parent.mkdir(parents=True, exist_ok=True)
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

# ------------------------------------------------------------------ summaries
A = {k: np.array([r[k] for r in rows], dtype=float) for k in rows[0] if k != "id"}
print(f"public files: {len(pub_files)}  totals: " + ", ".join(f"{k.split('/')[0][:28]}={sum(v.values()):,}" for k, v in pub.items()))
print(f"public best-of total {int(A['public_best'].sum()):,}   ours {int(A['ours'].sum()):,}   lower bound {int(A['lower_bound'].sum()):,}")
print(f"puzzles where public notebooks disagree: {int((A['public_spread'] > 0).sum())}  (sum spread {int(A['public_spread'].sum())})")

# simple clustering: k-means on standardized features
feat = np.column_stack([A["lower_bound"], A["limit_bits"], A["mean_target_bits"], A["n_start"], A["near_dup_share"]])
Z = (feat - feat.mean(0)) / (feat.std(0) + 1e-9)
rng = np.random.default_rng(0)
best_inertia, labels = None, None
for _ in range(10):
    C = Z[rng.choice(len(Z), 5, replace=False)]
    for _ in range(100):
        lab = np.argmin(((Z[:, None, :] - C[None]) ** 2).sum(-1), axis=1)
        C2 = np.array([Z[lab == k].mean(0) if (lab == k).any() else C[k] for k in range(5)])
        if np.allclose(C2, C):
            break
        C = C2
    inertia = ((Z - C[lab]) ** 2).sum()
    if best_inertia is None or inertia < best_inertia:
        best_inertia, labels = inertia, lab
order = np.argsort([A["public_per_target"][labels == k].mean() for k in range(5)])
remap = {int(k): i for i, k in enumerate(order)}
labels = np.array([remap[int(k)] for k in labels])
print("\nclusters (k-means, 5, on lower bound / limit bits / target bits / #starts / near-dup share):")
print(f"{'c':>2} {'n':>4} {'lb':>5} {'limbits':>7} {'tbits':>6} {'starts':>6} {'neardup':>7} {'pub/tgt':>7} {'bits/ins':>8} {'spread>0':>8} {'ours/pub':>8} {'assigned':>8}")
for k in range(5):
    s = labels == k
    print(f"{k:>2} {s.sum():>4} {A['lower_bound'][s].mean():5.1f} {A['limit_bits'][s].mean():7.1f} {A['mean_target_bits'][s].mean():6.1f} "
          f"{A['n_start'][s].mean():6.1f} {A['near_dup_share'][s].mean():7.2f} {A['public_per_target'][s].mean():7.2f} "
          f"{A['public_bits_per_instr'][s].mean():8.2f} {(A['public_spread'][s] > 0).mean():8.2f} "
          f"{(A['ours'][s] / A['public_best'][s]).mean():8.2f} {int(A['assigned'][s].sum()):>8}")

for r, lab in zip(rows, labels):
    r["cluster"] = int(lab)
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

print("\ncorrelation with public_spread (still-moving proxy):")
for k in ("lower_bound", "limit_bits", "mean_target_bits", "n_start", "near_dup_share", "public_per_target", "public_bits_per_instr", "slack"):
    c = np.corrcoef(A[k], A["public_spread"])[0, 1]
    print(f"  {k:22s} {c:+.2f}")

print("\nassigned puzzles:")
print(f"{'id':12s} {'c':>2} {'lb':>4} {'pub':>5} {'spread':>6} {'pub/tgt':>7} {'bits/ins':>8} {'ours':>5} {'slack':>5}")
for r in rows:
    if r["assigned"]:
        print(f"{r['id']:12s} {r['cluster']:>2} {r['lower_bound']:>4} {r['public_best']:>5} {r['public_spread']:>6} {r['public_per_target']:>7} "
              f"{r['public_bits_per_instr']:>8} {r['ours']:>5} {r['slack']:>5}")
print(f"\nwrote {out}")
