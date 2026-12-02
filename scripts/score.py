"""Validate a submission locally and print its score.

  python scripts/score.py submissions/baseline.csv
  python scripts/score.py my_practice.csv --puzzles data/practice_puzzles.csv --partial
"""

import argparse
from collections import defaultdict

import _path  # noqa: F401
from elfcalc import load_puzzles, validate_submission

ap = argparse.ArgumentParser()
ap.add_argument("submission")
ap.add_argument("--puzzles", default=str(_path.ROOT / "data" / "puzzles.csv"))
ap.add_argument("--partial", action="store_true", help="allow a subset of ids (not valid on Kaggle)")
args = ap.parse_args()

puzzles = load_puzzles(args.puzzles)
lengths = validate_submission(args.submission, puzzles, require_all=not args.partial)
total = sum(lengths.values())
lb = sum(len(puzzles[p].missing_targets) for p in lengths)
print(f"VALID  puzzles={len(lengths)}  score={total:,}  (lower bound {lb:,}, ratio {total / max(lb, 1):.2f})")

fams = defaultdict(lambda: [0, 0, 0])
for pid, n in lengths.items():
    fam = puzzles[pid].family
    if fam:
        f = fams[(fam, puzzles[pid].design_tier)]
        f[0] += 1; f[1] += n; f[2] += len(puzzles[pid].missing_targets)
for (fam, tier), (cnt, n, b) in sorted(fams.items()):
    print(f"  {fam:15s} {tier:7s} n={cnt:4d}  score={n:8,}  lb={b:7,}  ratio={n / max(b, 1):.2f}")
