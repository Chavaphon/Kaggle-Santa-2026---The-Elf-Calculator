"""Keep the shortest valid program per puzzle across several submissions.

  python scripts/merge.py data/sample_submission.csv submissions/*.csv -o submissions/best.csv
"""

import argparse

import _path  # noqa: F401
from elfcalc import InvalidProgram, load_puzzles, read_submission, run_program, write_submission

ap = argparse.ArgumentParser()
ap.add_argument("inputs", nargs="+")
ap.add_argument("-o", "--out", required=True)
ap.add_argument("--puzzles", default=str(_path.ROOT / "data" / "puzzles.csv"))
args = ap.parse_args()

puzzles = load_puzzles(args.puzzles)
best: dict[str, tuple[int, str, str]] = {}
for path in args.inputs:
    for pid, cell in read_submission(path).items():
        if pid not in puzzles:
            continue
        try:
            n = run_program(puzzles[pid], cell)
        except InvalidProgram as e:
            print(f"skip invalid {path}: {e}")
            continue
        if pid not in best or n < best[pid][0]:
            best[pid] = (n, cell, path)

missing = set(puzzles) - set(best)
if missing:
    raise SystemExit(f"no valid program for {len(missing)} puzzle(s), e.g. {sorted(missing)[:3]}")
write_submission(args.out, {pid: best[pid][1] for pid in puzzles})
wins = {}
for _, _, src in best.values():
    wins[src] = wins.get(src, 0) + 1
print(f"wrote {args.out}  score={sum(v[0] for v in best.values()):,}")
for src, w in sorted(wins.items(), key=lambda x: -x[1]):
    print(f"  {w:4d} puzzles from {src}")
