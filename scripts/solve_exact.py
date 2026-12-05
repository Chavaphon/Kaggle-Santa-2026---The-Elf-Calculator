"""Run the exact BFS solver, validate, and write the puzzles it solves (partial submission).

  python scripts/solve_exact.py                       # scored puzzles -> submissions/exact.csv
  python scripts/solve_exact.py --puzzles data/practice_puzzles.csv -o submissions/practice_exact.csv \
      --compare submissions/practice_reuse_v5.csv

Only solved puzzles are written; merge the file with scripts/merge.py (it keeps the shortest per id).
"""

import argparse
import time
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import _path  # noqa: F401
from elfcalc import load_puzzles, read_submission, run_program, write_submission
from elfcalc.solvers import solve_exact


def _solve(p, budget, max_limit):
    if max_limit is not None and p.value_limit > max_limit:
        return p.id, None, None
    prog = solve_exact(p, budget=budget)
    return p.id, prog, (run_program(p, prog) if prog is not None else None)  # validate before writing


if __name__ == "__main__":
    best = _path.ROOT / "submissions" / "best.csv"
    ap = argparse.ArgumentParser()
    ap.add_argument("--puzzles", default=str(_path.ROOT / "data" / "puzzles.csv"))
    ap.add_argument("-o", "--out", default=str(_path.ROOT / "submissions" / "exact.csv"))
    ap.add_argument("-j", "--jobs", type=int, default=None, help="worker processes (default: all cores)")
    ap.add_argument("--budget", type=float, default=10.0, help="seconds per puzzle before giving up")
    ap.add_argument("--max-limit", type=int, default=None, help="skip puzzles with a larger value_limit")
    ap.add_argument("--compare", default=str(best) if best.exists() else None,
                    help="submission to report savings against (default: submissions/best.csv)")
    args = ap.parse_args()

    puzzles = load_puzzles(args.puzzles)
    t0 = time.time()
    with Pool(args.jobs) as pool:
        results = pool.map(partial(_solve, budget=args.budget, max_limit=args.max_limit),
                           list(puzzles.values()), chunksize=1)
    solved = {pid: (prog, n) for pid, prog, n in results if prog is not None}
    write_submission(args.out, {pid: prog for pid, (prog, _) in solved.items()})
    total = sum(n for _, n in solved.values())
    print(f"wrote {args.out}  solved optimally {len(solved)}/{len(puzzles)}  "
          f"total={total:,}  ({time.time() - t0:.1f}s)")

    if args.compare and Path(args.compare).exists():
        cells = read_submission(args.compare)
        ref = {pid: run_program(puzzles[pid], cells[pid]) for pid in solved if pid in cells}
        saved = sum(ref[pid] - solved[pid][1] for pid in ref)
        print(f"vs {args.compare}: {sum(ref.values()):,} -> {sum(solved[pid][1] for pid in ref):,} "
              f"on {len(ref)} puzzles, saved {saved} instructions")
        for pid in ref:
            if solved[pid][1] < ref[pid]:
                print(f"  {pid}: {ref[pid]} -> {solved[pid][1]}")
