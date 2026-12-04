"""Run the standalone mixed-radix solver on every puzzle, validate, and write a submission.

  python scripts/solve_mixed.py                       # scored puzzles -> submissions/mixed.csv
  python scripts/solve_mixed.py --puzzles data/practice_puzzles.csv -o submissions/practice_mixed.csv
"""

import argparse
import time
from functools import partial
from multiprocessing import Pool

import _path  # noqa: F401
from elfcalc import load_puzzles, run_program, write_submission
from elfcalc.solvers import solve_mixed
from elfcalc.solvers.table import TABLES


def _solve(p, refine, tables):
    prog = solve_mixed(p, refine=refine, tables=tables)
    return p.id, prog, run_program(p, prog)  # validate every program before writing


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--puzzles", default=str(_path.ROOT / "data" / "puzzles.csv"))
    ap.add_argument("-o", "--out", default=str(_path.ROOT / "submissions" / "mixed.csv"))
    ap.add_argument("-j", "--jobs", type=int, default=None, help="worker processes (default: all cores)")
    ap.add_argument("--refine", type=int, default=4, help="(m, mode) configurations rebuilt with mixed radix")
    ap.add_argument("--tables", type=int, default=TABLES, help="per-puzzle tables with extras (0: fixed table)")
    args = ap.parse_args()

    puzzles = load_puzzles(args.puzzles)
    t0 = time.time()
    with Pool(args.jobs) as pool:
        results = pool.map(partial(_solve, refine=args.refine, tables=args.tables), list(puzzles.values()), chunksize=8)
    programs = {pid: prog for pid, prog, _ in results}
    total = sum(n for *_, n in results)
    write_submission(args.out, {pid: programs[pid] for pid in puzzles})
    print(f"wrote {args.out}  puzzles={len(programs)}  score={total:,}  ({time.time() - t0:.1f}s)")
