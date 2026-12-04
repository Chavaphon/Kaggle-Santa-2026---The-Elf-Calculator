"""Run the reuse solver on every puzzle, validate, and write a submission.

  python scripts/solve_reuse.py                       # scored puzzles -> submissions/reuse.csv
  python scripts/solve_reuse.py --puzzles data/practice_puzzles.csv -o submissions/practice_reuse.csv
  python scripts/solve_reuse.py --v4                   # reuse v4 (fixed digit table, no per-puzzle tables)
  python scripts/solve_reuse.py --v3                   # reuse v3 (Horner scratch, no mixed radix)
  python scripts/solve_reuse.py --v2                   # reuse v2 constructions (no hidden values)
  python scripts/solve_reuse.py --v2 --orders sorted   # reuse v1
"""

import argparse
import time
from functools import partial
from multiprocessing import Pool

import _path  # noqa: F401
from elfcalc import load_puzzles, run_program, write_submission
from elfcalc.solvers import solve_reuse
from elfcalc.solvers.reuse import ORDERS, REFINE, V2, V3, V4, V5
from elfcalc.solvers.table import TABLES


def _solve(p, orders, constructions, refine, tables):
    prog = solve_reuse(p, orders=orders, constructions=constructions, refine=refine, tables=tables)
    return p.id, prog, run_program(p, prog)  # validate every program before writing


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--puzzles", default=str(_path.ROOT / "data" / "puzzles.csv"))
    ap.add_argument("-o", "--out", default=str(_path.ROOT / "submissions" / "reuse.csv"))
    ap.add_argument("-j", "--jobs", type=int, default=None, help="worker processes (default: all cores)")
    ap.add_argument("--orders", nargs="+", choices=ORDERS, default=list(ORDERS), help="target orders to try")
    ap.add_argument("--v2", action="store_true", help="reuse v2 constructions only (no sum/scale/two-step/hidden)")
    ap.add_argument("--v3", action="store_true", help="reuse v3 (no mixed-radix scratch builds)")
    ap.add_argument("--v4", action="store_true", help="reuse v4 (fixed digit table, no per-puzzle table selection)")
    ap.add_argument("--refine", type=int, default=REFINE, help="(m, mode) configurations rebuilt with mixed radix")
    ap.add_argument("--tables", type=int, default=TABLES, help="per-puzzle tables with extras built in full (v5)")
    args = ap.parse_args()

    puzzles = load_puzzles(args.puzzles)
    t0 = time.time()
    with Pool(args.jobs) as pool:
        results = pool.map(partial(_solve, orders=tuple(args.orders), constructions=V2 if args.v2 else V3 if args.v3 else V4 if args.v4 else V5,
                                   refine=args.refine, tables=args.tables), list(puzzles.values()), chunksize=8)
    programs = {pid: prog for pid, prog, _ in results}
    total = sum(n for *_, n in results)
    write_submission(args.out, {pid: programs[pid] for pid in puzzles})
    print(f"wrote {args.out}  puzzles={len(programs)}  score={total:,}  ({time.time() - t0:.1f}s)")
