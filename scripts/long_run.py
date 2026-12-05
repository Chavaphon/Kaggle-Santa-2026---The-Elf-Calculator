"""Long-budget beam search run, merged into the best submission as it goes (issue #11).

  python scripts/long_run.py --hours 8                     # scored puzzles, updates submissions/best.csv
  python scripts/long_run.py --hours 8 --name overnight    # state in runs/overnight/
  python scripts/long_run.py --puzzles data/practice_puzzles.csv --best submissions/practice_best.csv \\
      --name practice --hours 0.25 --seconds 20

Relaunch the same command to resume after an interruption (Ctrl+C, crash, reboot).
See src/elfcalc/longrun.py for the state files and the guarantees on the best CSV.
"""

import argparse

import _path  # noqa: F401
from elfcalc import load_puzzles
from elfcalc.longrun import Settings, run, setup_logging
from elfcalc.solvers.beam import BRANCH, SEARCH_BUDGET, WIDTH

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--puzzles", default=str(_path.ROOT / "data" / "puzzles.csv"))
    ap.add_argument("--best", default=str(_path.ROOT / "submissions" / "best.csv"),
                    help="best submission: read at start, replaced on every improvement")
    ap.add_argument("--name", default="default", help="state directory runs/<name>/")
    ap.add_argument("--hours", type=float, default=None,
                    help="wall clock after which no new puzzle starts (default: until Ctrl+C or --passes)")
    ap.add_argument("--passes", type=int, default=None, help="stop after this many passes")
    ap.add_argument("--seconds", type=float, default=Settings.seconds, help="per puzzle in pass 0 (×2 per pass)")
    ap.add_argument("--width", type=int, default=WIDTH, help="start beam width (×4 while time is left)")
    ap.add_argument("--branch", type=int, default=BRANCH, help="next targets tried per beam node")
    ap.add_argument("--search-budget", type=int, default=SEARCH_BUDGET,
                    help="mixed-radix expansions per value in pass 0 (×4 per pass)")
    ap.add_argument("-j", "--jobs", type=int, default=None, help="worker processes (default: all cores)")
    args = ap.parse_args()

    run_dir = _path.ROOT / "runs" / args.name
    run_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(run_dir)
    run(load_puzzles(args.puzzles), args.best, run_dir,
        Settings(args.seconds, args.width, args.branch, args.search_budget),
        hours=args.hours, jobs=args.jobs, passes=args.passes)
