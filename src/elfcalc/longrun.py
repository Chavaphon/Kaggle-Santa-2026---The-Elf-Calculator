"""Long-budget runs (issue #11): beam search per puzzle, merged into the best submission.

A run works in passes. Pass p queues every puzzle whose best program is longer than its lower
bound (one instruction per missing target), largest gap first, and gives each a beam_solve
with seconds·2^p seconds and a mixed-radix budget of search_budget·4^p (the budget is what pays
most, see README). Workers run one puzzle per task.

State lives in runs/<name>/:
  results.jsonl   one line per finished task: pid, pass, len_before, len, secs, time, configs
                  (the ranked configurations, reused by later passes) and the program when it
                  improved the best. Appended and fsynced before the best CSV is rewritten, so a
                  crash loses at most the tasks in flight. A torn last line is cut off on load.
  progress.csv    time, elapsed_s, pass, done, queued, score, improvements (one row per task)
  run.log         the log lines (setup_logging)
  best_start.csv  copy of the best CSV when the run first started

The best CSV is only ever replaced (tmp file + os.replace) by a complete submission whose
programs all passed run_program, and a puzzle only changes for a strictly shorter program.
Before each write the file on disk is merged back in (shortest valid program per puzzle), so
another run or a manual merge.py in between is never undone. Relaunching the same command
resumes: improvements in results.jsonl are replayed, and the puzzles already recorded for the
current pass are skipped.
"""

from __future__ import annotations

import csv
import json
import logging
import os
import queue
import shutil
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from multiprocessing import Pool
from pathlib import Path

from .puzzle import Puzzle
from .solvers.beam import BRANCH, SEARCH_BUDGET, WIDTH, beam_solve, spec_from_json, spec_to_json
from .submission import encode_program, read_submission, write_submission
from .validate import InvalidProgram, run_program

log = logging.getLogger("elfcalc.longrun")

PROGRESS_HEADER = ["time", "elapsed_s", "pass", "done", "queued", "score", "improvements"]


@dataclass(frozen=True)
class Settings:
    seconds: float = 60.0  # per puzzle in pass 0 (soft: the build running at the deadline finishes)
    width: int = WIDTH
    branch: int = BRANCH
    search_budget: int = SEARCH_BUDGET

    def for_pass(self, p: int) -> tuple[float, int, int, int]:
        """(seconds, width, branch, search_budget) of pass p."""
        return self.seconds * 2**p, self.width, self.branch, self.search_budget * 4**p


def gap(puzzle: Puzzle, length: int) -> int:
    return length - len(puzzle.missing_targets)


def setup_logging(run_dir: Path) -> None:
    fmt = logging.Formatter("%(asctime)s %(message)s", "%Y-%m-%d %H:%M:%S")
    log.setLevel(logging.INFO)
    for h in (logging.FileHandler(run_dir / "run.log", encoding="utf-8"), logging.StreamHandler(sys.stdout)):
        h.setFormatter(fmt)
        log.addHandler(h)


# ---------------------------------------------------------------- best submission


class Best:
    """The best submission: {pid: (length, cell)} in memory, written atomically to `path`."""

    def __init__(self, path: Path, puzzles: dict[str, Puzzle]):
        self.path, self.puzzles = Path(path), puzzles
        cells = read_submission(self.path)
        if set(cells) != set(puzzles):
            raise ValueError(f"{self.path} must hold exactly the {len(puzzles)} puzzle ids")
        self.cells = {pid: cells[pid] for pid in puzzles}
        self.lens = {pid: run_program(puzzles[pid], cell) for pid, cell in self.cells.items()}

    @property
    def score(self) -> int:
        return sum(self.lens.values())

    def offer(self, pid: str, cell: str) -> bool:
        """Take cell if it is valid and strictly shorter than the current best of pid."""
        try:
            n = run_program(self.puzzles[pid], cell)
        except InvalidProgram as e:
            log.warning(f"rejected invalid program for {pid}: {e}")
            return False
        if n >= self.lens[pid]:
            return False
        self.cells[pid], self.lens[pid] = cell, n
        return True

    def _merge_disk(self) -> int:
        """Take shorter valid programs from the file on disk (written by someone else)."""
        try:
            disk = read_submission(self.path)
        except (OSError, ValueError):
            return 0
        return sum(self.offer(pid, cell) for pid, cell in disk.items()
                   if pid in self.cells and cell != self.cells[pid])

    def save(self) -> None:
        if n := self._merge_disk():
            log.info(f"took {n} shorter program(s) from {self.path} written outside this run")
        tmp = self.path.with_name(self.path.name + ".tmp")
        write_submission(tmp, self.cells)
        for attempt in range(5):  # Windows: the target may be open in another program
            try:
                os.replace(tmp, self.path)
                return
            except PermissionError:
                time.sleep(0.5 * (attempt + 1))
        log.warning(f"could not replace {self.path} (in use?); retrying at the next improvement")


# ---------------------------------------------------------------- results log


class Results:
    """Append-only JSON lines, fsynced per record."""

    def __init__(self, path: Path):
        self.path = Path(path)

    def load(self) -> list[dict]:
        if not self.path.exists():
            return []
        data = self.path.read_bytes()
        if data and not data.endswith(b"\n"):  # torn last write: cut it so appends stay valid
            keep = data.rfind(b"\n") + 1
            log.warning(f"{self.path}: dropping a torn last line ({len(data) - keep} bytes)")
            with open(self.path, "r+b") as f:
                f.truncate(keep)
            data = data[:keep]
        out = []
        for line in data.decode("utf-8").splitlines():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                log.warning(f"{self.path}: skipping a bad line")
        return out

    def append(self, rec: dict) -> None:
        with open(self.path, "a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(rec, separators=(",", ":")) + "\n")
            f.flush()
            os.fsync(f.fileno())


# ---------------------------------------------------------------- worker


def solve_task(task) -> tuple:
    """Worker: (puzzle, (seconds, width, branch, budget), configs or None) ->
    (pid, cell or None, length or None, configs, secs, error or None)."""
    puzzle, (seconds, width, branch, budget), configs = task
    t0 = time.monotonic()
    try:
        specs = None if configs is None else [spec_from_json(c) for c in configs]
        prog, specs = beam_solve(puzzle, seconds, width, branch, budget, specs)
        cell = None if prog is None else encode_program(prog)
        n = None if cell is None else run_program(puzzle, cell)
        return puzzle.id, cell, n, [spec_to_json(s) for s in specs], time.monotonic() - t0, None
    except Exception as e:  # noqa: BLE001 - one bad puzzle must not stop an overnight run
        return puzzle.id, None, None, configs, time.monotonic() - t0, f"{type(e).__name__}: {e}"


# ---------------------------------------------------------------- run


def run(puzzles: dict[str, Puzzle], best_path: Path, run_dir: Path, settings: Settings = Settings(),
        hours: float | None = None, jobs: int | None = None, passes: int | None = None) -> int:
    """Run passes until `hours` are used up (no new task starts after that), `passes` passes
    are done, or every puzzle reaches its lower bound. Returns the final score."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    best_path = Path(best_path)
    if not best_path.exists():
        raise SystemExit(f"{best_path} not found: build it first, e.g. "
                         f"python scripts/merge.py data/sample_submission.csv submissions/*.csv -o {best_path}")
    best = Best(best_path, puzzles)
    if not (run_dir / "best_start.csv").exists():
        shutil.copy2(best_path, run_dir / "best_start.csv")

    results = Results(run_dir / "results.jsonl")
    records = results.load()
    replayed = sum(best.offer(r["pid"], r["program"]) for r in records
                   if r.get("program") and r["pid"] in puzzles)
    if replayed:
        best.save()
    configs = {r["pid"]: r["configs"] for r in records if r.get("configs")}
    done = {(r["pass"], r["pid"]) for r in records}
    log.info(f"start  score={best.score:,}  records={len(records)}  replayed={replayed}  {settings}")

    progress_path = run_dir / "progress.csv"
    new_progress = not progress_path.exists()
    t_start = time.monotonic()
    stop_at = None if hours is None else t_start + hours * 3600
    improvements = 0
    pool = Pool(jobs) if jobs != 1 else None
    try:
        with open(progress_path, "a", newline="", encoding="utf-8") as pf:
            prog_w = csv.writer(pf, lineterminator="\n")
            if new_progress:
                prog_w.writerow(PROGRESS_HEADER)
            p = 0
            while passes is None or p < passes:
                open_ids = sorted((pid for pid in puzzles if gap(puzzles[pid], best.lens[pid]) > 0),
                                  key=lambda pid: (-gap(puzzles[pid], best.lens[pid]), pid))
                if not open_ids:
                    log.info("every puzzle is at its lower bound")
                    break
                queue_ids = [pid for pid in open_ids if (p, pid) not in done]
                if not queue_ids:
                    p += 1
                    continue
                params = settings.for_pass(p)
                n_done = len(open_ids) - len(queue_ids)
                log.info(f"pass {p}: {len(queue_ids)} puzzle(s) queued ({n_done} done earlier)  "
                         f"seconds={params[0]:g} width={params[1]} branch={params[2]} budget={params[3]:,}")
                tasks = ((puzzles[pid], params, configs.get(pid)) for pid in queue_ids)
                for res in _execute(pool, tasks, jobs, stop_at):
                    pid, cell, n, cfg, secs, err = res
                    before = best.lens[pid]
                    improved = cell is not None and best.offer(pid, cell)
                    rec = {"pid": pid, "pass": p, "len_before": before, "len": n, "secs": round(secs, 1),
                           "time": datetime.now().isoformat(timespec="seconds"), "configs": cfg}
                    if improved:
                        rec["program"] = cell
                    if err:
                        rec["error"] = err
                    results.append(rec)  # durable before the CSV changes
                    if improved:
                        best.save()
                        improvements += 1
                    if cfg:
                        configs[pid] = cfg
                    done.add((p, pid))
                    n_done += 1
                    mark = f"{before} -> {n} ({n - before:+d})" if improved else f"{before} (got {n})"
                    log.info(f"[pass {p} {n_done}/{len(open_ids)}] {pid} {mark}  {secs:.0f}s  "
                             f"score={best.score:,}" + (f"  ERROR {err}" if err else ""))
                    prog_w.writerow([rec["time"], round(time.monotonic() - t_start), p, n_done,
                                     len(open_ids), best.score, improvements])
                    pf.flush()
                if stop_at is not None and time.monotonic() >= stop_at:
                    log.info("time budget used up")
                    break
                p += 1
    except KeyboardInterrupt:
        log.info("interrupted: finished puzzles are saved; relaunch the same command to resume")
        if pool is not None:
            pool.terminate()
            pool = None
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    log.info(f"end  score={best.score:,}  improvements={improvements}")
    return best.score


def _execute(pool, tasks, jobs, stop_at):
    """Yield results as tasks finish, keeping at most one task per worker in flight and
    starting none after stop_at. Inline when pool is None."""
    if pool is None:
        for t in tasks:
            if stop_at is not None and time.monotonic() >= stop_at:
                return
            yield solve_task(t)
        return
    done: queue.Queue = queue.Queue()
    width = jobs or os.cpu_count() or 1
    in_flight = 0
    tasks = iter(tasks)
    exhausted = False
    while True:
        while not exhausted and in_flight < width and (stop_at is None or time.monotonic() < stop_at):
            t = next(tasks, None)
            if t is None:
                exhausted = True
                break
            pool.apply_async(solve_task, (t,), callback=done.put,
                             error_callback=lambda e: done.put(e))
            in_flight += 1
        if in_flight == 0:
            return
        while True:
            try:  # a timeout keeps Ctrl+C responsive on Windows
                res = done.get(timeout=1.0)
                break
            except queue.Empty:
                continue
        in_flight -= 1
        if isinstance(res, BaseException):
            log.warning(f"worker failed: {res!r}")
            continue
        yield res
