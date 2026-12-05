import json
import random

import pytest

from elfcalc import Puzzle, read_submission, run_program, validate_submission, write_submission
from elfcalc import longrun
from elfcalc.longrun import Best, Results, Settings, gap, run
from elfcalc.solvers import solve_reuse
from elfcalc.submission import encode_program


def _puzzles(n=5):
    rng = random.Random(11)
    out = {}
    for k in range(n):
        limit = 2**40
        starts = tuple(rng.randint(2, 50) for _ in range(2))
        targets = tuple(sorted({rng.randint(1000, limit) for _ in range(3 + 2 * k)}))
        out[f"p{k}"] = Puzzle(f"p{k}", starts, targets, limit)
    return out


@pytest.fixture
def setup(tmp_path, monkeypatch):
    """Best CSV = padded reuse programs; the fake beam returns the reuse program (shorter) for
    even puzzles, a longer one for odd puzzles, and logs the order of its calls."""
    puzzles = _puzzles()
    short = {pid: solve_reuse(p, max_m=8, refine=1, tables=0) for pid, p in puzzles.items()}
    # Padding after the last target keeps a program valid: x / x = 1 into r0.
    base = {pid: short[pid] + [["/", 0, 0, 0]] * (2 + 3 * (k % 3)) for k, pid in enumerate(puzzles)}
    best_path = tmp_path / "best.csv"
    write_submission(best_path, base)
    calls = []

    def fake_beam(puzzle, seconds, width, branch, budget, specs):
        calls.append(puzzle.id)
        k = int(puzzle.id[1:])
        prog = short[puzzle.id] if k % 2 == 0 else base[puzzle.id] + [["+", 0, 0, 0]]
        return prog, []

    monkeypatch.setattr(longrun, "beam_solve", fake_beam)
    return puzzles, base, short, best_path, tmp_path / "run", calls


def _lens(path, puzzles):
    return validate_submission(path, puzzles)  # raises unless fully valid


def test_improves_and_never_regresses(setup):
    puzzles, base, short, best_path, run_dir, calls = setup
    score = run(puzzles, best_path, run_dir, Settings(seconds=1), jobs=1, passes=1)
    lens = _lens(best_path, puzzles)
    for pid in puzzles:
        k = int(pid[1:])
        assert lens[pid] == (len(short[pid]) if k % 2 == 0 else len(base[pid]))
    assert score == sum(lens.values())
    assert (run_dir / "best_start.csv").exists()
    rows = (run_dir / "progress.csv").read_text().splitlines()
    assert rows[0].startswith("time,") and len(rows) == 1 + len(puzzles)
    recs = Results(run_dir / "results.jsonl").load()
    assert sorted(r["pid"] for r in recs) == sorted(puzzles)
    assert all(("program" in r) == (int(r["pid"][1:]) % 2 == 0) for r in recs)


def test_queue_is_largest_gap_first(setup):
    puzzles, base, _, best_path, run_dir, calls = setup
    run(puzzles, best_path, run_dir, Settings(seconds=1), jobs=1, passes=1)
    gaps = [gap(puzzles[pid], len(base[pid])) for pid in calls]
    assert gaps == sorted(gaps, reverse=True)


def test_resume_skips_recorded_and_replays_improvements(setup):
    puzzles, base, short, best_path, run_dir, calls = setup
    run(puzzles, best_path, run_dir, Settings(seconds=1), jobs=1, passes=1)
    improved = _lens(best_path, puzzles)
    # Simulate a crash between the results append and the CSV write: put the old CSV back.
    write_submission(best_path, base)
    calls.clear()
    run(puzzles, best_path, run_dir, Settings(seconds=1), jobs=1, passes=1)
    assert calls == []  # pass 0 already recorded for every puzzle
    assert _lens(best_path, puzzles) == improved  # replayed from results.jsonl
    run(puzzles, best_path, run_dir, Settings(seconds=1), jobs=1, passes=2)
    assert sorted(calls) == sorted(pid for pid in puzzles if gap(puzzles[pid], improved[pid]) > 0)


def test_time_budget_stops_dispatch(setup):
    puzzles, _, _, best_path, run_dir, calls = setup
    run(puzzles, best_path, run_dir, Settings(seconds=1), jobs=1, hours=0)
    assert calls == []
    _lens(best_path, puzzles)


def test_torn_results_line_is_cut(tmp_path):
    res = Results(tmp_path / "r.jsonl")
    res.append({"pid": "a", "pass": 0})
    with open(res.path, "ab") as f:
        f.write(b'{"pid": "b", "pa')
    assert res.load() == [{"pid": "a", "pass": 0}]
    res.append({"pid": "c", "pass": 0})
    assert [r["pid"] for r in res.load()] == ["a", "c"]


def test_best_rejects_invalid_and_longer_and_merges_disk(setup):
    puzzles, base, short, best_path, *_ = setup
    best = Best(best_path, puzzles)
    assert not best.offer("p0", "[]")  # misses every target
    assert not best.offer("p0", encode_program(base["p0"] + [["+", 0, 0, 0]]))
    assert best.offer("p0", encode_program(short["p0"]))
    # Someone else writes a shorter p1 to the file: the next save keeps it.
    cells = read_submission(best_path)
    cells["p1"] = encode_program(short["p1"])
    write_submission(best_path, cells)
    best.save()
    lens = _lens(best_path, puzzles)
    assert lens["p0"] == len(short["p0"]) and lens["p1"] == len(short["p1"])
    assert not (best_path.parent / "best.csv.tmp").exists()


def test_missing_best_file_stops(tmp_path):
    with pytest.raises(SystemExit):
        run(_puzzles(1), tmp_path / "nope.csv", tmp_path / "run", jobs=1, passes=1)


def test_worker_task_is_valid_end_to_end():
    p = _puzzles(2)["p1"]
    pid, cell, n, configs, secs, err = longrun.solve_task((p, (5, 2, 2, 500), None))
    assert err is None and pid == "p1" and run_program(p, cell) == n
    assert configs and json.loads(json.dumps(configs)) == configs
    again = longrun.solve_task((p, (5, 2, 2, 500), configs))
    assert again[5] is None and again[3] == configs
