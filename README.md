# Kaggle Santa 2026 – The Elf Calculator

Competition: https://www.kaggle.com/competitions/santa-2026
Final submission deadline: **January 28, 2027, 23:59 UTC** (entry/merger deadline: January 21, 2027).

## Problem in one paragraph

Each of 1,000 puzzles gives a few small `starting_values` (in registers 0..), a sorted list of up
to 32 `targets` (up to 10^18), a `value_limit`, and 48 registers. A program is a list of
instructions `["op", i, j, d]` with `op` in `+ - * /` that write `regs[i] op regs[j]` to `regs[d]`.
Every value must be a positive integer ≤ `value_limit` (intermediates included), subtraction must
stay positive, division must be exact. Each target must appear in some register at least once.
**Score = total instruction count over all 1,000 programs (lower is better).** Any invalid program
rejects the whole submission. Limits: 4,096 instructions and 128 KiB per program cell.

## Layout

```
data/                 competition CSVs (git-ignored) – see data/README.md
src/elfcalc/
  puzzle.py           Puzzle dataclass, load_puzzles()
  validate.py         exact rule replay: run_program(), validate_submission()
  builder.py          ProgramBuilder – emit instructions with live legality checks
  submission.py       read/write submission CSVs (compact JSON, proper CSV quoting)
  solvers/baseline.py digit-table + balanced Horner baseline
  solvers/reuse.py    reuse: LRU register pool, cheapest of Horner / u±R / u·x±R / u÷x per target,
                      sorted or greedy cheapest-next target order (v2 tries both); v3 adds
                      u±v±r, u·k±r with k built, two-step (h±w±r) and hidden shared factors (h·k±r);
                      v4 builds from scratch with mixed radix and sweeps wide tables;
                      v5 adds per-puzzle tables with extra multipliers
  solvers/mixed.py    mixed-radix from-scratch plans (t = q·x ± r, weighted best-first search on q)
                      and the standalone mixed solver
  solvers/table.py    per-puzzle table selection: extra table values (kept starts, s·B, s², B·k),
                      ranked with a cheap planner
  solvers/exact.py    exact BFS over sets of held values: provably minimal programs for tiny puzzles
  solvers/hidden.py   per-puzzle detection of hidden values / two-step witnesses for reuse v3
  solvers/beam.py     beam search over the reuse target order with a big mixed-radix budget
  longrun.py          long runs: passes over the puzzles, checkpoints, merge into the best CSV
  analysis/structure.py  relation miners (delta/scale/sum/product/two-step/hidden factor) + null model
  _jit.py             optional Numba kernels for the mixed-radix search and reuse pricing (same results)
scripts/
  solve_baseline.py   solve all puzzles (multiprocessing), validate, write CSV
  solve_reuse.py      same for the reuse solver (-> submissions/reuse.csv)
  solve_mixed.py      same for the standalone mixed-radix solver (-> submissions/mixed.csv)
  solve_exact.py      exact solver; writes only the puzzles it solves (-> submissions/exact.csv)
  score.py            validate a submission and print score and bits/instr (+ per-family on practice)
  merge.py            keep the shortest valid program per puzzle across CSVs
  long_run.py         resumable long-budget beam search run that keeps submissions/best.csv updated
tests/                pytest suite (rules edge cases, randomized solver validity checks)
notebooks/            exploration (01_structure_mining: hidden generator relations per family)
submissions/          generated CSVs (git-ignored)
runs/                 long-run state (git-ignored)
```

## Quick start

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev,fast]"                        # fast = numpy + numba: ~14x faster solvers

python -m pytest
python scripts/solve_baseline.py                    # -> submissions/baseline.csv
python scripts/solve_reuse.py                       # -> submissions/reuse.csv (~25 min, see below)
python scripts/solve_mixed.py                       # -> submissions/mixed.csv (standalone mixed radix)
python scripts/solve_exact.py                       # -> submissions/exact.csv (tiny puzzles only, ~3 min)
python scripts/score.py submissions/reuse.csv
python scripts/merge.py data/sample_submission.csv submissions/*.csv -o submissions/best.csv
python scripts/long_run.py --hours 8                # improves submissions/best.csv in place, see below
```

**Windows** (only the `py` launcher on PATH, no `python`):

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1                          # cmd.exe: .venv\Scripts\activate.bat
python -m pip install -e ".[dev,fast]"              # inside the venv, `python` resolves

python -m pytest
python scripts/solve_baseline.py
```

Once the venv is active, `python` points at `.venv`. Without activating, call
`.venv\Scripts\python` directly. If PowerShell blocks `Activate.ps1`, run
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once. Use `py -3.12 -m venv .venv` to pick
another installed interpreter (`py -0p` lists them).

The scripts also run without installing (they add `src/` to the path).

## Scores so far

| Submission | Local score | Kaggle public LB | vs. lower bound (26,898) |
|---|---:|---:|---:|
| `sample_submission.csv` | 1,490,379 | – | 55.4× |
| baseline (digit table + balanced Horner) | 319,824 | 319,824 (2026-12-02) | 11.9× |
| reuse v1 (register pool + delta/multiple/division) | 292,901 | 292,901 (2026-12-02) | 10.9× |
| reuse v2 (+ greedy cheapest-next target order) | 287,977 | 287,977 (2026-12-02) | 10.7× |
| reuse v3 (+ sums, built multipliers, two-step, hidden shared factors) | 267,767 | 267,767 (2026-12-03) | 9.95× |
| mixed (standalone mixed radix, no reuse) | 270,029 | – | 10.0× |
| reuse v4 (+ mixed-radix scratch builds, wide tables) | 250,911 | – | 9.33× |
| best v4 (merge of all of the above) | 250,158 | 250,158 (2026-12-04) | 9.30× |
| mixed + tables (standalone, per-puzzle tables) | 232,881 | – | 8.66× |
| reuse v5 (+ per-puzzle tables) | 222,293 | – | 8.26× |
| best v5 (merge of all of the above) | 221,642 | 221,642 (2026-12-04) | 8.24× |
| best (+ exact optima for the 16 tiny puzzles) | 221,634 | – | 8.24× |
| best + long run (beam search, passes 0–1, ~3 h) | 218,133 | 218,133 (2026-12-05) | 8.11× |

The local validator matches Kaggle's scorer exactly (baseline checked 2026-12-02).

Submitting: the Kaggle CLI 2.2.5 package leaves out its `six` dependency, so run it through uvx:

```bash
uvx --with six kaggle competitions submit santa-2026 -f submissions/best.csv -m "<note>"
uvx --with six kaggle competitions submissions santa-2026
```

Practice set (200 puzzles): baseline 64,758, reuse v1 59,795, reuse v2 58,790, reuse v3 54,799, mixed 54,633,
reuse v4 51,247, mixed + tables 47,085, reuse v5 45,233, reuse v5 + exact 45,221, vs. lower bound 5,288. The
`lower_bound` is loose (one instruction per missing target); real optima are higher.

Practice instructions per missing target (`score.py` ratio, tiers pooled):

| Family | baseline | reuse v1 | v1 vs. baseline | reuse v2 | v2 vs. v1 | reuse v3 | v3 vs. v2 | mixed | reuse v4 | v4 vs. v3 | mixed + tables | reuse v5 | v5 vs. v4 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| independent | 15.8 | 15.27 | −3.5% | 14.98 | −1.9% | 14.55 | −2.9% | 13.41 | 13.51 | −7.1% | 11.34 | 11.42 | −15.5% |
| mixed | 13.8 | 12.98 | −5.8% | 12.85 | −1.0% | 12.17 | −5.3% | 11.63 | 11.21 | −7.9% | 10.05 | 9.79 | −12.6% |
| multiplicative | 7.6 | 6.84 | −10.2% | 6.76 | −1.2% | 6.00 | −11.2% | 6.47 | 5.83 | −2.8% | 5.72 | 5.48 | −6.1% |
| shared | 11.5 | 9.96 | −13.6% | 9.72 | −2.4% | 8.58 | −11.8% | 9.63 | 8.09 | −5.7% | 8.36 | 7.43 | −8.2% |
| tiny | 2.2 | 1.72 | −20.5% | 1.72 | 0.0% | 1.72 | 0.0% | 2.17 | 1.72 | 0.0% | 1.86 | 1.72 | 0.0% |

`tiny` with the exact solver: **1.39** (proven optimal, −19% vs. v5).

Bits per instruction (`score.py`: Σ log2(t) over missing targets / instructions) on practice
`independent`: baseline 3.16, reuse v3 3.43, mixed 3.72, reuse v4 3.69, mixed + tables 4.40, reuse v5 4.37.

Mixed radix (issue #7, `solvers/mixed.py`) replaces fixed-base Horner for from-scratch builds.
Each step writes `t = q·x ± r` with x ∈ {2..m, B} and r ∈ {1..m} from the table registers, so a
step whose x divides t costs one instruction instead of two. A weighted best-first search
(priority g + 2·h, 3,000 expansions, memoized per quotient) starts with the Horner chain as its
incumbent, so a plan is never longer than Horner (on random 50-bit values: −18% at m = 24, −16% at m = 40).
The search costs ~50 ms per value. Reuse v4 therefore runs the v3 sweep first and rebuilds only the 4
best (m, mode) configurations with mixed radix (`--refine`). Mixed radix pays off most with large tables,
so v4 also sweeps tables too big to sit beside the starting values: they overwrite them and keep
one pool register. A program longer than v3 is never kept (shorter on 886 of 1,000 scored
puzzles, equal on the rest). `--v3` reproduces v3 (practice 54,799 exactly). The standalone `solve_mixed.py` uses the
baseline layout and wins 159 scored puzzles in the merge. On practice it beats v4 on 32 puzzles
(29 `independent`, 3 `mixed`): reuse has little to offer there, and Horner-ranked refinement can miss the best
mixed-radix table. Scored v4 run: ~18 min, standalone ~7 min, on this machine.

Per-puzzle tables (issue #8, `solvers/table.py`) add extra table values next to 1..m and B. Each
is pinned in a register and costs at most one instruction. Mixed radix uses them as multipliers and
as chain starts (k ± r). What pays is more *large* multipliers (~2^9–2^13): a step writes log2(x)
bits, and with more x to choose from, more steps find one that divides q or leaves a remainder in 1..m.
Candidate families: starting values above m (kept in their registers, free), s·B, s², B², and
B·k for the top digits k then B²·k. `rank_tables` prices a table by setup cost + Σ target plan
cost with a cheap planner (300 expansions). It first picks the 2 best table sizes m (family B·k,
m ∈ {12, 16, …, 36} ∪ the refined sizes), then prices every family at those sizes. The 3 best
(`--tables`) are built in full with both target orders, and extras show up in the reuse pool's known
values too. The search heuristic still uses the digit table alone (extras would inflate it toward BFS).
With extras the best m drops (~24–28 instead of ~33–40), since registers go to multipliers.
Reuse v5 keeps every v4 build, so it is never longer than v4 (practice: shorter on 169 of 200, never
longer). `--v4` reproduces v4 (practice 51,247 exactly). The standalone solver with tables beats v5 on 37 practice puzzles.
Scored: v5 is shorter than v4 on 876 of 1,000 puzzles, never longer. The standalone solver with tables wins 188
in the merge. Practice v5 ~5.5 min (v4 ~3.5 min), scored v5 ~25 min, standalone ~14 min.

Exact solver (issue #9, `solvers/exact.py`). With `len(starting_values) + L ≤ registers`, any
length-L program can be rewritten so that each instruction writes a fresh register. The set of held values then only
grows, so the search state is just that set, and each move adds one new value. A layered BFS finds the
first layer that holds every target, so its answer is minimal over all programs. Pruning: commutative `+`/`*` only
for a ≤ b, no results that are already held, sets merge reordered instructions, and missing-target count is an
admissible depth bound. The solver gives up (returns `None`) after a time budget (10 s) or 300,000 states.
It solves all 16 scored puzzles with `value_limit` ≤ 16 in milliseconds: 65 → 57 instructions, shorter on 7.
On practice, all 16 `tiny`: 62 → 50. The next smallest scored puzzle has limit 7,571 and needs ~33
instructions, far out of reach, so every other puzzle gives up (~3 s each, scored run ~3 min on 16 cores).
`tests/test_exact.py` checks the set abstraction against a register-level brute force with overwrites.

Numba kernels (issue #10, `src/elfcalc/_jit.py`). Profile of reuse v5 (cProfile, 8 practice puzzles):
~40% in `MixedRadix._search`, ~50% in reuse pricing (`_Build.gen` without the search: `horner_cost`,
`_nearest`, the delta/mul/sum loops, run for every remaining target at every greedy step), the rest
in program building. Both are ported to Numba: `mixed_search` (the search), `price_core` (cheapest
scratch/delta/mul/div/sum cost of many targets in one call; two-step and hidden stay in Python) and
`core_candidates` (the same constructions as a presorted list, turned into tuples lazily).
Numba over C++: numba 0.68 ships wheels for Python 3.14 on Windows (no 3.12 venv needed), there is no
compiler to install, and the pure-Python code stays as the reference. Values fit int64 (`value_limit` ≤ 2^60;
the kernels are skipped above 2^61). The kernels are exact ports: `tests/test_jit.py` compares plans,
prices, candidate lists and whole programs with the Python path, and on practice both paths give
the same program for every puzzle (reuse v5 45,233, mixed + tables 47,085; reuse CSVs byte-identical). `ELFCALC_JIT=0` switches the kernels off.

| practice, 16 cores, one puzzle per task | Python | Numba | speedup |
|---|---:|---:|---:|
| reuse v5 (`solve_reuse`) | 244.6 s | 18.0 s | 13.6× |
| mixed + tables (`solve_mixed`) | 145.4 s | 8.3 s | 17.6× |

Beyond the port (all exact): hash sets for membership, a `horner_cost` memo per (m, mode),
pricing stops once a target costs 1, and near the incumbent the search skips multipliers whose
children are all pruned. The first run after a change to `_jit.py` compiles the kernels (~10 s
per worker); later runs load them from `__pycache__`. `scripts/solve_reuse.py` on practice as is
(`Pool.map(chunksize=8)`): 376.7 s → 25.8 s (14.6×). One puzzle per task alone would take the Python
run from 377 s to 245 s.

Reuse v1 is never worse than the baseline on any scored puzzle (shorter on 992 of 1,000).
Reuse v2 keeps the shorter of sorted and greedy order, so it is never worse than v1 (shorter on
847 of 1,000). Reuse v3 is never worse than v2 on any scored puzzle (shorter on 982 of 1,000).
`python scripts/solve_reuse.py --v2` reproduces v2 (practice 58,790 exactly) and
`--v2 --orders sorted` reproduces v1. v3 runs the hidden-value detection once per puzzle, before
the table/order sweep; the sweep itself is ~8× slower than v2 (practice ~2 min, scored ~7 min on
16 cores). v4 adds the mixed-radix refinement (practice ~4.5 min, scored ~18 min).

v3 ablation on practice (v3 = 54,799; drop one construction and re-solve):

| dropped | practice score | cost of dropping |
|---|---:|---:|
| scale (u·k ± r, k built) | 57,676 | +2,877 |
| hidden (h·k ± r, shared h) | 55,252 | +453 |
| sum (u ± v ± r) | 55,032 | +233 |
| two_step (h ± w ± r) | 54,956 | +157 |

Detection (`solvers/hidden.py`) takes 29 s for all 1,000 scored puzzles on one core.

## Long runs (issue #11)

`scripts/long_run.py` improves `submissions/best.csv` for as long as you let it. It works in passes. Each pass
queues every puzzle that is still above its lower bound, largest gap first, and gives each one
a beam search (`solvers/beam.py`). Pass p gets `--seconds`·2^p seconds per puzzle and a mixed-radix
budget of `--search-budget`·4^p expansions per value.

```powershell
python scripts/long_run.py --hours 8                       # scored set, state in runs/default/
python scripts/long_run.py --hours 8 --name overnight      # state in runs/overnight/
# practice: make a practice best first, then run on it
python scripts/merge.py submissions/practice_*.csv --puzzles data/practice_puzzles.csv -o submissions/practice_best.csv
python scripts/long_run.py --puzzles data/practice_puzzles.csv --best submissions/practice_best.csv --name practice --hours 0.5 --seconds 20
```

- **Budget.** No new puzzle starts after `--hours`. The puzzles already running finish, which
  takes up to about one per-puzzle budget. Without `--hours` the run continues until Ctrl+C or `--passes`.
- **Resume.** Run the same command again. Improvements are replayed from `results.jsonl`, and puzzles
  already recorded for the current pass are skipped. A hard kill loses only the puzzles that were running.
- **Never worse, always valid.** A puzzle changes only for a strictly shorter program that
  passes `run_program`. `best.csv` is written in full to a tmp file and swapped in with `os.replace`.
  Before each write, the file on disk is merged back in (shortest valid program per puzzle), so a
  `merge.py` you run in between is kept. You can submit `best.csv` at any moment.
- **Log.** Each puzzle prints one line (`[pass 0 12/980] p 412 -> 398 (-14) ... score=...`). State lives in
  `runs/<name>/`:
  - `run.log`: the same lines.
  - `progress.csv`: score over time.
  - `results.jsonl`: one record per puzzle with the program when it improved and the ranked configurations, which later passes reuse.
  - `best_start.csv`: a backup taken at the first start.
- **Overnight on Windows.** Run it in a terminal of its own, or start it minimized:
  `Start-Process -WindowStyle Minimized .venv\Scripts\python -ArgumentList 'scripts/long_run.py','--hours','8'`.
  Turn off sleep on AC power for the night (Settings → Power, or `powercfg /change standby-timeout-ac 0`).

Beam search (`solvers/beam.py`). Greedy reuse is a beam of width 1: it always builds the target that is
cheapest next. The beam keeps the `--width` best partial programs, scored by length plus the
estimated cost of the remaining targets. It expands each with its `--branch` cheapest next
targets and merges duplicate states. It runs on reuse v5's configurations (refined (m, mode) and per-puzzle
tables, from `reuse.ranked_configs`). Each round widens the beam 4×, until the time is up or no beam is
cut any more. Past the deadline, the best partial program is finished greedily. `width = branch = 1` reproduces greedy exactly
(`tests/test_beam.py`).

Most of the gain comes from the larger mixed-radix budget, not from the beam. 32 largest-gap
practice puzzles, 30 s each, instructions saved against the practice best:

| search budget | beam | saved |
|---:|---|---:|
| 3,000 (reuse default) | width 4 → 4× | 5 |
| 20,000 | width 4 → 4× | 183 |
| 60,000 | greedy (width 1) | 195 |
| 60,000 | width 4 → 4× | 224 |

200,000 does not fit in 30 s: no configuration finishes, and the run overruns by ~14 s.
At 120 s on 16 puzzles, 200,000 greedy saves 218 and 60,000 with the beam saves 177. This is why each pass
multiplies the budget by 4 and only doubles the time. Practice run on 16 cores, starting from the
practice best (45,078): 44,560 after pass 0 (3 min, `--seconds 20`), 44,375 after ~3 more minutes.
The run was killed and resumed in between.

Scored run on 16 cores (`--hours 3.8 --passes 2 -j 16`), starting from best 221,634. It took 2 h 58 min,
stopped by `--passes`, with no errors.

| pass | per puzzle | improved | saved | score after |
|---:|---|---:|---:|---:|
| 0 | 60 s, budget 20,000 | 682 / 995 | 2,759 | 218,875 |
| 1 | 120 s, budget 80,000 | 251 / 995 | 742 | 218,133 |

Pass 1 takes twice as long and saves about a quarter of what pass 0 saves. Pass 0 alone (~1 h) is the cheap
part, so longer runs are worth more on the final solvers. Peak memory per worker, measured on
one heavy puzzle: ~230 MB at budget 20,000, ~800 MB at the pass-3 budget (1.28 M). With 16 workers, pass 3
can need ~13 GB.

## Notebooks

```bash
python -m pip install -e ".[dev,nb]"
jupyter nbconvert --to notebook --execute --inplace notebooks/01_structure_mining.ipynb   # ~2 min
```

Key findings from `01_structure_mining` (practice, observed vs. chance; carries over to the scored set):
`shared` puzzles are 48% explained by reuse relations (8% chance), `mixed` 15% (4%), `independent` show
no structure at all (~23% of scored puzzles), and `multiplicative` structure is mostly shared factors.
Ranked by payoff: one hidden step `(u·k or u±v) ± w + r` > near-duplicates / `u ± v + r` > `u·k + r` >
hidden shared factors; skip `u·v + r`. Estimated reuse saving: 2–5% of total cost, 6–15% on `shared`.

## Writing a new solver

1. Add `src/elfcalc/solvers/<name>.py` exposing `solve(puzzle) -> list[instruction]`.
2. Build programs through `ProgramBuilder` so illegal steps fail immediately.
3. Always `run_program()` the result before writing; then `merge.py` with previous bests.

Ideas worth exploring: reusing earlier targets/prefixes as building blocks for later ones
(the `shared` family has near-duplicate targets), exploiting factor structure (`multiplicative`
family), extra table values as remainders (not only multipliers), beam/A* search over short programs for small
puzzles, and spending the Numba speedup on bigger search budgets (`mixed.BUDGET`, `--refine`, `--tables`).
