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
                      u±v±r, u·k±r with k built, two-step (h±w±r) and hidden shared factors (h·k±r)
  solvers/hidden.py   per-puzzle detection of hidden values / two-step witnesses for reuse v3
  analysis/structure.py  relation miners (delta/scale/sum/product/two-step/hidden factor) + null model
scripts/
  solve_baseline.py   solve all puzzles (multiprocessing), validate, write CSV
  solve_reuse.py      same for the reuse solver (-> submissions/reuse.csv)
  score.py            validate a submission and print score (+ per-family on practice)
  merge.py            keep the shortest valid program per puzzle across CSVs
tests/                pytest suite (rules edge cases, randomized solver validity checks)
notebooks/            exploration (01_structure_mining: hidden generator relations per family)
submissions/          generated CSVs (git-ignored)
```

## Quick start

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"                             # add ,fast for numpy/numba later

python -m pytest
python scripts/solve_baseline.py                    # -> submissions/baseline.csv
python scripts/solve_reuse.py                       # -> submissions/reuse.csv (~7 min on 16 cores)
python scripts/score.py submissions/reuse.csv
python scripts/merge.py data/sample_submission.csv submissions/*.csv -o submissions/best.csv
```

**Windows** (only the `py` launcher on PATH, no `python`):

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1                          # cmd.exe: .venv\Scripts\activate.bat
python -m pip install -e ".[dev]"                   # inside the venv, `python` resolves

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

The local validator matches Kaggle's scorer exactly (baseline checked 2026-12-02).

Submitting: the Kaggle CLI 2.2.5 package leaves out its `six` dependency, so run it through uvx:

```bash
uvx --with six kaggle competitions submit santa-2026 -f submissions/best.csv -m "<note>"
uvx --with six kaggle competitions submissions santa-2026
```

Practice set (200 puzzles): baseline 64,758, reuse v1 59,795, reuse v2 58,790, reuse v3 54,799, vs. lower bound 5,288. The
`lower_bound` is loose (one instruction per missing target); real optima are higher.

Practice instructions per missing target (`score.py` ratio, tiers pooled):

| Family | baseline | reuse v1 | v1 vs. baseline | reuse v2 | v2 vs. v1 | reuse v3 | v3 vs. v2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| independent | 15.8 | 15.27 | −3.5% | 14.98 | −1.9% | 14.55 | −2.9% |
| mixed | 13.8 | 12.98 | −5.8% | 12.85 | −1.0% | 12.17 | −5.3% |
| multiplicative | 7.6 | 6.84 | −10.2% | 6.76 | −1.2% | 6.00 | −11.2% |
| shared | 11.5 | 9.96 | −13.6% | 9.72 | −2.4% | 8.58 | −11.8% |
| tiny | 2.2 | 1.72 | −20.5% | 1.72 | 0.0% | 1.72 | 0.0% |

Reuse v1 is never worse than the baseline on any scored puzzle (shorter on 992 of 1,000).
Reuse v2 keeps the shorter of sorted and greedy order, so it is never worse than v1 (shorter on
847 of 1,000). Reuse v3 is never worse than v2 on any scored puzzle (shorter on 982 of 1,000).
`python scripts/solve_reuse.py --v2` reproduces v2 (practice 58,790 exactly) and
`--v2 --orders sorted` reproduces v1. v3 runs the hidden-value detection once per puzzle, before
the table/order sweep; the sweep itself is ~8× slower than v2 (practice ~2 min, scored ~7 min on
16 cores).

v3 ablation on practice (v3 = 54,799; drop one construction and re-solve):

| dropped | practice score | cost of dropping |
|---|---:|---:|
| scale (u·k ± r, k built) | 57,676 | +2,877 |
| hidden (h·k ± r, shared h) | 55,252 | +453 |
| sum (u ± v ± r) | 55,032 | +233 |
| two_step (h ± w ± r) | 54,956 | +157 |

Detection (`solvers/hidden.py`) takes 29 s for all 1,000 scored puzzles on one core.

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
family), smarter digit tables chosen per puzzle, beam/A* search over short programs for small
puzzles, and moving hot loops to Numba or C++ once a promising method is found.
