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
  analysis/structure.py  relation miners (delta/scale/sum/product/two-step/hidden factor) + null model
  _jit.py             optional Numba kernels for the mixed-radix search and reuse pricing (same results)
scripts/
  solve_baseline.py   solve all puzzles (multiprocessing), validate, write CSV
  solve_reuse.py      same for the reuse solver (-> submissions/reuse.csv)
  solve_mixed.py      same for the standalone mixed-radix solver (-> submissions/mixed.csv)
  solve_exact.py      exact solver; writes only the puzzles it solves (-> submissions/exact.csv)
  score.py            validate a submission and print score and bits/instr (+ per-family on practice)
  merge.py            keep the shortest valid program per puzzle across CSVs
tests/                pytest suite (rules edge cases, randomized solver validity checks)
notebooks/            exploration (01_structure_mining: hidden generator relations per family)
submissions/          generated CSVs (git-ignored)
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
