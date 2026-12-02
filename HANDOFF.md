# Handoff

Read this first, then the [plan](docs/plan.md) (Summary and "Conclusions so far"). Last updated
2026-12-02.

## The project in three lines

- **Thesis:** feature selection with tabular foundation models (TFMs). The two TFM selectors are CD-PFN
  (`varselpfn`) and GAMformer, evaluated on the SelectArena benchmark.
- **Part 1:** improve CD-PFN's prior (its synthetic training data), then continue pretraining.
- **Part 2:** measure how much selections depend on column order, and use that (permutation averaging).
- **Part 0**, the diagnosis on SelectArena, motivates both parts.

## Documentation rule

- **Details go in the README of the folder they belong to.** Results, tables, methods, caveats and how to run
  sit next to the code: `part0_diagnosis/`, `part1_prior/`, `part2_symmetry/`, `src/tfmfs/<package>/`.
- **Only the important insights go into [`docs/plan.md`](docs/plan.md).** Update its Summary,
  "Conclusions so far", the risks and the Next steps, and link to the folder README for the details.
- **`docs/` stays small:** the plan, `prior_work.md` and `figures/`. Don't add reports there.
- **Imported code is integrated**, not kept in a separate folder. Library code goes into `src/tfmfs`, scripts
  into a numbered `partN_*/NN_*.py`, and the text into that part's README.
- **Never edit a pre-registered protocol** (`part1_prior/step1_preregistration.md`). Add deviations to the
  part's README instead.
- **Date every finding** (YYYY-MM-DD). Keep the status columns of the step tables current.

## Where things are

| What | Where |
|---|---|
| Plan, conclusions, next steps | [`docs/plan.md`](docs/plan.md) |
| Real-data diagnosis: 9 findings, robustness checks, GAMformer internals | [`part0_diagnosis/README.md`](part0_diagnosis/README.md) |
| Step 1 synthetic sweep: protocol, H1–H4 tests, tables, deviations | [`part1_prior/README.md`](part1_prior/README.md), [`step1_preregistration.md`](part1_prior/step1_preregistration.md) |
| Symmetry findings so far | [`part2_symmetry/README.md`](part2_symmetry/README.md) |
| Cluster experiments: how to run, frozen job lists, LISIC record | [`src/tfmfs/cluster/README.md`](src/tfmfs/cluster/README.md) |
| Shared library | `src/tfmfs/`: `selectors`, `synthetic` (incl. `copula`, `noise`), `metrics` (incl. `stats`), `selectarena`, `cluster`, `paths` |
| Generated outputs (git-ignored) | `results/part0`, `results/part1/selectarena_sweep`, cluster run JSONs in `results/selectarena_runs/<exp>/` |

## State (2026-12-02)

**Done:**
- Part 0, step 1 (real-data diagnosis), and robustness checks 1b, 1c and 1d.
- Part 1, step 1: the pre-registered sweep on the copula generator (`s2a`, `d2a`, `s2b`, `r2b`).
- Part 2: the first synthetic finding, that CD-PFN is column-order equivariant.

**Main insights:**
- GAMformer's wide-data loss is width.
- CD-PFN's is not width or few rows. On real data it is a loss to LightGBM gain importance specifically.
- Both TFMs miss pure interactions.
- CD-PFN's row heuristics cost stability, and on interactions also accuracy: with subsampling the product pair
  drops from rank 7 to 454 as p grows to 4,096; with all rows it stays at 13 (re-analysis 2026-12-02).
- The sweep's null result on width is partly built in: added columns are easy, independent noise. Main effects
  alone show no hidden width effect (CD-PFN ranks them first at every p for n ≥ 1,000). See "Weaknesses of the
  sweep" in the [part 1 README](part1_prior/README.md).
- The other TFM selectors (PACE, Kumo CLS) are univariate and filter-level, with no wide-data weakness and
  F-Test-level validity. The TFM encoding adds only 1–4 pp over the matched Raw statistic. PACE's 2,000-row cap
  costs stability, like CD-PFN's row budget ([part 0](part0_diagnosis/README.md), `05_tfm_family.py`).
- On SelectArena, CD-PFN never beats LGBMGain on the 18 datasets where it subsamples rows (13 losses, 0 wins).
  6 of them are p > 512 and carry much of the wide-data loss. Wrapper or LGBMGain's strength with many rows:
  open ([part 0](part0_diagnosis/README.md), `04_subsampled_datasets.py`).

**Not done or open:**
- **The `seed` cluster experiment** (check 1a; also Part 2, step 2 on real data) has not been run or collected.
  Its figure `fig_r3` does not exist yet.
- **CD-PFN-full on the subsampled SelectArena datasets** has no job list yet. It needs the benchmark's
  downstream evaluation, not only selections.

## Next steps (in order)

1. **Run the `seed` experiment** on the cluster
   ([how-to](src/tfmfs/cluster/README.md)), then run
   `part0_diagnosis/03_robustness.py --seed-runs results/selectarena_runs/seed`. Write the result into the
   part 0 README and the insight into the plan.
2. **Run CD-PFN-full on the 18 subsampled SelectArena datasets** with downstream evaluation (start with
   n ≤ about 20,000; the largest may not fit without subsampling). Decides whether CD-PFN's large-n and part of
   its p > 512 loss is the wrapper's.
3. **Rerun the sweep on CD-PFN's own prior and on densely correlated tables** (`part1_prior/01_sweep_pxn.py`,
   `tfmfs.synthetic.transforms`). This tests the remaining explanations of CD-PFN's real-data loss. Also fix the
   sweep's limits (correlated proxies growing with p, k < s, an interaction dose-response, 2b at p > 512,
   multiclass).
4. **Part 2, step 1:** measure GAMformer at p > 2²⁰/n and TabPFN-family importances under column permutations
   vs seeds.
5. **Part 1, steps 2–3:** build a prior with interaction mechanisms and dense correlation, keeping wide,
   few-row tables, and continue pretraining CD-PFN (`varselpfn.train`, see the part 1 README).
6. **Application test:** a first wide meteorological dataset.

## Environment and gotchas

- **Install:** `pip install -e . --no-deps`. (As of 2026-12-02 `tfmfs` is not installed in the `selectarena`
  environment; scripts run there with `PYTHONPATH=src`.) Set `SELECTARENA_REPO` to a SelectArena checkout; its `src/` is
  put on `sys.path` by `tfmfs.selectarena`. For the part 0 scripts use the dev checkout
  `~/Programming/Ptivate/SelectArena-dev`: its git-ignored `results/added` and leaderboard artifact hold the added
  methods (CD-PFN, GAMformer, LGBMGain, PACE/Raw, Kumo CLS, …). The public `~/Programming/ULCO/SelectArena` has
  only the published methods.
- **`varselpfn` runs locally** in the `feature-selection-benchmark` environment (import works despite its broken
  scipy). One CD-PFN fit at the row budget takes about 2.5 minutes on the laptop CPU.
- **Conda environments:**
  - `selectarena`: runs the analysis and the tests, but lacks `varselpfn`, so `test_core.py::test_tasks_and_transforms`
    fails (12 of 13 tests pass).
  - `feature-selection-benchmark`: has a broken scipy (`scipy._cyutility`).
- **Part 0 scripts** need SelectArena's `results/added`, from branch `analysis/cdpfn-gamformer`. The local
  checkout lacks it, so these scripts were only import-checked after the move.
- **Frozen job lists:** `src/tfmfs/cluster/jobs/*.jsonl` must not be regenerated, because result files are
  named by job id. Rebuilding `s2a` needs `varselpfn`.
- **Cluster runs** are not in git. Copy them from the cluster into `results/selectarena_runs/`.
