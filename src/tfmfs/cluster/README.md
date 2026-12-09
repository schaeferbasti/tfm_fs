# `tfmfs.cluster`: cluster experiments

How to run the experiments on a SLURM or OAR cluster (CPU; `cls_probe` on GPU) (`python -m tfmfs.cluster`). The code:

- `experiments.py`: job definitions and executors;
- `runner.py`: resumable worker, pilot and status;
- `scripts.py`: job lists and array scripts;
- `reproduction.py`: checks against the published SelectArena runs.

## The experiments

| Exp | Plan step | What | Jobs | Status |
|---|---|---|---|---|
| `width_sweep` | Part 1, step 1 (2a) | synthetic p × n sweep, 9 selectors incl. CD-PFN-full; data `tfmfs.synthetic.copula` | 6,500 | done 2026-12 (LISIC) |
| `width_downstream` | Part 1, step 1 (2a) | downstream LightGBM + TabICLv2 on the `width_sweep` selections; needs all of `width_sweep` | 800 | done 2026-12 (LISIC) |
| `noise_validity` | Part 1, step 1 (2b) | synthetic noise-shape validity; noise `tfmfs.synthetic.noise` | 7,680 | done 2026-12 (LISIC) |
| `noise_validity_real` | Part 1, step 1 (2b) | real-data noise-shape validity, 10 SelectArena datasets | 1,280 | done; 80 errors, see [Part 1, deviation 7](../../../part1_prior/README.md#deviations-from-the-protocol-added-after-the-runs) |
| `seed_stability` | Part 0 check 1a; Part 2, step 2 on real data | CD-PFN / GAMformer: 25 seeds vs 10 bootstraps × 5 seeds, plus deterministic variants, 15 datasets | 2,420 | done, collected 2026-12-06 |
| `<exp> --ext` | exploratory extension of all five | the same designs for PACE-SIS / -DC / -HSIC and Kumo CLS (`EXT_METHODS`), lists `jobs_<exp>_ext.jsonl`: `seed_stability` 4,500 (no `det`), `width_sweep` 3,200, `width_downstream` 800 (`methods = "ext"`, no oracle), `noise_validity` 3,840, `noise_validity_real` 640 | 12,980 | done, collected 2026-12-06 |
| `cls_probe` | Part 2, Kumo CLS study, first experiments | probe tables (`tfmfs.synthetic.probe`; synthetic and 3 semi-synthetic datasets, targets a/b, 4 signal levels; n context rows + 2,000 query rows): published Kumo CLS (B0), the controlled shuffle scores, the CLS atlas and the free scores of `tfmfs.selectors.kumo_cls`; **GPU** | 280 | written 2026-12-06, revised 2026-12-07; run 2026-12-07 (calculco), all ok; analysed 2026-12-09 |

**Names (renamed 2026-12-07).** The experiments had short codes; they were renamed so the name says what each one
does. Nothing else changed: the synthetic data is seeded by the pre-registration labels ("2a", "2b"), not by the
experiment name, and result files are named by `job_id`, which leaves the experiment out. The job lists, the result
folders and the `exp` field inside every job and result were rewritten; the part 1 analysis tables and the
seed-stability table came out byte-identical after the rename.

| Name | Before 2026-12-07 | Pre-registration |
|---|---|---|
| `seed_stability` | `seed` | — |
| `width_sweep` | `s2a` | 2a |
| `width_downstream` | `d2a` | 2a (downstream) |
| `noise_validity` | `s2b` | 2b (synthetic) |
| `noise_validity_real` | `r2b` | 2b (real) |
| `cls_probe` | `kp` (never run) | — |

Results on the calculco and LISIC clusters still sit in folders with the old names; rename them
(`mv $OUT/s2a $OUT/width_sweep`, …) before using `--status` or the guards there.

The protocol of `width_sweep`, `width_downstream`, `noise_validity` and `noise_validity_real` is pre-registered in
[`part1_prior/step1_preregistration.md`](../../../part1_prior/step1_preregistration.md), where they are called 2a and
2b. That file calls the code by its old paths in SelectArena's `analysis/` folder; the moves are listed in `part1_prior/README.md`.

**The job lists in `jobs/` are frozen.**
- They are the pre-registered design. Every result file is named after its job (`experiments.job_id`).
- Do not regenerate them for these experiments. A new experiment gets a new builder in `experiments.py` and
  `python -m tfmfs.cluster lists`.
- Rebuilding needs `SELECTARENA_REPO` and `results/part0/tables/metafeatures.csv` (for the real-data task ids
  and sizes), and `varselpfn` (for `row_budget`).
- Do not change the generator, the methods or the selector settings of a registered experiment.

## Setup on the cluster

Each job runs in an environment that has SelectArena's dependencies, `varselpfn` 0.2.0 and, for `width_downstream`, `tabicl`.
`tfmfs` is installed there without dependencies:

```bash
cd <tfm-feature-selection checkout>
<venv>/bin/pip install -e . --no-deps
export SELECTARENA_REPO=<SelectArena checkout>     # its src/ is used for every selector
<venv>/bin/python -c "import varselpfn, tabicl, lightgbm; from tfmfs.cluster import experiments"
```

The real-data jobs (`seed_stability`, `noise_validity_real`) load tasks through TabArena, as the extra benchmark does, using the caches in
SelectArena's `configs/cluster.yaml`. Each result records `data_source`, which must be `tabarena_task`. The
value `data_foundry_container` means the TabArena cache was not found, and the published runs will not be
reproduced.

## Steps

1. **Smoke test** (seconds):
   ```bash
   python -m tfmfs.cluster run --exp noise_validity_real --out $OUT --pilot 1
   ```
2. **Reproduction check** (minutes; required before a large run):
   ```bash
   python -m tfmfs.cluster check-reproduction --out $OUT \
       --stability-csv <published stability CSVs> --validity-csv <published validity CSVs>
   ```
   - Stability must print `STABILITY REPRODUCED`.
   - Validity reports how many budgets match. On the cluster, all 5 should.
3. **Pilot**: `run --pilot 1` runs the most expensive job of each method and projects node-hours from a cost
   model.
   - The most expensive `width_sweep` cells take 35–45 min each: CD-PFN-full and ElasticNet at n = 5000, p = 4096.
   - CD-PFN-full there needs more than 32 GB.
4. **Array scripts and submission**: one array per experiment. Workers take jobs `i, i + M, …` from a list
   sorted by cost, and a resubmitted array skips finished results.
   ```bash
   python -m tfmfs.cluster script width_sweep --scheduler oar --out $OUT --python <venv>/bin/python \
       --workers 48 --cpus 8 --time 12:00:00 --selectarena-repo $SELECTARENA_REPO --extra ". /nfs/opt/env/env.sh"
   oarsub -S $OUT/array_width_sweep.oar.sh
   # width_downstream: guarded (exits without work unless width_sweep has no missing/error results), queued after the width_sweep jobs
   python -m tfmfs.cluster script width_downstream --require-complete width_sweep --scheduler oar --out $OUT ... --workers 24 --time 4:00:00
   oarsub -a <width_sweep job id> [-a <id> ...] -S $OUT/array_width_downstream.oar.sh
   ```
   SLURM takes `--partition`, `--mem` and `--parallel`; add the account with `--extra "#SBATCH --account=x"`.
5. **Monitor**: `python -m tfmfs.cluster run --exp width_sweep --out $OUT --status` prints ok / error / timeout /
   missing per method.
   - **Errors** store a traceback. Fix environment problems and resubmit with `--retry-errors`. A bug in
     selector code is not patched here.
   - **Timeouts.** Each selector fit is limited to 1 h, as in SelectArena. A `timeout` is a valid outcome (the
     cell is reported as skipped) and is not rerun with a longer limit.
   - **Out of memory.** Rerun the failed jobs on a larger node. If none is large enough, the cell is reported
     as skipped, never interpolated.
6. **Collect**: copy `$OUT/<exp>/` into `results/selectarena_runs/<exp>/` (git-ignored), then run the analysis:
   - `width_sweep`, `width_downstream`, `noise_validity`, `noise_validity_real`: `part1_prior/01a_selectarena_sweep.py` and `01b_sweep_by_signal_type.py`;
   - `seed_stability`: `part0_diagnosis/03_robustness.py --seed-runs results/selectarena_runs/seed_stability`.

### The Kumo CLS experiment (`cls_probe`, GPU)

Not pre-registered: exploratory first experiments of the Kumo CLS study ([part 2 README](../../../part2_symmetry/README.md#first-experiments-2026-12-07-what-is-in-the-cls-and-what-it-gives-for-selection));
it also sets the difficulty steps for a later pre-registration. The list `jobs/jobs_cls_probe.jsonl` is frozen
like the others (`python -m tfmfs.cluster lists --exp <exp>` writes only a missing list; existing lists are never
overwritten without `--force`). It was rebuilt once with `--force` on 2026-12-07, before any run, when the extra
query rows were added (`n_query`).

Cost per job: B0 with p + 1 Kumo encoder passes on the n ≤ 4,000 context rows, then 3p + 3 passes on the context
plus 2,000 query rows (p ≤ 200), plus CPU ridge probes. Estimated 13 GPU-hours; measured 28 GPU-hours (2026-12-07,
sum of job wall times: median 4.3 min, max 21 min per job, the slowest p = 200, n = 4,000). Memory is small (p ≤ 200, one block, ≤ 6,000 rows), so a
shared A100 should do; `gpu_peak_gb` is recorded.

```bash
# on calculco, in a tfm-feature-selection checkout with tfmfs installed in the venv (pip install -e . --no-deps)
export SELECTARENA_REPO=<SelectArena checkout with Kumo CLS>
python -m tfmfs.cluster run --exp cls_probe --out $OUT --pilot 1      # smoke test on a GPU node: the most expensive job
python -m tfmfs.cluster script cls_probe --scheduler oar --out $OUT --python <venv>/bin/python \
    --workers 4 --cpus 8 --time 12:00:00 --resources "/gpu=1/core=8" \
    --selectarena-repo $SELECTARENA_REPO \
    --extra ". /nfs/opt/env/env.sh" "export HF_HUB_DISABLE_PROGRESS_BARS=1"
oarsub -p "gpumodel='A100' AND NOT (network_address='chimay31' AND gpu=2)" -S $OUT/array_cls_probe.oar.sh
python -m tfmfs.cluster run --exp cls_probe --out $OUT --status
```

Then copy `$OUT/cls_probe/` to `results/selectarena_runs/cls_probe/` and run `part2_symmetry/03_cls_probe.py`
(or pass `--runs $OUT/cls_probe`).
The semi-synthetic jobs load `qsar_biodeg`, `polish_companies_bankruptcy` and `superconductivity` through TabArena
(`data_source` must be `tabarena_task`).

## Result files

`<OUT>/<exp>/<job id>.json` holds:
- `job` (its line from the job list), `status` (`ok` / `timeout` / `error`), `wall_seconds`, `host` and `cpus`;
- `scores`: the full score dict in input column order. `tfmfs.selectarena.selectors.topk` reproduces the
  selector's top-k for any budget from it;
- `settings`: the non-default variant settings, e.g. CD-PFN-full = `max_rows=None, balance='off'`;
- synthetic data: `truth` (S\*, ordered as `copula.ROLES`) and `decoys`;
- real data: `original_features`, `sources` (preprocessed → raw columns) and `data_source`;
- `width_downstream`: `rows` with the test error per method, k and downstream model.

## Record: the LISIC runs (2026-11/12)

- **Code.** The runs used the code as it was in SelectArena's branch `analysis/cdpfn-gamformer`, run from a
  SelectArena checkout. It produces the same jobs, data and result files as the code here (checked: identical
  generator output, all 16,260 results resolve to the frozen job lists, analysis tables identical).
- **Arrays.** OAR, 8 cores per worker: `width_sweep` 48 workers (12 h), `noise_validity` 32 (4 h), `noise_validity_real` 16 (6 h, with
  `--retry-errors`), `width_downstream` 24 (4 h, guarded on `width_sweep`).
- **Outcome.** No timeouts or out-of-memory cells. The 80 `noise_validity_real` errors are one dataset with a SMILES text column. Rerun 2026-12-05 after the fix in
  `tfmfs.selectarena.data.prepare_real` (a pandas `string` column is cast to `object`, so the selectors encode it);
  all ok since. The old error files are in `results/selectarena_runs/_replaced_2026-12-06/noise_validity_real/`.

### The PACE / Kumo extension (calculco, 2026-12-03 to 12-06)

- **Code.** Run from the SelectArena checkout's `analysis/cluster` (`run_jobs.py --ext --methods …`), integrated
  here as `--ext` / `--methods` / `--tag` / `--resources` and `experiments.EXT_BUILDERS`. The frozen lists
  `jobs/jobs_<exp>_ext.jsonl` are the cluster's; all 12,980 results resolve to them, and the `noise_validity` / `noise_validity_real`
  builders here rebuild them exactly (checked 2026-12-06).
- **PACE**: CPU, 8 cores per worker, `PACE_DEVICE=cpu`: `width_sweep` 24 workers (12 h), `noise_validity` 16, `noise_validity_real` 8, `seed_stability` 16.
  `random_state` is not used by PACE; in `seed_stability` it sets the row-subsample seed (`selectors.settings`).
- **Kumo CLS**: GPU. A first array shared A100s (`/gpu=1/core=8`): CUDA out of memory and contaminated timings,
  superseded. The final array (2026-12-04) had one whole A100 per worker, 4 workers over `width_sweep`, `noise_validity_real`, `noise_validity`, `seed_stability`
  in that order, resources on the command line (calculco rejects `-p` in scripts):
  ```bash
  oarsub -S ./array_ext_kumo.oar.sh \
    -l "{network_address='chimay33'}/gpu=1/core=24,walltime=24:00:00" \
    -l "{network_address IN ('chimay31','chimay32')}/gpu=1/core=48,walltime=24:00:00" \
    -p "gpumodel='A100' AND NOT (network_address='chimay31' AND gpu=2)"
  ```
  (chimay31 GPU 2 was broken.) The 4 Kumo results of the shared attempt that hit the 1-h limit (`width_sweep` n = 5000,
  p = 4096) were deleted and rerun on whole GPUs.
- **`width_downstream --ext`**: 8 workers, 4 h, guarded on `width_sweep --ext` being complete.
- **Outcome.** All 12,980 ok; no timeouts, no random fallback, every real-data job `data_source = tabarena_task`.

### The Kumo CLS probe run (`cls_probe`, calculco, 2026-12-07)

- **Code.** This repo at commit `35a5156`, run from `~/3_tfm-fs/tfm_fs` with the `selectarena` venv and
  `SELECTARENA_REPO=~/1_select_arena/SelectArena`. Output `$OUT = /nfs/data/unprotected/lisic/bschafer/selectarena_ws/analysis_runs/cdpfn_gamformer`.
- **Array.** OAR jobs 20958–20961, 4 workers, `/gpu=1/core=8`, walltime 12 h, all on chimay33 (A100). Started
  13:45, last result 21:30. Peak GPU memory 5.9 GB, so a shared A100 is enough.
- **Outcome.** 280/280 ok, no reruns. **The 72 semi-synthetic jobs have `data_source = data_foundry_container`**,
  not `tabarena_task`: the TabArena cache was not found. Exploratory, so kept; check this before a confirmatory run.
- **Results.** The raw JSONs (57 MB) stay on the cluster. The analysis tables are in `results/part2/cls_probe/`
  (committed); findings in the [part 2 README](../../../part2_symmetry/README.md#first-results-2026-12-09-exploratory).
  Wall time: Kumo 49 h, PACE-HSIC 8 h, PACE-DC 6 h, PACE-SIS 5 h, `width_downstream` 3 h.
- **Caveat: a local SelectArena patch.** The cluster checkout had an uncommitted change in
  `selectarena/methods/abstract.py` (`SimpleImputer(..., keep_empty_features=True)` in the imputation helper, so an
  all-missing column is kept instead of dropped). SelectArena-dev does not have it. Which runs it was active for is
  not recorded; it can only matter for datasets with an all-missing column, which the synthetic data never has.
