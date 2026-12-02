# `tfmfs.cluster`: cluster experiments

How to run the CPU experiments on a SLURM or OAR cluster (`python -m tfmfs.cluster`). The code:

- `experiments.py`: job definitions and executors;
- `runner.py`: resumable worker, pilot and status;
- `scripts.py`: job lists and array scripts;
- `reproduction.py`: checks against the published SelectArena runs.

## The experiments

| Exp | Plan step | What | Jobs | Status |
|---|---|---|---|---|
| `s2a` | Part 1, step 1 (2a) | synthetic p × n sweep, 9 selectors incl. CD-PFN-full; data `tfmfs.synthetic.copula` | 6,500 | done 2026-12 (LISIC) |
| `d2a` | Part 1, step 1 (2a) | downstream LightGBM + TabICLv2 on the `s2a` selections; needs all of `s2a` | 800 | done 2026-12 (LISIC) |
| `s2b` | Part 1, step 1 (2b) | synthetic noise-shape validity; noise `tfmfs.synthetic.noise` | 7,680 | done 2026-12 (LISIC) |
| `r2b` | Part 1, step 1 (2b) | real-data noise-shape validity, 10 SelectArena datasets | 1,280 | done; 80 errors, see [Part 1, deviation 7](../../../part1_prior/README.md#deviations-from-the-protocol-added-after-the-runs) |
| `seed` | Part 0 check 1a; Part 2, step 2 on real data | CD-PFN / GAMformer: 25 seeds vs 10 bootstraps × 5 seeds, plus deterministic variants, 15 datasets | 2,420 | not run / not collected |

The protocol of `s2a`–`r2b` is pre-registered in [`part1_prior/step1_preregistration.md`](../../../part1_prior/step1_preregistration.md). That file calls the code
by its old paths in SelectArena's `analysis/` folder; the moves are listed in `part1_prior/README.md`.

**The job lists in `jobs/` are frozen.**
- They are the pre-registered design. Every result file is named after its job (`experiments.job_id`).
- Do not regenerate them for these experiments. A new experiment gets a new builder in `experiments.py` and
  `python -m tfmfs.cluster lists`.
- Rebuilding needs `SELECTARENA_REPO` and `results/part0/tables/metafeatures.csv` (for the real-data task ids
  and sizes), and `varselpfn` (for `row_budget`).
- Do not change the generator, the methods or the selector settings of a registered experiment.

## Setup on the cluster

Each job runs in an environment that has SelectArena's dependencies, `varselpfn` 0.2.0 and, for `d2a`, `tabicl`.
`tfmfs` is installed there without dependencies:

```bash
cd <tfm-feature-selection checkout>
<venv>/bin/pip install -e . --no-deps
export SELECTARENA_REPO=<SelectArena checkout>     # its src/ is used for every selector
<venv>/bin/python -c "import varselpfn, tabicl, lightgbm; from tfmfs.cluster import experiments"
```

The real-data jobs (`seed`, `r2b`) load tasks through TabArena, as the extra benchmark does, using the caches in
SelectArena's `configs/cluster.yaml`. Each result records `data_source`, which must be `tabarena_task`. The
value `data_foundry_container` means the TabArena cache was not found, and the published runs will not be
reproduced.

## Steps

1. **Smoke test** (seconds):
   ```bash
   python -m tfmfs.cluster run --exp r2b --out $OUT --pilot 1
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
   - The most expensive `s2a` cells take 35–45 min each: CD-PFN-full and ElasticNet at n = 5000, p = 4096.
   - CD-PFN-full there needs more than 32 GB.
4. **Array scripts and submission**: one array per experiment. Workers take jobs `i, i + M, …` from a list
   sorted by cost, and a resubmitted array skips finished results.
   ```bash
   python -m tfmfs.cluster script s2a --scheduler oar --out $OUT --python <venv>/bin/python \
       --workers 48 --cpus 8 --time 12:00:00 --selectarena-repo $SELECTARENA_REPO --extra ". /nfs/opt/env/env.sh"
   oarsub -S $OUT/array_s2a.oar.sh
   # d2a: guarded (exits without work unless s2a has no missing/error results), queued after the s2a jobs
   python -m tfmfs.cluster script d2a --require-complete s2a --scheduler oar --out $OUT ... --workers 24 --time 4:00:00
   oarsub -a <s2a job id> [-a <id> ...] -S $OUT/array_d2a.oar.sh
   ```
   SLURM takes `--partition`, `--mem` and `--parallel`; add the account with `--extra "#SBATCH --account=x"`.
5. **Monitor**: `python -m tfmfs.cluster run --exp s2a --out $OUT --status` prints ok / error / timeout /
   missing per method.
   - **Errors** store a traceback. Fix environment problems and resubmit with `--retry-errors`. A bug in
     selector code is not patched here.
   - **Timeouts.** Each selector fit is limited to 1 h, as in SelectArena. A `timeout` is a valid outcome (the
     cell is reported as skipped) and is not rerun with a longer limit.
   - **Out of memory.** Rerun the failed jobs on a larger node. If none is large enough, the cell is reported
     as skipped, never interpolated.
6. **Collect**: copy `$OUT/<exp>/` into `results/selectarena_runs/<exp>/` (git-ignored), then run the analysis:
   - `s2a`, `d2a`, `s2b`, `r2b`: `part1_prior/01a_selectarena_sweep.py` and `01b_sweep_by_signal_type.py`;
   - `seed`: `part0_diagnosis/03_robustness.py --seed-runs results/selectarena_runs/seed`.

## Result files

`<OUT>/<exp>/<job id>.json` holds:
- `job` (its line from the job list), `status` (`ok` / `timeout` / `error`), `wall_seconds`, `host` and `cpus`;
- `scores`: the full score dict in input column order. `tfmfs.selectarena.selectors.topk` reproduces the
  selector's top-k for any budget from it;
- `settings`: the non-default variant settings, e.g. CD-PFN-full = `max_rows=None, balance='off'`;
- synthetic data: `truth` (S\*, ordered as `copula.ROLES`) and `decoys`;
- real data: `original_features`, `sources` (preprocessed → raw columns) and `data_source`;
- `d2a`: `rows` with the test error per method, k and downstream model.

## Record: the LISIC runs (2026-11/12)

- **Code.** The runs used the code as it was in SelectArena's branch `analysis/cdpfn-gamformer`, run from a
  SelectArena checkout. It produces the same jobs, data and result files as the code here (checked: identical
  generator output, all 16,260 results resolve to the frozen job lists, analysis tables identical).
- **Arrays.** OAR, 8 cores per worker: `s2a` 48 workers (12 h), `s2b` 32 (4 h), `r2b` 16 (6 h, with
  `--retry-errors`), `d2a` 24 (4 h, guarded on `s2a`).
- **Outcome.** No timeouts or out-of-memory cells. The 80 `r2b` errors are one dataset with a SMILES text column.
