# Feature Selection with Tabular Foundation Models

Code for the thesis plan in [`docs/thesis_plan.md`](docs/thesis_plan.md): TFM-based selectors (CD-PFN, GAMformer)
are among the best on SelectArena but lose on wide tables with few rows. A diagnosis and two parts:

| | Question | Folder |
|---|---|---|
| **Part 0: diagnosis** | Where exactly do TFM selectors lose on SelectArena, and how robust is that? | [`part0_diagnosis/`](part0_diagnosis/) |
| **Part 1: improve the prior** | Do TFM selectors fail on wide, few-row tables because the prior lacks them, and does adding them fix it? | [`part1_prior/`](part1_prior/) |
| **Part 2: measure and use symmetry** | How much does a selector's answer depend on column order, and can permutation averaging help? | [`part2_symmetry/`](part2_symmetry/) |

**Start here:** [`HANDOFF.md`](HANDOFF.md) (current state, where things are, next steps).

## Documentation rule

- Details (results, tables, methods, caveats, how to run) go in the **README of the folder they belong to**.
- Only the **important insights** go into [`docs/thesis_plan.md`](docs/thesis_plan.md), with a link to that
  README.
- `docs/` holds only the thesis plan, `prior_work.md` and figures.

## Layout

```
HANDOFF.md                current state and next steps, for the next person or agent
docs/                     thesis plan, notes on earlier work (prior_work.md), figures
src/tfmfs/                shared library, used by all parts
  selectors/              one interface: scores(X, y) -> (p,), select(X, y, k)
    cdpfn.py              CD-PFN (varselpfn); also loads our own fine-tuned checkpoints
    baselines.py          LGBMGain, RFImportance, |Spearman| (fast synthetic versions)
    permutation.py        scores under column permutations, PermutationEnsemble
  synthetic/              tables with known relevant features
    tasks.py              from CD-PFN's own prior, at any (p, n)
    copula.py             fixed Gaussian-copula design with typed relevant features (part 1 step 1)
    transforms.py         extra irrelevant features, near-duplicates (part 1 prior and part 2 duplicate test)
    noise.py              noise columns of four shapes (validity tests)
  metrics/                AUC, recall / FDR, Jaccard / Nogueira stability, BH / bootstrap statistics
  selectarena/            SelectArena's selectors, tasks and published results, so real-data numbers match the
                          leaderboard; the analysis pieces of part 0
  cluster/                cluster experiments: job definitions, frozen job lists, worker, SLURM / OAR scripts
                          (python -m tfmfs.cluster; how-to in its README.md)
part0_diagnosis/          one numbered script per step; README = results and conclusions of the diagnosis
part1_prior/              one numbered script per step; README = step results; step 1 protocol
part2_symmetry/           one numbered script per step; README = findings so far
tests/
```

## Status and conclusions so far (2026-12-02)

**Status.**
- Part 0 (diagnosis) is done, except robustness check 1a, which waits for the `seed` cluster runs.
- Part 1, step 1 (pre-registered synthetic sweep) is done.
- Part 2 has a first synthetic measurement.

The full picture is in [Conclusions so far](docs/thesis_plan.md#conclusions-so-far-2026-12-02) in the thesis plan.

**Conclusions.**
- **GAMformer's wide-data loss is width.** It is reproduced on synthetic data even without its row cap, and
  feature chunking adds to it. Its prior has at most 10 features.
- **CD-PFN's wide-data loss is not width or few rows.**
  - On synthetic data it shows no width effect up to p = 4,096 and is the best selector when n ≪ p.
  - On real data it loses to LightGBM gain importance specifically, not to selectors in general.
  - The cause is open: dense correlation, multiclass targets, very small k.
- **Both TFMs miss pure interactions.** Features that act only through a product are found by CD-PFN 12–20% of
  the time, by GAMformer almost never, and by LGBMGain 64% of the time with many rows. On real data,
  interaction-heavy datasets favour tree importance over both.
- **Row subsampling costs CD-PFN stability, not accuracy.** On real data its stability losses go with
  subsampling and case-control. On synthetic data, turning subsampling off leaves recall about the same.
- **CD-PFN is column-order equivariant by design.** Symmetry questions (part 2) concern GAMformer's feature
  chunks and TabPFN-style models.
- **Consequence for part 1.** The new prior should add interaction mechanisms and dense correlation structure.
  Width and n < p stay as controls in the ablation.

Results go to `results/` (cluster run results: `results/selectarena_runs/`), training runs to `runs/` (both
git-ignored).

## Setup

```bash
conda activate feature-selection-benchmark   # has varselpfn, tabicl, lightgbm, lassonet, selectarena
pip install -e . --no-deps
export SELECTARENA_REPO=~/Programming/ULCO/SelectArena   # for tfmfs.selectarena / tfmfs.cluster and part 0
pytest
```

Real-data evaluation (downstream error, LassoNet, the leaderboard numbers) goes through
[SelectArena](https://github.com/schaeferbasti/SelectArena) rather than being re-implemented here, so numbers stay
comparable with the figures in the plan.
