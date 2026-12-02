# Feature Selection with Tabular Foundation Models

Code for the thesis plan in [`docs/thesis_plan.md`](docs/thesis_plan.md): TFM-based selectors (CD-PFN, GAMformer)
are among the best on SelectArena but lose on wide tables with few rows. Two parts:

| | Question | Folder |
|---|---|---|
| **Part 1: improve the prior** | Do TFM selectors fail on wide, few-row tables because the prior lacks them, and does adding them fix it? | [`part1_prior/`](part1_prior/) |
| **Part 2: measure and use symmetry** | How much does a selector's answer depend on column order, and can permutation averaging help? | [`part2_symmetry/`](part2_symmetry/) |

## Layout

```
docs/                     thesis plan, figures, notes on earlier work (prior_work.md)
src/tfmfs/                shared library, used by both parts
  selectors/              one interface: scores(X, y) -> (p,), select(X, y, k)
    cdpfn.py              CD-PFN (varselpfn); also loads our own fine-tuned checkpoints
    baselines.py          LGBMGain, RFImportance, |Spearman| (fast synthetic versions)
    permutation.py        scores under column permutations, PermutationEnsemble
  synthetic/              tables with known relevant features
    tasks.py              from CD-PFN's own prior, at any (p, n)
    transforms.py         extra irrelevant features, near-duplicates (part 1 prior and part 2 duplicate test)
  metrics/                AUC, recall / FDR of a selection, Jaccard / Nogueira stability
part1_prior/              one numbered script per step of the plan
part2_symmetry/           one numbered script per step of the plan
tests/
```

Results go to `results/`, training runs to `runs/` (both git-ignored).

## Setup

```bash
conda activate feature-selection-benchmark   # has varselpfn, tabicl, lightgbm, lassonet, selectarena
pip install -e . --no-deps
pytest
```

Real-data evaluation (downstream error, LassoNet, the leaderboard numbers) goes through
[SelectArena](https://github.com/schaeferbasti/SelectArena) rather than being re-implemented here, so numbers stay
comparable with the figures in the plan.
