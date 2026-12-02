# Part 1: improve the prior for wide, few-row tables

| Step (plan) | Script | Status |
|---|---|---|
| 1. Diagnose: p x n sweep | `01_sweep_pxn.py` | runs; downstream error not yet included |
| 2. Build a wide, few-row prior | `priors/wide_prior.py` + `configs/*.json` | to do |
| 3. Continue pretraining from CD-PFN | `python -m varselpfn.train --config configs/wide.json --init cd_pfn --run-dir runs/wide` | to do |
| 4. Evaluate (synthetic / SelectArena n<p and p>512 / all SelectArena) | `04_evaluate.py` | to do |
| 5. Ablate prior properties (one per config) | `configs/ablation_*.json` | to do |

## How steps 2-3 plug into CD-PFN without forking it

`varselpfn.train` already supports this: the config's `prior.family` may be a path to a Python file that defines
`sample_n`, `sample_p`, `sample_dataset` and `sample_batch` with the same signatures as `varselpfn/prior.py`, and
`--init cd_pfn` starts from the released weights. So the wide prior is one module that wraps `varselpfn.prior`
(for the mix with the original prior that avoids forgetting) and adds wide, few-row draws, plus one JSON config per
ablation. Trained checkpoints load with `tfmfs.selectors.cdpfn.CDPFN(weights="runs/wide/best.pt")`.

CD-PFN's trained ranges (bundled `cd_pfn` config): p 8-512 (`p_large_prob` 0.2 for 257-512), n 16-1,024.
Its prior generates p = 4,096 tables in about 2-40 s each, so step 1 can use it directly.

## Open design question for step 2: labels

CD-PFN's target is conditional dependence (Markov blanket of y). Near-duplicates and projections change it: a noisy
copy of a relevant feature is conditionally independent of y given the original. Decide whether the wide prior keeps
that definition (the model must learn to pick one copy) or switches to group-level labels. `synthetic/transforms.py`
keeps the strict definition and records `groups`.
