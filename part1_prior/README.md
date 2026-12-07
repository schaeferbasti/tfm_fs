# Part 1: improve the prior for wide, few-row tables

| Step (plan) | Script | Status |
|---|---|---|
| 1. Diagnose: p x n sweep | cluster experiments `width_sweep`, `width_downstream`, `noise_validity`, `noise_validity_real` (`python -m tfmfs.cluster`, [README](../src/tfmfs/cluster/README.md)) → `01a_selectarena_sweep.py` (pre-registered tests) and `01b_sweep_by_signal_type.py` (exploratory); `01_sweep_pxn.py` (same sweep on CD-PFN's own prior, local) | **done** on the copula generator (2026-12-02); on CD-PFN's prior: to do |
| 2. Build a wide, few-row prior | `priors/wide_prior.py` + `configs/*.json` | to do |
| 3. Continue pretraining from CD-PFN | `python -m varselpfn.train --config configs/wide.json --init cd_pfn --run-dir runs/wide` | to do |
| 4. Evaluate (synthetic / SelectArena n<p and p>512 / all SelectArena) | `04_evaluate.py` | to do |
| 5. Ablate prior properties (one per config) | `configs/ablation_*.json` | to do |

## Step 1 results (2026-12-02)

Pre-registered protocol: [`step1_preregistration.md`](step1_preregistration.md) (frozen 2026-11-28, not edited).
Runs: LISIC cluster, `width_sweep`, `width_downstream`, `noise_validity`, `noise_validity_real` ([`tfmfs.cluster`](../src/tfmfs/cluster/README.md)).
Figures: `docs/figures/part1_step1/`.

**Setup.**
- **Generator** (`tfmfs.synthetic.copula`): a Gaussian copula with blocks of 8 features at ρ = 0.6.
  - 8 relevant features (S\*): 3 linear, sin, quadratic, threshold, and one pure product pair x₆·x₇ with no
    marginal effect.
  - The other 7 features of each relevant block are correlated decoys (56 in total).
- **Grid:** p ∈ {64, …, 4,096} × n ∈ {60, 150, 300, 1,000, 5,000}, binary and regression, 10 replicates.
- **Selectors (9):** CD-PFN, CD-PFN-full (no row subsampling or case-control), GAMformer, LGBMGain, RFImportance,
  Lasso, ElasticNet, MI, F-Test.
- **Downstream (`width_downstream`):** LightGBM and TabICLv2 on 2,000 test rows.
- **Validity (2b):** Gaussian, permuted, binary and heavy-tailed noise columns, on synthetic data (`noise_validity`) and
  10 SelectArena datasets (`noise_validity_real`).
- **Runs:** all 6,500 / 800 / 7,680 jobs ok. In `noise_validity_real`, 1,200 of 1,280 are ok (deviation 7 below). No timeouts.

### Conclusions

1. **CD-PFN has no width problem on this generator.**
   - Its recall relative to the baselines does not change beyond its trained width of 512 (H1 not met).
   - Few rows hurt every multivariate method, CD-PFN least (H2 met); it has the highest recall in every cell
     with n ≤ 1,000.
   - Pre-registered decision: **"statistical difficulty shared by all methods, not specific to the prior"**.
2. **GAMformer does have a width problem** (H3 met). Its row cap and feature chunking add to it.
3. **Both TFMs miss pure interactions.**
   - CD-PFN finds every main-effect feature at n ≥ 1,000, but the product pair only 12–20% of the time;
     GAMformer almost never.
   - LGBMGain finds the pair 64% of the time at n = 5,000. That is its only clear win over CD-PFN, and row
     subsampling does not explain it.
4. **Noise shape does not explain CD-PFN's validity loss** (H4 not met).

**Together with the real data** ([part 0](../part0_diagnosis/README.md#conclusions)):
- GAMformer's loss on wide data is width, both on SelectArena and in the sweep.
- CD-PFN's loss on wide data is real, but it is a loss to LightGBM gain importance, and the sweep does not
  reproduce it through width or n ≪ p.
- The interaction blind spot appears on both kinds of data and for both TFMs.

See also [Conclusions so far](../docs/plan.md#conclusions-so-far-2026-12-02) in the plan.

### Confirmatory tests (BH over the 15-test family; `results/part1/selectarena_sweep/tables/tests.csv`)

| | Test | Estimate [95% CI] | q | Met |
|---|---|---|---|---|
| H1 | CD-PFN − LGBMGain, recall@8 DiD (p > 512 minus p ≤ 512), n = 5,000 | +0.014 [−0.008, 0.036] | 0.26 | no |
| H1 | CD-PFN − RFImportance / − Lasso | −0.022 / −0.045 | 0.036 / 0.001 | no (inside ROPE) |
| H2 | L_m = recall(n/p ≥ 5) − recall(n/p ≤ 0.3), LGBMGain / RFImportance / Lasso / ElasticNet | 0.55 / 0.51 / 0.33 / 0.31 | < 0.001 | yes |
| H2 | L_CD-PFN − median L_m (L_CD-PFN = 0.396; bound, unadjusted) | −0.023 [−0.037, −0.010] | | yes |
| H3a | GAMformer − LGBMGain DiD, p 512 → 2,048, n = 5,000 | −0.181 [−0.269, −0.100] | < 0.001 | yes |
| H3b | H3a − same DiD at n ≤ 300 | −0.150 [−0.250, −0.056] | 0.003 | yes |
| H3c | p 2,048 → 4,096, pooled over n (not in family) | −0.084 [−0.119, −0.051] | | yes |
| H4 real | D = V(permuted) − V(Gaussian); D_CD-PFN − D_m vs F-Test / MI / LGBMGain | −0.015 / −0.004 / −0.072 | 0.001 / 0.61 / < 0.001 | no |
| H4 synthetic | same, 40 units | +0.005 / −0.000 / −0.007 | 0.13 / 0.98 / 0.036 | no |

CD-PFN-full versions of H1 (unadjusted) are also inside the ROPE: +0.038, +0.002 and −0.022.

### Descriptive results

![Recall@8 by p and n, all selectors](../docs/figures/part1_step1/fig_width_sweep_recall_at_8.png)

**Recall@8, p = 64 → 512 → 4,096:**

| n | CD-PFN | LGBMGain | GAMformer |
|---|---|---|---|
| 60 | 0.43 → 0.19 → 0.09 | 0.34 → 0.14 → 0.05 | 0.23 → 0.06 → 0.03 |
| 150 | 0.61 → 0.52 → 0.45 | 0.56 → 0.41 → 0.31 | 0.48 → 0.16 → 0.11 |
| 300 | 0.72 → 0.68 → 0.63 | 0.66 → 0.60 → 0.54 | 0.65 → 0.53 → 0.24 |
| 1,000 | 0.81 → 0.79 → 0.77 | 0.79 → 0.75 → 0.75 | 0.73 → 0.68 → 0.22 |
| 5,000 | 0.84 → 0.80 → 0.78 | 0.98 → 0.89 → 0.88 | 0.74 → 0.66 → 0.24 |

- **CD-PFN** has the highest (or tied-highest) recall of all nine methods in all 32 cells with n ≤ 1,000. For
  AUPRC, it is highest in 30 of 32.
- **GAMformer** also loses with p where its row cap does not bind: at n = 300, from p = 512 to 2,048 it loses
  0.24, against 0.04 for LGBMGain.

**Which features are missed** (exploratory, `01b_sweep_by_signal_type.py`):
- **CD-PFN** at n ≥ 1,000 finds every main-effect type at every p (recall 1.00). Essentially all its misses
  are the product pair: 0.12 at n = 1,000 and 0.20 at n = 5,000.
- **LGBMGain** finds the pair 64% of the time at n = 5,000.
- The pair is found almost only for regression targets. For CD-PFN it is 0.01 binary vs 0.14 regression; for
  CD-PFN-full, 0.00 vs 0.40.
- Lasso and F-Test miss the quadratic feature (0.21–0.33 at n ≥ 1,000). At n = 150, CD-PFN finds it 59% of the
  time, against 28% for LGBMGain.

**Downstream error at k = 8, LightGBM** (`width_downstream_cells_*.csv`; oracle / LGBMGain / CD-PFN):

| n | binary 1 − AUC | regression RMSE |
|---|---|---|
| 150 | 0.253 / 0.395 / 0.372 | 0.830 / 0.988 / 0.912 |
| 300 | 0.228 / 0.320 / 0.290 | 0.710 / 0.794 / 0.781 |
| 1,000 | 0.202 / 0.228 / 0.226 | 0.641 / 0.726 / 0.724 |
| 5,000 | 0.170 / 0.188 / 0.193 | 0.566 / **0.566** / 0.647 |

- CD-PFN's one loss (n = 5,000, regression) is the missed pair: LGBMGain selects S\* and matches the oracle.
- **CD-PFN-full does not close the gap.** At p ≥ 512 its RMSE is 0.630–0.654, against 0.633–0.665 for CD-PFN
  and 0.560–0.568 for LGBMGain.
- TabICLv2 downstream gives the same picture.

**Validity by noise shape** (normalised validity; Gaussian / permuted / binary / heavy-tailed):

| Method | synthetic | real |
|---|---|---|
| CD-PFN | 0.76 / 0.76 / **0.68** / 0.76 | 0.93 / 0.92 / 0.93 / 0.92 |
| F-Test | 0.92 / 0.92 / 0.85 / 0.92 | 0.96 / 0.96 / 0.96 / 0.95 |
| LGBMGain | 0.79 / 0.80 / 1.00 / 0.78 | 0.76 / 0.82 / 0.93 / 0.76 |
| GAMformer | 0.89 / 0.85 / 0.92 / 0.89 | 0.87 / 0.91 / 0.91 / 0.87 |

- Exploratory: CD-PFN is the only method that picks binary noise more often than Gaussian noise. Trees never
  pick it.
- On real data with p ≤ 256, CD-PFN is among the most valid methods, so its real-data validity loss is a
  p > 512 effect.
- Permuted noise is not a stricter test than Gaussian noise.

### Consequences for steps 2–5

- Width alone is not a reason to retrain CD-PFN.
- Two prior properties remain candidates for step 2:
  - **interaction mechanisms** (product or XOR-type effects without marginal signal; 8% of CD-PFN's prior);
  - **correlation structure unlike independent blocks** (dense, microarray-like). The generator does not have
    it, so it is the main untested explanation of CD-PFN's real-data loss on p > 512.
- Before building the prior, run `01_sweep_pxn.py` on CD-PFN's own prior and on correlated-block tables
  (`tfmfs.synthetic.transforms`). Inside the trained ranges the copula is close to CD-PFN's prior, which may
  flatter CD-PFN.

### Weaknesses of the sweep (re-analysis 2026-12-02, exploratory)

Found by re-reading the existing tables (`width_sweep_by_signal_type.csv`, `width_sweep_cells_decoy_share.csv`); no new runs.
Two of them change conclusions above.

**1. CD-PFN's row subsampling costs it the interaction pair as p grows.**
- CD-PFN's wrapper (`max_rows='auto'`, `varselpfn.api.row_budget`) keeps the largest n with
  n·(n + p)·p ≤ the cost of 10,000 rows × 100 features, and never fewer than 1,024 rows. At n = 5,000 it keeps
  all rows up to p = 256, then 4,192 (p = 512), 3,262 (768), 2,670 (1,024), 1,421 (2,048) and 1,024 (4,096).
- recall@8 hides the effect. At n ≥ 1,000 CD-PFN finds all 6 main effects at every p, and the binary pair is
  about 0 at every p. So only the regression pair (2 of 8 features, half the datasets) can still move the
  average.
- Pair features, regression, n = 5,000 (20 features per cell: 10 datasets × 2):

  | p | 64 | 256 | 512 | 1,024 | 2,048 | 4,096 |
  |---|---|---|---|---|---|---|
  | CD-PFN: found in top 8 | 0.70 | 0.65 | 0.40 | 0.30 | 0.10 | 0.20 |
  | CD-PFN: median rank (0 = top) | 6.5 | 7 | 8.5 | 38.5 | 66.5 | 454 |
  | CD-PFN-full: found in top 8 | – | – | 0.40 | 0.40 | 0.40 | 0.40 |
  | CD-PFN-full: median rank | – | – | 9 | 11 | 12 | 13 |
  | LGBMGain: found in top 8 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

- Same network, same data; only the number of rows differs. So the drop with p is the row budget, not width.
  Interactions need more rows than main effects, so they are lost first.
- **Correction:** "subsampling costs stability, not accuracy" holds for main effects only. On interactions it
  costs accuracy, and more as p grows.
- Still true: even with all rows (CD-PFN-full) the pair is found 40% of the time vs 100% for LGBMGain. The
  interaction weakness is the network's; subsampling adds to it.
- H1's baseline is not neutral: LGBMGain's binary pair falls from 0.85 (p = 64) to 0.00 (p = 4,096) at
  n = 5,000, which flatters CD-PFN's DiD.
- Caveat: 20 features per cell. The rank gap (13 vs 454) is stronger evidence than 0.40 vs 0.20.

**2. Width only adds easy features.**
- Every column beyond the 8 relevant blocks is independent of S\*, and the number of correlated decoys is fixed
  at 56 whatever p is.
- Decoy share is about 0.00 for CD-PFN, LGBMGain and Lasso at n ≥ 300 and every p (GAMformer: 0.20–0.23 at
  p = 4,096).
- So H1 tested width with only easy noise added, and its null is partly built into the generator. On
  microarrays and meteorological fields, extra width adds features correlated with the signal.

**3. Gaps between the sweep and the real-data loss.**
- **Small k is never tested.** The real-data loss is at small k; the sweep has s = 8 and k ∈ {8, 16}, never
  many weak relevant features with k ≪ s.
- **2b stays inside p ≤ 512 by design**, but the validity loss to explain is a p > 512 effect. "Not a
  preference for prior-like noise" holds only where there is no loss. CD-PFN's preference for binary noise
  (0.68) is unexplained.
- **The decision branch reads too kindly.** Literally "H2 true, H1 false → shared difficulty", but under H2
  CD-PFN degrades least, so the sweep reproduces no CD-PFN loss at all; "not reproduced" is the accurate
  reading.
- **One design point.** s, equal signal shares, SNR 4, ρ = 0.6 and block size 8 are fixed. No multiclass,
  categoricals, missing values or imbalance.

**4. Weaker evidence and fairness.**
- The interaction evidence is one product pair per dataset, about 0 on binary targets for nearly every method.
- **LGBMGain is not handicapped at small n** (checked 2026-12-02). SelectArena's selector (branch
  `add-lgbm-gain`, `methods/lgbm_gain.py`) uses LightGBM defaults (100 trees) with gain importance, but sets
  `min_child_samples = min(20, n // 4)` so that splits are possible below 80 rows. At n = 60, p = 512 (binary,
  rep 0) 58 features get non-zero gain. "CD-PFN is best when n ≪ p" holds against a fair LGBMGain, though not
  a tuned one. LassoNet and TabPFN-Wide were not run.
- CD-PFN (default) and GAMformer ran with seed 0 only.

**5. Main effects alone show no hidden width effect** (2026-12-02; `01b_sweep_by_signal_type.py`, table
`width_sweep_main_effects.csv`). Average precision of the 6 main effects, with the pair removed from the ranking
(1 = the 6 are ranked first), p = 64 → 512 → 4,096:

| n | CD-PFN | LGBMGain | Lasso | GAMformer |
|---|---|---|---|---|
| 150 | 0.80 → 0.68 → 0.57 | 0.74 → 0.52 → 0.35 | 0.65 → 0.52 → 0.46 | 0.65 → 0.20 → 0.12 |
| 300 | 0.94 → 0.91 → 0.84 | 0.88 → 0.78 → 0.69 | 0.83 → 0.71 → 0.73 | 0.87 → 0.73 → 0.29 |
| ≥ 1,000 | 1.00 at every p | 0.98–1.00 | 0.85–0.92 | 0.98 → 0.92 → 0.31 |

- At n ≥ 1,000 CD-PFN ranks the 6 main effects first at every p, also when subsampled to 1,024 rows. So H1 at
  n = 5,000 could only detect a width effect through the pair: the main-effect part of recall@8 is saturated.
- Where main effects are not saturated (n = 150–300), CD-PFN loses less with p than every other method. This
  confirms H1's conclusion on a metric that can move.

**What to do.**
- ~~From existing data: report pair results by p and task, and main-effect AUPRC and ranks next to recall@8.~~
  Done 2026-12-02 (points 1 and 5).
- On SelectArena: run CD-PFN-full on the datasets where the wrapper subsamples (n > `row_budget(p)`) and
  compare downstream error. This tests whether CD-PFN's large-n losses are the wrapper's. It does not apply to
  the n < 300 microarrays, where CD-PFN sees every row. The real-data pattern that makes this urgent is in
  [part 0](../part0_diagnosis/README.md#cd-pfn-on-subsampled-datasets-2026-12-02-exploratory).
- In the rerun (`01_sweep_pxn.py`):
  - make the number of correlated proxies grow with p (dense or factor correlation);
  - vary s so that k < s;
  - add an interaction dose-response (share of signal; XOR on binary features, threshold interactions,
    three-way products);
  - run 2b at p > 512;
  - include multiclass targets.

### Deviations from the protocol (added after the runs)

Deviations 1–6 are in the protocol itself.
- **7. `noise_validity_real` errors.** On `drug_induced_autoimmunity_prediction`, MI, F-Test, Lasso, ElasticNet and
  RFImportance failed on a SMILES string column (80 jobs, not rerun). The real-data H4 tests therefore use
  9 datasets vs F-Test and MI, and 10 vs LGBMGain.
- **8. Code location.** The protocol names paths in SelectArena's `analysis/` folder (branch
  `analysis/cdpfn-gamformer`). The code now lives here, with numerics unchanged:
  - the generator reproduces the original data exactly;
  - every result file resolves to its frozen job;
  - `01a` reproduces every table byte for byte.

  | Protocol | Here |
  |---|---|
  | `analysis/synthetic/generator.py` | `tfmfs.synthetic.copula` |
  | `analysis/synthetic/noise_shapes.py` | `tfmfs.synthetic.noise` |
  | `analysis/synthetic/make_synthetic.py` | `part1_prior/01a_selectarena_sweep.py` |
  | `analysis/fs.py` (selector calls, CD-PFN-full) | `tfmfs.selectarena.selectors` |
  | `analysis/cluster/*` (jobs, runner, array scripts) | `tfmfs.cluster` |
  | `analysis/cdpfn_gamformer_weaknesses.md` (Step 1 on real data) | [`part0_diagnosis/`](../part0_diagnosis/README.md) |

### Reproduce

With the run results in `results/selectarena_runs/` (git-ignored; copy them there from the cluster):

```bash
export SELECTARENA_REPO=<SelectArena checkout>        # 01a calls SelectArena's budget schedule and top-k
python part1_prior/01a_selectarena_sweep.py           # -> results/part1/selectarena_sweep/{tables,figures}
python part1_prior/01b_sweep_by_signal_type.py        # needs only the run JSONs
```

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
