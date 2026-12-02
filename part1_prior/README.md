# Part 1: improve the prior for wide, few-row tables

| Step (plan) | Script | Status |
|---|---|---|
| 1. Diagnose: p x n sweep | cluster experiments `s2a`, `d2a`, `s2b`, `r2b` (`python -m tfmfs.cluster`, [README](../src/tfmfs/cluster/README.md)) → `01a_selectarena_sweep.py` (pre-registered tests) and `01b_sweep_by_signal_type.py` (exploratory); `01_sweep_pxn.py` (same sweep on CD-PFN's own prior, local) | **done** on the copula generator (2026-12-02); on CD-PFN's prior: to do |
| 2. Build a wide, few-row prior | `priors/wide_prior.py` + `configs/*.json` | to do |
| 3. Continue pretraining from CD-PFN | `python -m varselpfn.train --config configs/wide.json --init cd_pfn --run-dir runs/wide` | to do |
| 4. Evaluate (synthetic / SelectArena n<p and p>512 / all SelectArena) | `04_evaluate.py` | to do |
| 5. Ablate prior properties (one per config) | `configs/ablation_*.json` | to do |

## Step 1 results (2026-12-02)

Pre-registered protocol: [`step1_preregistration.md`](step1_preregistration.md) (frozen 2026-11-28, not edited).
Runs: LISIC cluster, `s2a`, `d2a`, `s2b`, `r2b` ([`tfmfs.cluster`](../src/tfmfs/cluster/README.md)).
Figures: `docs/figures/part1_step1/`.

**Setup.**
- **Generator** (`tfmfs.synthetic.copula`): a Gaussian copula with blocks of 8 features at ρ = 0.6.
  - 8 relevant features (S\*): 3 linear, sin, quadratic, threshold, and one pure product pair x₆·x₇ with no
    marginal effect.
  - The other 7 features of each relevant block are correlated decoys (56 in total).
- **Grid:** p ∈ {64, …, 4,096} × n ∈ {60, 150, 300, 1,000, 5,000}, binary and regression, 10 replicates.
- **Selectors (9):** CD-PFN, CD-PFN-full (no row subsampling or case-control), GAMformer, LGBMGain, RFImportance,
  Lasso, ElasticNet, MI, F-Test.
- **Downstream (`d2a`):** LightGBM and TabICLv2 on 2,000 test rows.
- **Validity (2b):** Gaussian, permuted, binary and heavy-tailed noise columns, on synthetic data (`s2b`) and
  10 SelectArena datasets (`r2b`).
- **Runs:** all 6,500 / 800 / 7,680 jobs ok. In `r2b`, 1,200 of 1,280 are ok (deviation 7 below). No timeouts.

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

See also [Conclusions so far](../docs/thesis_plan.md#conclusions-so-far-2026-12-02) in the thesis plan.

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

![Recall@8 by p and n, all selectors](../docs/figures/part1_step1/fig_s2a_recall_at_8.png)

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

**Downstream error at k = 8, LightGBM** (`d2a_cells_*.csv`; oracle / LGBMGain / CD-PFN):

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

### Deviations from the protocol (added after the runs)

Deviations 1–6 are in the protocol itself.
- **7. `r2b` errors.** On `drug_induced_autoimmunity_prediction`, MI, F-Test, Lasso, ElasticNet and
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
