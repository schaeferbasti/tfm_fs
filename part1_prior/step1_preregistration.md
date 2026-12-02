# Pre-registered hypotheses: synthetic experiments 2a and 2b

Written 2026-11-28, before any synthetic data were generated or any synthetic run was made. This file is
committed alone and is not edited afterwards. Changes to the protocol go in a dated **Deviations** section at
the end, with the reason, and the report says which results they affect.

Motivation: Step 1 (`analysis/cdpfn_gamformer_weaknesses.md`) found that CD-PFN loses at small k on
p > 512 and GAMformer on p > 100, with lower validity on p > 512 for CD-PFN. On real data these regimes are
confounded with n ≪ p (11 of the 17 datasets with p > 512 are microarrays with n < 300), and CD-PFN's
validity anomaly (e.g. `hiva_agnostic`) suggests a preference for prior-like noise columns. Real data cannot
separate these explanations; the experiments below are designed to.

## Common setup (fixed now)

**Generator** (`analysis/synthetic/generator.py`), one dataset per (experiment, cell, task, replicate). The
seed is derived deterministically from these.

- **Features.**
  - Latent Z ~ N(0, Σ) with blocks of 8 features at within-block correlation ρ = 0.6. Blocks are independent
    of each other.
  - Each column gets a marginal through the copula (u = Φ(z)): Gaussian (identity) with probability 0.5,
    uniform 0.2, exponential 0.15, binary (u > q, q ~ U[0.3, 0.7]) 0.15.
- **Relevant set S\*.** s = 8 features, one in each of the first 8 blocks. The other 7 features of these blocks
  are *correlated decoys* (56 in total): marginally associated with y through their block's true feature, but
  conditionally irrelevant given S\*. Blocks beyond the first 8 contain only irrelevant features. Column order
  is randomly permuted.
- **Signal f** on the standardised true features x̃:
  - 3 linear terms (β·x̃, |β| ~ U[0.5, 1], random sign);
  - 3 nonlinear main effects: sin(2x̃), x̃² − 1, 1{x̃ > 0};
  - 1 pure pairwise interaction x̃₇·x̃₈ (two features that enter only through their product);
  - each of the 7 components standardised to unit variance, summed, and f standardised.
- **Targets.**
  - Regression: y = f + ε, ε ~ N(0, 0.25), so the signal-to-noise ratio is 4.
  - Binary: y ~ Bernoulli(σ(2f)), roughly balanced.
- **Rows.** n training rows plus 2,000 independent test rows from the same distribution.
- **Replicates.** 10 datasets per cell and task.

**Known differences from real data, stated before seeing results.**
- A Gaussian copula with SCM-like f is close to CD-PFN's prior (X-first generators; linear and additive
  mechanisms make up 60% of its prior). The synthetic data may therefore flatter CD-PFN relative to real data.
- There are no categorical columns with many levels, no missing values and no class imbalance.
- The decoy structure is cleaner than on real data.

**Methods.** All are called through the SelectArena selector classes, so a top-k is exactly what the benchmark
would select:
- CD-PFN with package defaults (`max_rows='auto'`, `balance='auto'`, `transform='auto'`, seed 0) and the
  variant **CD-PFN-full** (`max_rows=None`, `balance='off'`), which is deterministic;
- GAMformer (wrapper defaults: context ≤ 2,048 rows, feature chunks above 2,048 features);
- LGBMGain, RFImportance, MI, F-Test, Lasso, ElasticNet.

Every setting is recorded in the run CSVs. CD-PFN's and GAMformer's code is not changed.

**Metrics** against S\*:
- precision@k and recall@k for k = s and k = 2s (at k = s the two are equal);
- AUPRC (average precision) of the full ranking;
- decoy share: the share of the 56 decoys ranked above the median-ranked true feature;
- downstream test error (1 − AUC for binary, RMSE on standardised y for regression), reported separately per
  downstream model:
  - LightGBM with default hyperparameters at k = s and k = 2s;
  - TabICLv2 at k = s.

**Time limit.** 1 hour per selector fit, as in SelectArena. Cells over the limit are skipped and listed, never
interpolated.

**Statistics.**
- Cell means with 95% bootstrap CIs over the datasets of a cell (5,000 resamples).
- Method differences are paired within a dataset. Contrasts between groups of cells are bootstrapped by
  resampling datasets within each cell.
- ROPE: 0.05 on recall and validity.
- Benjamini-Hochberg over all confirmatory tests in this file (H1–H4: 3 + 4 + 2 + 3 comparisons = 12). Every
  other comparison is exploratory and labelled as such.

## 2a: p × n sweep

Grid: p ∈ {64, 128, 256, 512, 768, 1024, 2048, 4096} × n ∈ {60, 150, 300, 1000, 5000} × {binary, regression}
× 10 replicates. CD-PFN-full is run only where it differs from the default: n > `row_budget(p)`, i.e.
n = 5000 with p ≥ 512.

Primary outcome for H1–H3: recall@s, averaged over both tasks. Each task is also reported separately.

**H1 (width).** CD-PFN's recall drops at p > 512 relative to baselines even when n is large.
- Test at n = 5000: DiD = [CD-PFN − B](p > 512) − [CD-PFN − B](p ≤ 512), for B ∈ {LGBMGain, RFImportance,
  Lasso}.
- H1 holds if DiD < −0.05 with the 95% CI below 0 for at least 2 of the 3 baselines.
- Expected under H1: a negative DiD of at least 0.05. Expected otherwise: DiD within ±0.05.
- Same test with CD-PFN-full, on the p > 512 cells where it ran. If default CD-PFN satisfies H1 but
  CD-PFN-full does not, the drop is attributed to row subsampling above `row_budget(p)`, not to width.

**H2 (n ≪ p).** All multivariate methods degrade as n/p falls, and CD-PFN's relative loss at small n/p is no
larger than theirs.
- For each method m: L_m = mean recall over the cells with n/p ≥ 5 minus mean recall over the cells with
  n/p ≤ 0.3.
- Multivariate set M = {LGBMGain, RFImportance, Lasso, ElasticNet}.
- H2 holds if L_m > 0.05 with the CI above 0 for every m ∈ M, **and** L_CD-PFN − median_{m∈M} L_m ≤ 0.05, with
  the CI's upper bound for that difference ≤ 0.10.
- Expected under H2: all L_m clearly positive and CD-PFN within 0.05 of the median.

**Decision (H1, H2).**

| Outcome | Conclusion |
| --- | --- |
| H1 true, H2 false | The weakness is the prior's width, so it is fixable through the prior |
| H2 true, H1 false | Statistical difficulty shared by all methods, not specific to the prior |
| Both true | Report both effects separately |
| Neither true | Real-data effect not reproduced; it is attributed to a real-data property this generator lacks, and the report says which candidates remain |

**H3 (GAMformer).** GAMformer degrades with p through its wide-data mechanism.

The wrapper fits on min(2048, max(512, 2²⁰ // p)) rows and splits features into separately fitted chunks
above p = 2,048. It predicts three contrasts, each a DiD of GAMformer vs LGBMGain on recall:
- **(a) Row cap.** At n = 5000 (context 2,048 → 1,024 → 512 as p goes 512 → 1024 → 2048), the drop from
  p = 512 to p = 2048 is larger than LGBMGain's: DiD < −0.05.
- **(b) No row cap.** At n ≤ 300 (n is below every context size, so the row cap does not bind), the same DiD
  is smaller in magnitude than in (a): DiD(a) − DiD(n ≤ 300) < −0.05.
- **(c) Chunks.** From p = 2048 to p = 4096 (chunking starts), GAMformer drops more than LGBMGain at every n:
  DiD < −0.05, pooled over n.

H3 holds if (a) and (b) hold. (c) is reported separately. If (a) holds but (b) does not, the degradation is
attributed to width beyond the 10-feature prior rather than the row cap.

## 2b: noise-shape validity

The width constraint keeps every input inside CD-PFN's trained range: p_orig + noise ≤ 512.

**Data.**
- Synthetic: the generator above with p_orig ∈ {128, 256} and n = 1000, 10 replicates × 2 tasks, 3 noise
  draws each.
- Real: 10 SelectArena datasets with p ≤ 256: naticusdroid_android_permissions_dataset, coil_2000_insurance_policies,
  audiology_diagnosis, drug_induced_autoimmunity_prediction, qsar_biodeg, polish_companies_bankruptcy,
  taiwanese_bankruptcy_prediction, mic, ancestry_study, superconductivity. 2 noise draws each, on the full task
  data, as in the validity benchmark.
- `hiva_agnostic` (p = 1518) exceeds the constraint and is excluded.

**Noise.** 50% and 100% of p_orig. Each noise column copies a randomly chosen original column j and takes one
of four shapes:
- (i) **Gaussian**, moment-matched to j (mean and std of j). This is SelectArena's `add_noise`.
- (ii) **Permuted**: a row-permuted copy of j, with the same marginal and independent of X and y.
- (iii) **Binary/sparse**: Bernoulli with j's share of non-zero (non-modal) values, rescaled to j's mean and std.
- (iv) **Heavy-tailed**: Student-t with 2 degrees of freedom, scaled to j's median and IQR.

Noise is added to the raw columns before any preprocessing, as in the benchmark. Budgets are SelectArena's
five budgets on the augmented p. The outcome is normalised validity (share of originals in the top-k, divided
by min(1, p_orig/k)), averaged over the five budgets.

**H4 (prior-shaped bias).** CD-PFN selects Gaussian noise more often than permuted real columns, relative to
baselines.
- D_m = V_m(permuted) − V_m(Gaussian), per dataset (averaged over draws and both noise levels).
- H4 holds if D_CD-PFN − D_B > 0.05 with the CI above 0, for at least 2 of B ∈ {F-Test, MI, LGBMGain}.
- Primary test: the real datasets. The synthetic data are a secondary test (another 3 comparisons in the BH
  family).
- Expected under H4: CD-PFN's validity is higher with permuted noise, by at least 0.05 more than the
  baselines'. Expected otherwise: D_CD-PFN − D_B within ±0.05.

**Decision (H4).**
- If H4 holds, this is direct evidence that the prior shapes selection. The report then proposes which column
  types the prior should add, using shapes (iii) and (iv) (exploratory) to say which kind of column CD-PFN
  mistakes for signal.
- If it does not, the report says that CD-PFN's high-dimensional validity loss is explained by width alone and
  not by noise shape.
- Expected and stated now: CD-PFN's `transform='auto'` rank-transforms columns with extreme values, so shape (iv)
  may be neutralised for CD-PFN.

**Exploratory (not confirmatory).**
- Whether permuted noise is a stricter validity test than Gaussian noise for every method (V(permuted) <
  V(Gaussian)). This is a candidate change for SelectArena's validity protocol.
- Results per noise level, per budget and per shape (iii)/(iv).

## Deviations

### 2026-11-28, while writing the run and analysis code (before any synthetic result existed)

1. **BH family size.** The common setup says 12 confirmatory comparisons (3 + 4 + 2 + 3). The 2b section adds
   3 synthetic comparisons to the family. Implemented: one BH family of **15** confirmatory tests:
   - H1: CD-PFN default vs 3 baselines;
   - H2: L_m for the 4 multivariate methods;
   - H3: (a) and (b);
   - H4: real 3 and synthetic 3.

   Not in the family, and reported unadjusted as decision criteria or exploratory: the H2 bound check on
   L_CD-PFN − median L_m, H3(c), and the CD-PFN-full versions of H1.
2. **H1 with CD-PFN-full at p ≤ 512.** CD-PFN-full is run only where it differs from the default
   (n > `row_budget(p)`). In every other cell it equals the default by construction (no subsampling, no
   case-control on balanced data), so it takes the default's value there.
3. **Bootstrap p-values.** Two-sided, 2·min(P(stat ≤ 0), P(stat ≥ 0)) over 5,000 resamples of the datasets
   within each cell. These feed BH; the decision rules use the estimate and the CI as written.
4. **Downstream TabICLv2** runs with `n_estimators=4`, `random_state=0` on the CPU (the protocol did not fix
   these). LightGBM uses default hyperparameters with `random_state=0`. The 2a downstream table also has an
   **oracle** row (S\* itself) as a descriptive reference.
5. **Time limit for GAMformer.** GAMformer's wrapper enforces the 1-h limit itself (SIGALRM per chunk, random
   fallback for chunks not finished), as in SelectArena. The analysis does not add an outer alarm for it; the
   result records `random_fallback`.
6. **Real-data loading.** 2b loads real data through TabArena (`UserTask`), as the validity benchmark does.
   Each result records `data_source`. A run with `data_foundry_container` (laptop fallback) is flagged in the
   report.
