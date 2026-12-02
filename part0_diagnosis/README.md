# Part 0: where TFM selectors lose on SelectArena (diagnosis)

This is the real-data analysis behind "The problem" in the [plan](../docs/plan.md).
- **What it does:** compares CD-PFN and GAMformer against LGBMGain (the leaderboard's #1), RFImportance and MI
  on SelectArena's existing results (snapshot 2026-11-28).
- **Data:** 71 datasets × 3 splits × 5 downstream models × 5 budgets; 25 stability bootstraps; validity at
  50/75/100% Gaussian noise.
- **Not done:** no new benchmark runs, no change to either model.
- **Outcome:** it motivated Parts 1 and 2 and the pre-registered synthetic tests of Part 1, step 1.

| Step | Script | Status |
|---|---|---|
| 1. Weakness regimes: performance, stability and validity by dataset regime; headroom; overlap | `01_weaknesses.py` | done 2026-11-28 |
| 2. Interaction proxies without trees (check 1c) | `02_interaction_proxies.py` (about 3 h, cached per dataset) | done |
| 3. Robustness: 1b cut-offs, 1c proxies, 1a seed-only stability | `03_robustness.py [--seed-runs results/selectarena_runs/seed]` | 1b and 1c done; 1a waits for the `seed` cluster runs |

## Conclusions

**Conventions.**
- Performance effect: the symmetric relative error of the TFM minus the comparator, in pp (> 0 = the TFM is
  worse).
- Regime effect: the effect inside the regime minus outside it (a difference-in-differences).
- Stability is on the Nogueira scale (< 0 = the TFM is worse). Validity is normalised validity.
- 95% bootstrap CIs over datasets. One BH family over all 452 robustness cells.
- Evidence levels: **a** systematic, **b** suggestive or confounded.

| # | Real-data finding (step 1) | After the robustness checks (1b, 1c) | After the synthetic experiments ([Part 1, step 1](../part1_prior/README.md#step-1-results-2026-12-02)) |
|---|---|---|---|
| 1 | **CD-PFN loses at small k on p > 512** (17 datasets): +15.1 pp [6.5, 25.0] vs LGBMGain, +9.7 vs RFImportance, +3.9 vs MI | **Comparator-specific.** Holds vs LGBMGain at every cut-off (+4 to +16 pp, global q = 0.009); same sign vs RFImportance but not significant; absent vs MI. Gone when all budgets are pooled. | **Not reproduced.** No width effect up to p = 4,096; CD-PFN is the best selector at n ≪ p. Cause open: dense correlation, multiclass, very small k, LightGBM proxy alignment. |
| 2 | **GAMformer loses at small k on p > 100** (25): +16.9 pp [7.2, 27.9] vs LGBMGain, +12.9 vs RFImportance | **Confirmed** vs LGBMGain (12/12 cells) and RFImportance (10/12) | **Reproduced as width**, also where its row cap does not bind; chunking adds to it |
| 3 | **CD-PFN less stable on large n** (rows subsampled: −0.11 vs LGBMGain, −0.19 vs RFImportance) | **Tied to the wrapper's row heuristics.** Against the deterministic F-Test, plain n > 1,024 is not significant, but rows subsampled (−0.23, q = 0.007) and case-control (−0.15, q = 0.037) are. | Subsampling leaves main effects intact (recall 0.80 vs 0.78 at n = 5,000) but loses the interaction pair as p grows: median rank 13 with all rows vs 454 with subsampling at p = 4,096 ([re-analysis](../part1_prior/README.md#weaknesses-of-the-sweep-re-analysis-2026-12-02-exploratory), 2026-12-02). Check 1a pending. |
| 4 | **GAMformer less stable on n > 2,048** (35): −0.15 vs LGBMGain | **Confirmed** against all four comparators (−0.13 to −0.23); one 2,048-row context is drawn per fit | — |
| 5 | CD-PFN stability falls with k (0.56 → 0.42; others 0.52–0.60) | Not re-tested. The low-score tail is near-tied (18% tied scores at the largest budget). | — |
| 6 | **CD-PFN picks more noise on p > 512**: −23.1 pp validity vs F-Test, −15.6 vs LGBMGain | **Confirmed, but shared.** GAMformer shows the same vs F-Test and RFImportance. | **Not noise shape** (H4 not met). A high-dimensional effect. |
| 7 | CD-PFN loses on interaction-heavy data (b): +7.2 pp vs LGBMGain | **Not CD-PFN-specific.** With proxies that avoid trees, the effect halves and is not significant. Within p ≤ 100, both TFMs lose to LGBMGain there (+6 to +8 pp) and beat MI (−9 to −11). | **A blind spot of both TFMs.** Pure product pairs: CD-PFN 12–20%, GAMformer about 0%, LGBMGain 64% (n = 5,000). |
| 8 | GAMformer on multiclass (b, 12 datasets): +6.3 pp | Underpowered: about 60 datasets per group would be needed | — |
| 9 | GAMformer validity vs filters: −11.4 pp vs F-Test (but +8.2 vs LGBMGain) | Unchanged | — |

![Regime effects, CD-PFN and GAMformer vs comparators](../docs/figures/selectarena/fig3_regimes_performance.png)

More figures from step 1 (`fig1`–`fig9`) and the robustness checks (`fig_r1`, `fig_r2`) are in
`docs/figures/selectarena/`.

**Not weaknesses (c):**
- imbalanced binary targets, categorical-heavy data and missing values (both TFMs);
- multiclass for CD-PFN;
- regression targets and strong interactions for GAMformer;
- a "TFM rewards TFM" effect with the TabICLv2 downstream model.

**Not testable on this suite:**
- p < 8;
- the boundary at p = 512 itself (only 2 datasets with 256 < p ≤ 512);
- extreme imbalance;
- time series.

**Overall.**
- The GAMformer findings (2, 4) and the high-dimensional validity loss (6) are robust.
- CD-PFN's performance and stability losses are robust against LightGBM gain importance, not against selectors
  in general. On synthetic data they are not caused by width or few rows.
- What both TFMs clearly miss is pure interactions.

## What the evaluation itself shows

- **The room for a better selector is bounded.**
  - Against a held-out oracle (the best method chosen on the other two splits), CD-PFN's gap is 3.1% relative
    error [1.7, 4.5], and GAMformer's 4.3% [1.9, 6.6].
  - The gap is 7–10% at the smallest budget and about 1% at the largest.
  - The in-split oracle (21%) is mostly winner's curse.
  - Switching CD-PFN to LGBMGain when p > 512 gains 1.5% [0.3, 2.7] and only ties LGBMGain.
- **The choice of k changes the conclusion.**
  - Against LGBMGain, CD-PFN is worse at small k and tied or better at large k; Elo pools all k.
  - For p > 100 the smallest budgets are a handful of features out of thousands.
- **Downstream model.** The high-dimensional loss appears with every downstream model (+13% Linear to +23%
  TabICLv2). Part of LGBMGain's edge is proxy alignment: it is significant overall only with LightGBM
  downstream.
- **The validity test is one-sided.**
  - Its noise is independent of y and of every feature, so univariate filters win it. It cannot show whether
    a multivariate selector rejects conditionally irrelevant features.
  - Normalise by the attainable maximum min(1, d/k).
  - Permuted-column noise is not a stricter test (Part 1, 2b).
- **Disagreement.** CD-PFN and GAMformer share 37–62% of their top-k. Low overlap marks where the choice
  matters, not who is right.
- **Stability reference.** F-Test is deterministic, so its instability is pure data sensitivity. It was added
  as a comparator after step 1 (post hoc).
  - CD-PFN vs F-Test: −0.168 [−0.216, −0.119], 45 losses out of 61 datasets.
  - GAMformer vs F-Test: −0.122 [−0.169, −0.075].

## How GAMformer handles wide data (code reading, check 1d)

**The checkpoint and its prior.**
- The released checkpoint was trained on at most 10 features and 500 rows.
- Its prior is a TabPFN-v1-style bag of MLP, GP and boolean mechanisms, with no pure-noise MLP columns.
- The model is main effects only: one shape function per feature and class.

**What the wrapper does.**
- **Rows:** it uses a context of min(2,048, max(512, 2²⁰/p)) rows, drawn stratified once per fit.
- **Features:** above 2²⁰ / rows features (for example 3 chunks for `smoking_lung_cancer`, n = 124,
  p = 22,215), it splits them into a seeded random partition of chunks. Each chunk is a separate GAM.
- **Importance:** the mean absolute logit contribution of each feature.

**What this explains.**
- **The high-p weakness** combines width far beyond the prior, fewer context rows, and independent chunks.
  The synthetic sweep confirms width as a mechanism of its own, with the row cap and chunks adding to it.
- **The large-n instability** comes from the single row draw.
- **Part 2:** the chunk partition is where column order and seed enter.

## Check 1a: seed-only vs bootstrap stability (pending)

**The cluster experiment.** `seed` has 2,420 fits on 15 datasets
([`tfmfs.cluster`](../src/tfmfs/cluster/README.md)). Per dataset and model, it reports:
- stability across 25 seeds on the same data, against 10 bootstraps;
- a 5-seed score average per bootstrap;
- the deterministic variants (CD-PFN-full, GAMformer-allrows);
- the method share of the instability, (1 − S_seed) / (1 − S_boot).

**Verified locally:**
- the job code reproduces the published stability selections exactly;
- on `credit_approval` (no subsampling), CD-PFN is seed-independent.

## Running

The scripts read SelectArena's own result files, so numbers match the leaderboard. They need:
- `SELECTARENA_REPO`: a SelectArena checkout with `results/` (published and added methods) and
  `generated_website_artifacts/`;
- SelectArena's environment.

```bash
export SELECTARENA_REPO=<SelectArena checkout>
python part0_diagnosis/01_weaknesses.py              # -> results/part0/{tables,figures}
python part0_diagnosis/02_interaction_proxies.py     # -> results/part0/tables/robustness/interaction_proxies.csv
python part0_diagnosis/03_robustness.py              # -> results/part0/{tables,figures}/robustness
```

**Notes.**
- Parsed results are cached in `results/cache/selectarena`.
- The library code is `tfmfs.selectarena`: `results`, `compare`, `metafeatures`, `regimes`, `robustness`,
  `artifacts` and `seed_stability`.
- **Method details.** Within a dataset, the unit is the 15 (split × model) cells, with budgets averaged. A
  clear win or loss needs Wilcoxon q < 0.05 (BH over datasets), more than 1% ROPE, and the same sign in all
  3 splits. Under a split-level null this rule makes 2.6–2.8% false calls.
- **Data gaps.** RFImportance and MI lack stability runs for 7 datasets, and several methods lack validity
  runs for 5.
- **Provenance.** This code and the two longer reports it replaces were written in SelectArena's branch
  `analysis/cdpfn-gamformer` (`analysis/cdpfn_gamformer_weaknesses.md`, `analysis/robustness_checks.md`).
  The full tables of that snapshot are in `results/part0/tables` (git-ignored).
