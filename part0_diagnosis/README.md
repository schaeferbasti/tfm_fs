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
| 4. CD-PFN on subsampled datasets (exploratory) | `04_subsampled_datasets.py` | done 2026-12-02 |
| 5. Other TFM selectors: PACE and Kumo CLS (exploratory) | `05_tfm_family.py` | done 2026-12-02 |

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

## CD-PFN on subsampled datasets (2026-12-02, exploratory)

Script: `04_subsampled_datasets.py` (reads the tables of `01_weaknesses.py`; table `subsampled_datasets.csv`).
Prompted by the synthetic re-analysis: with fewer rows, CD-PFN loses the interaction pair first
([part 1](../part1_prior/README.md#weaknesses-of-the-sweep-re-analysis-2026-12-02-exploratory)).

CD-PFN subsamples rows on 18 of the 71 datasets (n > `row_budget(p)`; it keeps 3–93% of the rows). Per-dataset
effects, budgets pooled (losses / wins = per-dataset classification of `01_weaknesses.py`):

| CD-PFN vs | Subsampled (18): mean, losses / wins | Not subsampled (53): mean, losses / wins |
|---|---|---|
| LGBMGain | +6.0 pp, **13 / 0** | +0.2 pp, 11 / 8 |
| RFImportance | −0.5 pp, 5 / 5 | −2.1 pp, 8 / 12 |
| MI | −7.9 pp, 3 / 10 | −5.3 pp, 3 / 16 |

- **Against LGBMGain, CD-PFN never wins on a subsampled dataset.** The largest losses are `qsar_oral_toxicity`
  (+18.6 pp, 45% of rows kept), `bioresponse` (+12.6), `aps_failure` (+11.6), `santander_customer_transaction_prediction`
  (+10.7) and `customer_satisfaction_in_airline` (+9.5).
- **It is specific to LGBMGain.** Against RFImportance it is balanced, and against MI CD-PFN mostly wins.
- **6 of the 17 p > 512 datasets are subsampled** (`qsar_oral_toxicity`, `bioresponse`, `hiva_agnostic`,
  `mechanisms_of_action`, `qsar_tid_11`, `santander_…`). They carry much of finding 1: CD-PFN vs LGBMGain is
  +10.2 pp on them (mean, budgets pooled) against +3.9 pp on the 11 microarrays with n < 300, where CD-PFN sees
  every row. Among those 11, the loss comes mostly from `nci_prostate_cancer` (+24.4) and `lung_cancer` (+18.3).
- **Not yet a cause.** The regime test of `01_weaknesses.py` (rows subsampled, vs LGBMGain) is +5.8 pp
  [1.9, 10.2] pooled and +3.9 pp [−2.7, 11.0] at small k, with q = 0.48 and 0.79. Two explanations fit:
  - CD-PFN loses signal, interactions first, with the rows it drops (the synthetic mechanism);
  - LGBMGain gets stronger with many rows, and it is aligned with the LightGBM-type proxy models.

  Only CD-PFN-full on these datasets separates them. The `seed` experiment does not: none of its 15 datasets is
  among the 6 wide subsampled ones, and it measures stability, not downstream error.

## Other TFM selectors: PACE and Kumo CLS (2026-12-02, exploratory)

Script: `05_tfm_family.py`; tables in `results/part0/tables/tfm_family/`. Same effect definitions as step 1;
small k = budgets 0–1. Needs `SELECTARENA_REPO` pointing to the SelectArena-dev checkout, whose `results/added`
and leaderboard artifact contain these methods.

**The methods** (from SelectArena's `methods/pace*.py` and `methods/kumo_cls_markus.py`):
- **PACE-{SIS, DC, HSIC}:** univariate screening. Each column alone, rank-transformed to normal scores, goes
  through the first two column-encoder blocks of the frozen TabICL v1.1 classifier (128 coordinates per row, no
  labels). A dependence statistic between that encoding and y scores the feature: correlation (SIS), distance
  correlation (DC) or HSIC. At most 2,000 training rows, subsampled with a seed.
- **Raw-{SIS, DC, HSIC}:** the matched baselines, the same statistic on the raw column and the same row cap.
  PACE − Raw isolates what the TFM representation adds.
- **Kumo CLS:** Kumo-Tabular's encoder only (stopped before the in-context stage); scores how much shuffling a
  feature changes the row embedding. Split 0 only, so descriptive.

By construction PACE cannot see pure interactions or discard correlated decoys (one column at a time), does not
depend on column order, and has no width limit.

**Performance** vs LGBMGain (mean over datasets, > 0 = worse than LGBMGain):

| | CD-PFN | GAMformer | PACE-HSIC | PACE-DC | PACE-SIS | Raw-* |
|---|---|---|---|---|---|---|
| all k | +1.7 pp | +2.8 | +5.5 | +6.1 | +8.0 | +7.3 to +9.6 |
| small k | +4.8 | +5.9 | +8.5 | +10.3 | +13.9 | +10.2 to +14.6 |
| small k, p > 512 | +16.3 | +20.8 | +16.5 | +16.9 | | |

- **PACE is a filter-level method.** It beats F-Test and MI by 1–4 pp (all k) and loses to RFImportance.
- **The TFM encoding helps a little.** PACE − Raw (all k): SIS −1.4 pp [−3.0, 0.2], DC −3.7 [−5.8, −1.8],
  HSIC −1.7 [−3.5, −0.2]; 10–14 wins vs 5–8 losses per statistic. Largest for DC on mostly-categorical data
  (−5 to −9 pp, not significant).
- **No wide-data weakness of its own.** PACE's regime contrasts for p > 512 and n < p are +6 to +16 pp with CIs
  that include 0. On wide data, CD-PFN, GAMformer and PACE all end at about the same distance from LGBMGain
  (table, last row): the multivariate TFMs lose their lead and fall to filter level.
- **Its clearest weakness is strongly nonlinear data** (top third by `nonlinearity_gain`): +12 to +15 pp worse
  vs LGBMGain than elsewhere (all k, q = 0.029, the only contrasts below q = 0.05 besides GAMformer's wide-data
  ones). PACE − Raw shows no advantage there, so the encoding does not recover the nonlinear dependence trees
  use. These datasets may also carry interactions or many rows; not separated.
- **Kumo CLS** (split 0, descriptive): +5.7 pp vs LGBMGain (all k), +12.3 (small k), about level with F-Test and
  MI. On p > 512 at small k +19.8, like PACE.

**Validity** (normalised, mean over datasets; F-Test, MI and RFImportance have 66 datasets, the others 71):

| | PACE | Raw | F-Test | MI | CD-PFN | GAMformer | LGBMGain |
|---|---|---|---|---|---|---|---|
| p ≤ 512 | 0.92–0.94 | 0.87–0.90 | 0.95 | 0.91 | 0.93 | 0.88 | 0.78 |
| p > 512 | 0.90 | 0.89–0.91 | 0.90 | 0.79 | **0.68** | **0.69** | 0.67 |

- PACE is as valid as F-Test, also on wide data. The encoding adds 2–4 pp over Raw overall.
- So the validity loss on p > 512 (finding 6) belongs to the multivariate TFM selectors and tree importance,
  not to TFM-based selection in general.

**Stability** (Nogueira over the 25 bootstraps, mean over datasets and budgets):

| | n_train ≤ 2,000 | n_train > 2,000 |
|---|---|---|
| PACE-SIS / DC / HSIC | 0.54 / 0.56 / 0.57 | 0.65 / 0.67 / 0.69 |
| Raw-SIS / DC / HSIC | 0.52 / 0.55 / 0.55 | 0.59 / 0.66 / 0.69 |
| F-Test | 0.55 | 0.80 |
| CD-PFN | 0.42 | 0.61 |

- **PACE's row cap costs stability, like CD-PFN's.** Against F-Test, PACE is level where it sees every row
  (n ≤ 2,000: −0.01 to +0.01) and 0.10–0.15 less stable where it subsamples to 2,000 rows (n > 2,000, CIs below
  0). The same pattern as CD-PFN's row budget (finding 3), in a different TFM method.
- **The encoding makes SIS more stable** (+0.04 [0.02, 0.06] vs Raw-SIS; 28 wins, 8 losses); DC and HSIC are
  level with Raw.
- **CD-PFN is less stable than F-Test also without subsampling** (−0.13 [−0.18, −0.08] at n ≤ 2,000, where it
  mostly sees every row). So part of its instability is the model, not the wrapper; check 1a will size it.

**What this means.**
- The TFM selectors split into **multivariate** ones (CD-PFN, GAMformer): strongest overall, but losing their
  lead and their validity on wide data; and **univariate** ones (PACE, Kumo CLS): filter-level, but unchanged
  with width and as valid as F-Test.
- **The TFM representation alone adds little** (a few pp of accuracy and validity in PACE). What a TFM selector
  gains or loses comes from how it selects, not from the encoding.
- **Row caps are a shared design choice** of these wrappers (CD-PFN, GAMformer, PACE), and they cost stability.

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
python part0_diagnosis/04_subsampled_datasets.py     # needs only the tables of 01
python part0_diagnosis/05_tfm_family.py              # SELECTARENA_REPO = SelectArena-dev (PACE, Kumo CLS)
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
