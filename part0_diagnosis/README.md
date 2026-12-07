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
| 3. Robustness: 1b cut-offs, 1c proxies, 1a seed-only stability | `03_robustness.py [--seed-runs results/selectarena_runs/seed_stability]` | done; 1a 2026-12-06 (incl. PACE and Kumo CLS, exploratory) |
| 4. CD-PFN on subsampled datasets (exploratory) | `04_subsampled_datasets.py` | done 2026-12-02 |
| 5. Other TFM selectors: PACE and Kumo CLS (exploratory) | `05_tfm_family.py` | done 2026-12-02 |
| 6. CD-PFN-full vs default on the same bootstraps (case-control cost; part of 1a) | `06_cdpfn_full_stability.py` | done 2026-12-03 |
| 7. CD-PFN with all rows on the 18 subsampled datasets (downstream error, split 0) | `07_cdpfn_allrows.py` | done 2026-12-03 |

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
| 3 | **CD-PFN less stable on large n** (rows subsampled: −0.11 vs LGBMGain, −0.19 vs RFImportance) | **Tied to the wrapper's row heuristics.** Against the deterministic F-Test, plain n > 1,024 is not significant, but rows subsampled (−0.23, q = 0.007) and case-control (−0.15, q = 0.037) are. | Subsampling leaves main effects intact (recall 0.80 vs 0.78 at n = 5,000) but loses the interaction pair as p grows: median rank 13 with all rows vs 454 with subsampling at p = 4,096 ([re-analysis](../part1_prior/README.md#weaknesses-of-the-sweep-re-analysis-2026-12-02-exploratory), 2026-12-02). The seed alone gives top-16 Nogueira 0.37–0.61, almost all in the noise beyond the relevant features ([preview](#check-1a-seed-only-vs-bootstrap-stability-done-2026-12-06), 2026-12-02). Check 1a (2026-12-06): on real data the seed is a minority of CD-PFN's instability (S_seed 0.93; share 0.28), and 5-seed averaging does not help (+0.01). |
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

  Only CD-PFN-full on these datasets separates them. The `seed_stability` experiment does not: none of its 15 datasets is
  among the 6 wide subsampled ones, and it measures stability, not downstream error. *Answered in part on
  2026-12-03 (next section): both apply; all rows closes about a third of the gap.*

### CD-PFN with all rows on the subsampled datasets (2026-12-03)

Script: `07_cdpfn_allrows.py`; tables `cdpfn_allrows.csv`, `cdpfn_allrows_summary.csv`. Data:
`CDPFNAllRowsFeatureSelector` run through the benchmark (split 0, 5 downstream models, 5 budgets) on the 18
subsampled datasets plus `credit_card_clients_default` (not subsampled; a control). Files in
`results/selectarena_runs/cdpfn_allrows/` (from Downloads, run `selectarena_cd_pfn_allrows`). The selector's code
is not in SelectArena-dev, so whether it also switches off case-control is not confirmed. Effects are against
the same split-0 groups of the leaderboard table; > 0 = first method worse.

- **The pairing checks out.** On the control dataset the two variants select identical sets (Jaccard 1.00) with
  identical errors. No AllRows run fell back to random features.
- **All rows helps on most subsampled datasets.** AllRows vs default CD-PFN, 18 datasets, all budgets:
  −2.3 pp [−5.2, +0.8], median −1.6, Wilcoxon p = 0.024; better on 10, worse on 1 (beyond the 1% ROPE).
  - Largest gains: `aps_failure` −19 pp (−32 at small k), `santander_…` −10, `qsar_oral_toxicity` −9,
    `mechanisms_of_action` and `hiva_agnostic` −4, `bioresponse` −3.
  - One large loss: `homesite_quote_conversion` +16 pp (+44 at small k). With all 173,835 rows CD-PFN sees about
    170 times the 1,024 rows it was trained on. Its other large datasets (`santander_…`, 133k; `porto_seguro`,
    397k) do not lose, so size alone does not explain it.
  - Where default CD-PFN keeps most rows or the signal is strong, selections barely change (Jaccard ≥ 0.9:
    `bank_marketing`, `give_me_some_credit`, `superconductivity`, `sdss_17`, `customer_satisfaction_…`).
- **Part of the gap to LGBMGain closes.** On the 18 datasets (all budgets): default CD-PFN +6.0 pp
  [3.7, 8.7] behind LGBMGain (15 worse, 0 better) → AllRows +3.8 pp [0.7, 7.4] (10 worse, 3 better). At small
  k the median gap falls from +3.1 to +0.6 pp (the mean, 7.3 → 6.2, is held up by `homesite`). On `aps_failure`
  AllRows beats LGBMGain by 14 pp at small k, where default CD-PFN lost by 18.
- **Wide datasets.** All 6 subsampled p > 512 datasets improve (−1.5 to −9.6 pp). Against LGBMGain at small
  k their mean gap falls from +9.6 to +5.8 pp; `qsar_oral_toxicity` stays far behind (+32 pp).
- **So the wrapper's subsampling explains roughly a third of CD-PFN's loss to LGBMGain on large datasets**, and
  part of its p > 512 loss, but not all of either. The rest (and the 11 microarrays with n < 300, where nothing is
  subsampled) is the model or LGBMGain's strength.
- Selection time is not comparable: the runs used different clusters. Without subsampling, the largest datasets
  take up to 1,900 s per fit (limit 3,600 s).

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
  *Correction 2026-12-04:* on the SelectArena-dev leaderboard (`main_figure.csv`, Elo over all splits) Kumo CLS
  is clearly above the filters: Elo 1280 vs MI 1232 and F-Test 1217 (LGBMGain 1357, CD-PFN 1317). Validity 0.83
  (F-Test 0.85), stability 0.51 (F-Test 0.68). The split-0 effect sizes understate it. Follow-up: the Kumo CLS
  study in [part 2](../part2_symmetry/README.md#kumo-cls-study-design-2026-12-04-refocused-2026-12-07-phase-0-done-first-experiments-ready-to-run).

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

## Check 1a: seed-only vs bootstrap stability (done 2026-12-06)

**The cluster experiment.** `seed_stability` has 2,420 fits on 15 datasets
([`tfmfs.cluster`](../src/tfmfs/cluster/README.md)). Per dataset and model, it reports:
- stability across 25 seeds on the same data, against 10 bootstraps;
- a 5-seed score average per bootstrap;
- the deterministic variants (CD-PFN-full, GAMformer-allrows);
- the method share of the instability, (1 − S_seed) / (1 − S_boot).

**Verified locally:**
- the job code reproduces the published stability selections exactly;
- on `credit_approval` (no subsampling), CD-PFN is seed-independent.

**Synthetic preview (2026-12-02).** Default CD-PFN with 6 seeds on 3 copula datasets where it subsamples
(n = 5,000, keeping 53% or 20% of the rows; `part2_symmetry/02_seed_preview.py`, details in the
[part 2 README](../part2_symmetry/README.md#seed-preview-2026-12-02-what-cd-pfns-seed-changes)):
- the seed alone gives top-8 Nogueira 0.75–0.90 and top-16 0.37–0.61, lower with fewer rows kept;
- the 6 main effects are in the top 8 for every seed; the slots beyond them go to near-zero noise features that
  change with the seed, and a borderline interaction feature flips in and out.

Expected on real data, then: a large seed share of CD-PFN's instability on subsampled datasets, concentrated in
the low-score tail and at large budgets (finding 5). With weaker signals than in the preview, relevant features
near the cut-off may flip too. Check 1a tests both.

**First real-data result (2026-12-03): case-control costs stability.** Script `06_cdpfn_full_stability.py`,
table `cdpfn_full_stability.csv`. Of the `seed_stability` experiment only the CD-PFN-full runs (`condition=det`, 9 datasets
× bootstraps 0–9) are collected. They are paired with the published stability runs of default CD-PFN on the same
bootstrap samples. Default CD-PFN never subsamples rows on these 9 datasets, so the only difference between the
two variants is the case-control step on imbalanced targets.

| Dataset | Minority share | Case-control | Identical selections | S default | S full | Full − default [95% CI] | S F-Test |
|---|---|---|---|---|---|---|---|
| credit_approval | 0.45 | no | 100% | 0.43 | 0.43 | 0 | 0.79 |
| ionosphere | 0.36 | no | 100% | 0.47 | 0.47 | 0 | 0.53 |
| qsar_biodeg | 0.34 | no | 100% | 0.53 | 0.53 | 0 | 0.82 |
| anneal (multiclass) | 0.008 | per class | 22% | 0.83 | 0.83 | −0.01 [−0.04, 0.02] | 0.81 |
| heart_disease_switzerland | 0.07 | no-op (82 rows) | 100% | 0.19 | 0.19 | 0 | – |
| churn | 0.14 | yes | 60% | 0.73 | 0.80 | +0.06 [0.01, 0.11] | 0.76 |
| polish_companies_bankruptcy | 0.07 | yes | 0% | 0.62 | 0.68 | +0.07 [0.03, 0.09] | 0.43 |
| taiwanese_bankruptcy_prediction | 0.03 | yes | 0% | 0.53 | 0.64 | +0.12 [0.05, 0.14] | 0.71 |
| coil_2000_insurance_policies | 0.06 | yes | 0% | 0.40 | 0.74 | **+0.34** [0.25, 0.34] | 0.67 |

S = Nogueira stability over the 10 bootstraps, mean over the 5 budgets.
- **The pairing checks out.** Where the wrapper changes nothing, the two variants select identical sets in all
  10 bootstraps. `heart_disease_switzerland` is flagged as case-control, but with 82 rows (below
  `min_rows = 200`) the step uses every row. `anneal` gets case-control per class in its one-vs-rest passes
  (classes rarer than 20%), which the `cdpfn_case_control` metafeature (binary only) does not flag. The
  selections differ there, but the stability does not.
- **Case-control costs 0.06–0.34 stability on all 4 imbalanced binary datasets** where it acts. It splits the
  common class into random chunks and averages the scores over the chunks. Without it, CD-PFN is about as stable
  as F-Test on these datasets (0.72 vs 0.64 mean), above it on two.
- **CD-PFN is also unstable without any wrapper randomness.** On `credit_approval`, `ionosphere` and
  `qsar_biodeg` both variants are deterministic and identical, yet 0.06–0.36 less stable than F-Test. That part
  is the model's sensitivity to the bootstrap sample (compare the near-tied low-score tail, finding 5).
- **Not answered here:** whether case-control helps accuracy. Part 0's regime test has CD-PFN slightly *better*
  than LGBMGain and MI on imbalanced data (finding row for case-control, regimes table), so the step may trade
  stability for accuracy. Measuring that needs CD-PFN-full's downstream error on these datasets.
- Cost: CD-PFN-full takes up to 110 s per fit here (`coil_2000_insurance_policies`, n = 6,548 × 1.5).

### Result (2026-12-06): what the seed costs, and what seed averaging buys

Script `03_robustness.py --seed-runs results/selectarena_runs/seed_stability`; tables `robustness/seed_stability.csv` (per
dataset and method) and `robustness/seed_stability_vs_reference.csv` (with F-Test and LGBMGain, recomputed from
their published stability runs on the same 15 datasets); figure `fig_r3_seed_vs_bootstrap.png`. All 6,920 fits ok.
PACE-SIS / -DC / -HSIC and Kumo CLS are an exploratory extension (same design, no deterministic variant; job
code `tfmfs.cluster --ext`).

**Reproduction.** The `boot` fits with seed 0 select exactly the published sets of the same bootstrap at every
budget for CD-PFN, GAMformer, PACE-SIS and PACE-HSIC (750/750 each). Kumo CLS matches 727/750 and PACE-DC 732/750
(16 of its 18 misses on `coil_2000_insurance_policies`); the misses are single budgets, plausibly GPU
non-determinism (Kumo) and near-ties (PACE-DC). Not material for the comparisons below.

Mean over the 15 datasets (Nogueira, mean over the 5 budgets; S_seed = 25 seeds on the original data, S_boot = 10
bootstraps with seed 0, S_avg5 = the same bootstraps with scores averaged over seeds 0–4; "share" =
(1 − S_seed) / (1 − S_boot), capped at 1):

| Method | S_seed | S_boot | S_avg5 | avg5 − boot | CI above 0 | Seed share | n > 2,000: share |
|---|---|---|---|---|---|---|---|
| CD-PFN | 0.93 | 0.62 | 0.63 | +0.01 | 2 / 15 | 0.28 | 0.40 |
| GAMformer | 0.74 | 0.61 | 0.70 | +0.09 | 8 / 15 | 0.62 | 0.93 |
| Kumo CLS | 0.64 | 0.59 | 0.69 | **+0.10** | 10 / 15 | **0.84** | 0.89 |
| PACE-SIS | 0.82 | 0.68 | 0.76 | +0.08 | 9 / 15 | 0.58 | 0.88 |
| PACE-DC | 0.83 | 0.70 | 0.77 | +0.07 | 9 / 15 | 0.59 | 0.88 |
| PACE-HSIC | 0.84 | 0.69 | 0.77 | +0.08 | 8 / 15 | 0.55 | 0.83 |
| *F-Test (published, 13 datasets)* | – | 0.77 | – | | | | |
| *LGBMGain (published)* | – | 0.68 | – | | | | |

- **For GAMformer, PACE and Kumo CLS most of the bootstrap instability is their own randomness, not the data.**
  On the 10 datasets with n > 2,000 the seed share is 0.83–0.93. Seed averaging over 5 seeds recovers 0.07–0.10
  stability on average, significantly on 8–10 of 15 datasets. Where n ≤ 2,000, GAMformer and PACE are
  deterministic (seed share 0, no gain), as expected from their row caps.
- **Kumo CLS is random at every n** (S_seed 0.51–0.91, never 1): its seed drives the row subsample, the blocks
  and the per-feature shuffle (part 2, phase 0). It has the largest seed share (0.84) and the largest gain from
  averaging. With 5-seed averaging it reaches LGBMGain's stability (0.69 vs 0.68) but stays below F-Test (−0.08
  on the 13 shared datasets; above it on 5 of 13, vs 3 without averaging).
- **PACE with 5-seed averaging is at F-Test level** (−HSIC +0.02, −DC +0.02, −SIS +0.02 over F-Test on average,
  above it on 5–7 of 13 datasets). Its instability is almost all the 2,000-row cap.
- **CD-PFN is the exception: its instability is mostly the data.** S_seed 0.93; averaging changes nothing
  on average (+0.01; CI above 0 only on `customer_satisfaction_in_airline`, +0.08, and `anneal`, +0.02). Where
  rows or case-control chunks are drawn, the seed share is 0.14–0.54 on 7 of 9 datasets and near 1 only on
  `bank_marketing` and `customer_satisfaction_in_airline`, which are stable anyway (0.84, 0.77). With
  `06_cdpfn_full_stability.py` this says: the seed (row subsample, case-control chunks) changes CD-PFN's scores,
  but its top-k flips mostly with the bootstrap sample (the model's sensitivity, compare finding 5). Case-control
  costs stability by changing *which* rows are seen per sample, which seed averaging does not undo; switching it
  off does (+0.06 to +0.34). A seed ensemble is not CD-PFN's fix.
- **The synthetic preview's prediction holds only partly.** On subsampled real data the seed share of CD-PFN is
  moderate, not dominant.
- **Consequence for the methods.** A seed (or row-subsample) ensemble is a cheap, method-agnostic stability fix
  for GAMformer, PACE and Kumo CLS. Whether it costs accuracy or validity is not measured here: that needs the
  averaged variants on SelectArena's performance and validity tasks. For Kumo it is step B1 of the
  [Kumo CLS study](../part2_symmetry/README.md#kumo-cls-study-design-2026-12-04-refocused-2026-12-07-phase-0-done-first-experiments-ready-to-run).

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
python part0_diagnosis/06_cdpfn_full_stability.py    # the seed_stability experiment's det runs in results/selectarena_runs/seed_stability
python part0_diagnosis/07_cdpfn_allrows.py           # results/selectarena_runs/cdpfn_allrows/*.csv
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
