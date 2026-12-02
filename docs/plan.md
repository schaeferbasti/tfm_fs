# Feature Selection with Tabular Foundation Models: Plan

Dec 2, 2026 · @Bastian · agreed with supervisor

## Summary

- **Pretrained feature selectors work.** CD-PFN and GAMformer are among the top three methods on SelectArena, close behind LGBMGain (2026-11-28 snapshot, 71 datasets).
- **They fail in one clear place: wide tables with few rows.** When a dataset has more features than samples (n < p, mostly microarrays), both lose clearly to LGBMGain, GAMformer most. Elsewhere they mostly tie.
- **The likely cause is the prior.** Both selectors learn feature selection from synthetic tables. CD-PFN was trained on at most 512 features and 1,024 rows; the GAMformer checkpoint on at most 10 features and 500 rows. Wide, few-row tables are outside what they have seen. *Update 2026-12-02: confirmed for GAMformer, not for CD-PFN. See [Conclusions so far](#conclusions-so-far-2026-12-02).*
- **Step 1 result (synthetic p × n sweep, 2026-12-02): the picture is sharper than expected.**
  - CD-PFN shows no width effect up to p = 4096 and is the best selector when n ≪ p.
  - GAMformer does fail with width.
  - CD-PFN's clearest weakness is pure feature interactions. Its real-data loss on p > 512 is not reproduced, so
    it likely comes from structure the generator lacks, such as dense correlation.
  - See [Step 1 results](#step-1-results-2026-12-02).
- **Plan, part 1: improve the prior for wide, few-row tables.** Generate synthetic tables with many features and few rows, continue pretraining a selector on them, and check that it improves on wide data without losing performance elsewhere.
- **Plan, part 2: measure and use symmetry.** A selector should give the same answer whatever the column order. Measure how much the selection and the downstream performance change when columns are permuted, then use this, for example by averaging over permutations.
- **Thesis link.** Both parts study the bias of feature selection methods (relevant features missed, irrelevant ones selected) and target the high-dimensional, interdependent data of the application (meteorological profiles and fields, extreme events). This diverges from the original search-based plan; the supervisor approved the change.

## Conclusions so far (2026-12-02)

These come from two analyses:
- the diagnosis on SelectArena's results, with robustness checks ([`part0_diagnosis/`](../part0_diagnosis/README.md));
- the pre-registered synthetic experiments of part 1, step 1 ([`part1_prior/`](../part1_prior/README.md#step-1-results-2026-12-02)).

The table puts both kinds of evidence side by side for each weakness.

| Weakness | Real data (SelectArena) | Synthetic data (part 1, step 1) | Conclusion |
| --- | --- | --- | --- |
| **CD-PFN loses at small k on p > 512** | +15 pp error vs LGBMGain, at every cut-off tried; only at small k. Not significant vs RFImportance, absent vs MI. | Not reproduced. No width effect up to p = 4,096 (H1 not met). Few rows hurt every method, CD-PFN least (H2 met). | Real, but against tree importance, not against selectors in general. Not caused by width or n < p as such. *2026-12-02:* 6 of the 17 datasets are wide **and** long, so CD-PFN subsamples rows there; they carry much of the loss (+10 pp vs +4 pp on the n < 300 microarrays, budgets pooled). Across all 18 subsampled datasets CD-PFN never beats LGBMGain (13 losses, 0 wins). Wrapper or LGBMGain's strength with many rows: CD-PFN-full on these datasets decides. |
| **GAMformer loses on p > 100** | +17 pp vs LGBMGain, robust vs LGBMGain and RFImportance | Reproduced (H3): recall falls with p even where its row cap does not apply, and feature chunking above p = 2,048 costs another 0.08 | Width far beyond its 10-feature prior. Confirmed. |
| **Interactions** | Interaction-heavy datasets favour tree importance over **both** TFMs. The CD-PFN-specific part is not robust to proxies without trees. | The pure product pair is the main miss: at n ≥ 1,000, CD-PFN finds it 12–20% of the time and GAMformer almost never; LGBMGain finds it 64% of the time at n = 5,000. All main effects are found. | The clearest weakness shared by both TFMs. CD-PFN's prior has 8% product mechanisms; GAMformer is main effects only. |
| **Stability on large n** | CD-PFN's losses go with its row subsampling and case-control heuristics; GAMformer's with its 2,048-row context | At n = 5,000, no subsampling (CD-PFN-full) gives about the same recall (0.80 vs 0.78), but the average hides the interaction pair: with subsampling its median rank falls to 454 at p = 4,096, without it stays at 13 | The wrapper heuristics cost stability, and on interactions also accuracy, growing with p as the row budget shrinks (re-analysis 2026-12-02). They cannot explain the n < 300 microarray losses (CD-PFN sees every row there). The seed-only check (1a) is pending. |
| **Validity (noise picked) on p > 512** | CD-PFN −23 pp vs F-Test; GAMformer shows the same against F-Test and RFImportance | Not explained by noise shape (H4 not met, real and synthetic). On real data with p ≤ 256, CD-PFN is among the most valid selectors. | A high-dimensional effect shared by both TFMs, not a preference for prior-like noise. *2026-12-02:* not shared by the univariate TFM selector PACE, which stays as valid as F-Test on p > 512 (0.90). It belongs to the multivariate TFM selectors. |
| **Other TFM selectors** (PACE, Kumo CLS) | PACE (TabICL column encoder + a dependence statistic, one feature at a time) and Kumo CLS are filter-level: +6 to +8 pp vs LGBMGain, slightly better than F-Test and MI. The encoding adds 1–4 pp over the matched Raw statistic. No wide-data weakness of their own; on p > 512 at small k CD-PFN, GAMformer and PACE all end about +16 to +21 pp behind LGBMGain. PACE's 2,000-row cap costs 0.10–0.15 stability vs F-Test. | — | Multivariate TFM selectors are strongest but lose their lead and validity on wide data; univariate ones are weaker but width-insensitive. The TFM representation alone adds little. Row caps cost stability in every TFM wrapper. ([part 0](../part0_diagnosis/README.md#other-tfm-selectors-pace-and-kumo-cls-2026-12-02-exploratory)) |
| **Column order** (part 2) | — | CD-PFN is column-order equivariant by design (score differences about 10⁻⁷). GAMformer's chunks are a random partition of the features. | Symmetry matters for GAMformer (chunking) and the TabPFN family, not for CD-PFN |

**What follows for the plan.**
- **Part 1.** The premise "the prior lacks wide, few-row tables" holds for GAMformer but not for CD-PFN, the model we retrain. The prior properties with the most support are:
  - interaction mechanisms without marginal signal (both kinds of evidence);
  - dense correlation structure, the main untested explanation of CD-PFN's real-data loss.

  Width and n < p stay in the ablation as controls. Before building the prior, rerun the sweep on CD-PFN's own prior and on densely correlated tables (Next steps 2).
- **Limits of the sweep (re-analysis 2026-12-02).** The null result on width is partly built in: added columns are independent of the signal and the 56 correlated decoys do not grow with p (decoy share about 0 at n ≥ 300). The sweep also never tests k < s, and 2b stays at p ≤ 512. Details and fixes: [part 1 README](../part1_prior/README.md#weaknesses-of-the-sweep-re-analysis-2026-12-02-exploratory).
- **Part 2.** CD-PFN serves as an equivariant reference. The symmetry measurement should focus on GAMformer and TabPFN-family importances. The `seed` cluster runs are needed to separate wrapper randomness from column order.
- **Benchmark.** SelectArena's validity test favours univariate filters. Permuted-column noise is not a stricter test than Gaussian noise.
- **Application.** Meteorological fields are wide and densely correlated, so the open correlation question is also the one closest to the application.

## The problem

### Where TFM-based selectors lose

![Improvement over Random by number of features, all methods](figures/fig_1.png)

**Figure 1.** Improvement over a random selection (%) for every method on SelectArena, overall and by number of features. The best method per column is framed.

- **Overall**, LGBMGain leads (28.2), with GAMformer (27.3) and CD-PFN (27.1) right behind.
- **With fewer than 20 features**, both TFM selectors beat LGBMGain (24.7 and 24.0 vs 21.5).
- **With 500–1,999 features**, both fall clearly behind: CD-PFN 13.3 and GAMformer 15.4 vs 19.3 for LGBMGain. This is the bin just beyond CD-PFN's trained width of 512.
- **With 2,000 or more features**, all methods improve a lot over random, but the TFM selectors still trail LGBMGain and LassoNet (58.7 and 55.7 vs about 62).

![Per-dataset error relative to LGBMGain vs number of features](figures/fig_2.png)

**Figure 2.** Each point is one dataset: relative error of the features selected by CD-PFN (left) or GAMformer (right), compared with LGBMGain, at small budgets. Positive means worse. Red diamonds are datasets with fewer rows than features (n < p).

- **Most datasets are ties** (grey band, ±5%): 43 of 71 for CD-PFN, 33 for GAMformer.
- **The large losses are on n < p datasets.** For GAMformer, `nci_prostate_cancer` and `srbct_prediction` are 100% worse or more (clipped), and `nci_pancreatic_cancer` 46% worse. For CD-PFN, `lung_cancer` and `leukemia_allaml` lose 30–40%.
- **CD-PFN also loses on a few large datasets** (`aps_failure`, `miami_housing`, n > 10,000), where it subsamples rows. This is a wrapper effect, not the focus here.

### Why this matters for the thesis

- **The application data are wide.** Wind profiler levels, reanalysis grid points and lagged variables quickly give hundreds or thousands of correlated features, while extreme events (fog, storms, low-level jets) give few useful rows.
- **The losses are a bias of the method.** A selector that has never seen wide, few-row tables misses relevant features and keeps irrelevant ones. Understanding where this comes from is the thesis question.
- **The cause is not yet proven.** On real data, "beyond the trained width" and "fewer rows than features" happen together: 11 of the 17 datasets with p > 512 are microarrays with n < 300. Only controlled synthetic data can separate them. *Update 2026-12-02:* the synthetic sweep separated them. Neither explains CD-PFN's loss; width explains GAMformer's.

## The plan in two parts

| | Part 1: improve the prior | Part 2: measure and use symmetry |
| --- | --- | --- |
| **Question** | Do TFM selectors fail on wide, few-row tables because the prior lacks them, and does adding them fix it? | How much does a TFM selector's answer depend on column order, and can we turn that into better selection? |
| **What we change** | The synthetic training data (the prior), then continued pretraining | Nothing in training: inference with permuted columns |
| **What we measure** | Selection quality on synthetic data with known relevant features; downstream performance on SelectArena | Variability of selected sets and downstream performance across permutations |
| **Success** | Better on n < p and wide data **and** no loss on the rest of SelectArena | Variability quantified; permutation averaging improves stability and, ideally, performance |
| **Thesis link** | Bias from the prior; high-dimensional data | Bias from the architecture; reliability of the selection |
| **Output** | An improved general selector and a study of which prior properties matter | An audit of symmetry for TFM selectors and a cheap stabilizer |

The two parts meet on wide data: the wider the table, the more column orders there are, and the less the model has seen such tables. Part 2 can therefore also tell whether part 1's improved selector is more or less order-sensitive.

**Guardrail (bitter lesson).** The goal is one better general selector, not a method for weather data or microarrays. Every change is judged on the whole of SelectArena, not only on the datasets it targets.

## Part 1 in detail: improve the prior for wide, few-row tables

### Starting point

- **CD-PFN** (`varselpfn`, built on nanoTabPFN) was trained on tables with 8–512 features and 16–1,024 rows. It is open, so its prior and training can be changed.
- **GAMformer** was trained on at most 10 features and 500 rows and handles wider data by splitting features into chunks. It serves as a second model to compare, not as the model to retrain.

### Related work

- **TabPFN-Wide** (Kolberg et al., 2025) is the closest work. It widens synthetic tables (from the TabICL prior) to up to 8,000 features with sparse random projections plus noise, continues pretraining TabPFN v2, and works beyond 50,000 features without losing performance on normal TabArena tasks. It also reads feature importance from attention. It is a predictor, not a trained selector, and its authors name a more advanced high-dimensional prior as open work. Code and weights: [github.com/pfeiferAI/TabPFN-Wide](https://github.com/pfeiferAI/TabPFN-Wide).
- **Larger and more diverse priors for prediction:** TabICL (curriculum up to 60,000 rows), Mitra (which prior properties matter; mixture of priors), TabForestPFN (complex decision boundaries matter more than realism), Real-TabPFN (continued pretraining on real data).
- **Open, as far as found:** changing the prior of a dedicated selector trained with known relevant features, and linking each prior property to a specific selection error.

### Steps

1. **Diagnose on synthetic data (p × n sweep).** Generate tables with known relevant features, p from 64 to 4,096 and n from 60 to 5,000. Run CD-PFN and GAMformer and measure relevant features found, irrelevant features selected, and downstream error. This separates "beyond the trained width" (p > 512 with many rows) from "fewer rows than features" (n < p at any width). **Done** for one generator; results below.
2. **Build a wide, few-row prior.** Extend CD-PFN's prior with tables where n < p, including:
   - many irrelevant features,
   - correlated blocks of features (as in profiler levels or grid points), for example with TabPFN-Wide's sparse projection,
   - near-duplicates of relevant features.
3. **Continue pretraining.** Start from the CD-PFN checkpoint, train on a mix of the original and the new prior (to avoid forgetting), and keep the new model's architecture unchanged.
4. **Evaluate on three levels:**
   - synthetic tables with known relevant features (does the bias shrink?),
   - SelectArena's n < p and p > 512 datasets (does the real-data loss shrink?),
   - all of SelectArena (does anything else get worse?).
5. **Ablate the prior.** Add one property at a time (width only, n < p only, correlated blocks, duplicates) to find which one drives the improvement. This is the part that teaches something about TFMs.

### Step 1 results (2026-12-02)

**Setup.**
- Pre-registered sweep, run on the LISIC cluster through SelectArena's selectors. Code, protocol and full report:
  [`part1_prior/README.md`](../part1_prior/README.md#step-1-results-2026-12-02) (protocol: [`step1_preregistration.md`](../part1_prior/step1_preregistration.md);
  code: `tfmfs.synthetic.copula`, `tfmfs.cluster`, `part1_prior/01a_selectarena_sweep.py`).
- Generator: a Gaussian copula with blocks of 8 correlated features (ρ = 0.6) and 8 relevant features:
  - 3 linear;
  - 3 nonlinear (sin, quadratic, threshold);
  - one pure product pair, which has no marginal effect.

  The other 7 features of each relevant feature's block are correlated decoys.
- Grid: p ∈ {64, …, 4,096} × n ∈ {60, 150, 300, 1,000, 5,000}, binary and regression, 10 replicates.
- Selectors: CD-PFN, CD-PFN without row subsampling, GAMformer, LGBMGain, RFImportance, Lasso, ElasticNet, MI and
  F-Test.
- Downstream: LightGBM and TabICLv2 on held-out rows. A noise-shape test (2b) adds Gaussian, permuted, binary and
  heavy-tailed noise columns.

![Recall@8 by p for each n, all selectors](figures/fig_3.png)

**Figure 3.** Share of the 8 relevant features in each selector's top 8, by number of features p (log scale) for
each row count n. The dotted line marks CD-PFN's trained width (512). Bands are 95% bootstrap CIs over 20
datasets per cell.

- **Width is not CD-PFN's problem.** At n = 5000, CD-PFN's recall relative to LGBMGain, RFImportance and Lasso
  changes by less than 0.05 beyond p = 512. The pre-registered hypothesis H1 is not met.
- **Few rows hurt every method, CD-PFN least** (H2 met).
  - CD-PFN has the highest recall in all 32 cells with n ≤ 1,000. At n = 150 and p = 4,096 it finds 45% of the
    relevant features, against 31% for LGBMGain.
  - Its downstream error is lower than LGBMGain's at n = 150–300, and slightly lower or tied at n = 60 and 1,000.
- **GAMformer does fail with width** (H3 met), and not only through its 2,048-row cap. At n = 1,000 its recall
  falls from 0.73 (p = 64) to 0.22 (p = 4,096).
- **CD-PFN misses pure interactions.** At n ≥ 1,000 it finds every main-effect feature at every width, but the
  product pair only 12–20% of the time. LGBMGain finds the pair 64% of the time at n = 5,000. That explains its
  one clear win:
  - regression RMSE 0.566, equal to an oracle that uses the true features, vs 0.647 for CD-PFN;
  - removing CD-PFN's row subsampling does not close the gap.

  This matches the real-data signal on interaction-heavy datasets ([part 0](../part0_diagnosis/README.md#conclusions), row 7).
- **Noise shape does not explain CD-PFN's validity loss** (H4 not met). It does not prefer Gaussian noise over
  permuted real columns.

**What this changes.**
- By the pre-registered decision rule, the wide-data weakness is "statistical difficulty shared by all methods,
  not specific to the prior", at least for this generator.
- The real-data loss of CD-PFN on p > 512 (Figure 2) is therefore not explained by width or by n < p alone.
  Candidates the generator lacks:
  - dense correlation across hundreds of features, as in microarrays and the meteorological fields;
  - multiclass targets;
  - very small k relative to p.
- For step 2, the prior properties with the most support are now:
  - **interaction mechanisms** without marginal signal;
  - **dense correlation structure**.

  Width and n < p are no longer the main candidates. The ablation in step 5 should include both.
- One check remains before building the prior: rerun the sweep on CD-PFN's own prior and on
  correlated-block tables (`part1_prior/01_sweep_pxn.py`). Inside the trained ranges, the copula generator is
  close to CD-PFN's prior, which may flatter CD-PFN. It also has no dense correlation.

### Baselines

LGBMGain, LassoNet, RFImportance, original CD-PFN, GAMformer, and TabPFN-Wide attention importance.

### What we learn about TFMs

- Whether the wide-data failure of TFM selectors is a prior problem (fixed by training data) or a capacity problem (not fixed).
- Which prior properties matter for selection: width, row count, correlation structure.
- Whether a selector can be widened without forgetting, as TabPFN-Wide showed for prediction.

### Risks

- **Memory:** attention over thousands of features is expensive; it may limit the maximum width in training.
- **Few real test datasets:** SelectArena has only about 17 datasets with p > 512, mostly microarrays. Synthetic results will carry most of the evidence; meteorological data add real wide cases later.
- **The fix may be mostly n < p, not width.** Step 1 decides which, before any training. *Update 2026-12-02:* on the first generator it is neither. Both are shared statistical difficulty, and interactions and correlation structure are the open candidates (see Step 1 results).

## Part 2 in detail: measure and use symmetry

### Why it matters

The order of columns in a table carries no meaning, so a feature selector should give the same answer for any column order. Many TFMs only approximately respect this: TabPFN v2, for example, adds random feature embeddings that break the symmetry. If the selected features change when columns are reordered, part of the selection is noise, and the reported "relevant features" are not reliable.

### Related work

- **Biloš et al. (2026)** measured column-order invariance of TabPFN v2, TabICLv2 and Mitra **for predictions** and proposed fixes that give exact invariance for some permutations. Mitra is column-invariant by design.
- **EquiTabPFN** (NeurIPS 2025) addresses label (class) equivariance.
- **Open, as far as found:** the effect of column order on feature importance and selected sets, and how importance is split between duplicated columns.

### Steps

1. **Measure.** For each selector (CD-PFN, GAMformer, and TFM-based scores such as TabPFN LOCO) and each SelectArena dataset, run the selection under, say, 20 random column permutations. Record:
   - overlap of the selected sets across permutations (Jaccard, Nogueira stability),
   - spread of the downstream error across permutations,
   - how this depends on the number of features and rows.
2. **Separate symmetry from other randomness.** Compare column permutations with seed-only reruns and row-order permutations, so that only the column-order effect is attributed to symmetry breaking.
3. **Test duplicates.** Add exact and noisy copies of relevant features and check whether importance is split between copies, given to one at random, or lost.
4. **Use it.** Average importance scores over permutations (an ensemble over column orders) and check whether this improves stability and downstream performance on SelectArena. Use the spread across permutations as an uncertainty measure for each feature.
5. **Link to part 1.** Repeat the measurement for the widened selector from part 1: does training on wide tables make it more or less order-sensitive?

### Findings so far (2026-12-02)

- **CD-PFN is column-order equivariant by design.** It has no feature-index or random embeddings, and its scores differ across column orders only by float rounding (about 10⁻⁷). Its only randomness is row subsampling and case-control chunks on large data. It is the reference: any order effect in the other selectors is architecture- or wrapper-specific.
- **GAMformer's feature chunks depend on a random partition.** It splits the features into chunks above p ≈ 2²⁰ / n, and each chunk is a separate GAM. In the synthetic sweep, going from p = 2,048 to 4,096 (where chunking starts) costs it another 0.08 recall against LGBMGain (H3c). Column order and seed act through this partition, which makes GAMformer the first target of step 1.
- **Real-data stability losses are tied to wrapper heuristics.** For CD-PFN these are subsampling and case-control; for GAMformer, the 2,048-row context. Step 2 must therefore separate seed randomness from column order. The `seed` cluster experiment (25 seeds vs bootstraps on 15 datasets) does this on real data, but its results are not collected yet.

### What we learn about TFMs

- How far current TFM architectures are from the symmetry they should have, measured where it matters for users: the selected features.
- Whether permutation averaging is a cheap, general fix, or whether symmetry needs to be built into the architecture.

### Risks

- **The effect may be small** for some models. That is still a useful result (a reliability check), but part 2 then becomes a short section rather than a chapter.
- **Cost:** averaging over permutations multiplies inference time by the number of permutations.

## Next steps

1. ~~Run the p × n synthetic sweep (part 1, step 1) to confirm the cause of the wide-data losses.~~ Done 2026-12-02. The cause is not width or n < p for CD-PFN; it is width for GAMformer. CD-PFN's weak spot is interactions.
2. Run CD-PFN-full (no row subsampling) on the 18 SelectArena datasets where the wrapper subsamples rows, through the benchmark's downstream evaluation. This tests whether part of CD-PFN's loss, including on p > 512, is the wrapper's ([part 0](../part0_diagnosis/README.md#cd-pfn-on-subsampled-datasets-2026-12-02-exploratory)). The largest datasets may not fit in memory without subsampling; start with those up to about 20,000 rows.
3. Repeat the sweep on CD-PFN's own prior and on densely correlated tables, to test the remaining explanations of CD-PFN's real-data loss. Fix the sweep's limits at the same time: correlated proxies that grow with p, k < s, an interaction dose-response, 2b at p > 512, multiclass targets.
4. Run the permutation measurement on SelectArena (part 2, step 1); it needs no training and gives a first result quickly. The cluster seed-stability runs (`seed`, robustness check 1a) are still to be collected.
5. Set up continued pretraining of CD-PFN with a prior that adds interaction mechanisms and correlated blocks, and keeps wide, few-row tables (part 1, steps 2–3).
6. Prepare a first wide meteorological dataset (profiler levels or ERA5 fields around coastal events) as a real application test.

## Literature at a glance

- **Pretrained selectors:** [CD-PFN](https://arxiv.org/abs/2611.05966), [GAMformer](https://arxiv.org/abs/2410.04560), [SelectPFN](https://arxiv.org/abs/2610.21950), [LinearPFN](https://arxiv.org/abs/2610.06580), [MambaPFN](https://arxiv.org/abs/2611.04848).
- **Wide data and priors:** [TabPFN-Wide](https://arxiv.org/abs/2510.06162), [TabICL](https://arxiv.org/abs/2502.05564), [Mitra](https://arxiv.org/abs/2510.21204), [TabForestPFN](https://arxiv.org/abs/2405.13396), [Real-TabPFN](https://arxiv.org/abs/2507.03971).
- **Symmetry:** [Biloš et al.](https://arxiv.org/abs/2605.21288), [EquiTabPFN](https://arxiv.org/abs/2502.06684).
- **Benchmark:** [SelectArena](https://arxiv.org/abs/2610.13644).

The full literature review, the Step 1 analysis tables and the other ideas considered are in the long version of this document.
