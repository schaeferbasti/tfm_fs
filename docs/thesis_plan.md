# Feature Selection with Tabular Foundation Models: Thesis Plan

Dec 2, 2026 · @Bastian · agreed with supervisor

## Summary

- **Pretrained feature selectors work.** CD-PFN and GAMformer are among the top three methods on SelectArena, close behind LGBMGain (2026-11-28 snapshot, 71 datasets).
- **They fail in one clear place: wide tables with few rows.** When a dataset has more features than samples (n < p, mostly microarrays), both lose clearly to LGBMGain, GAMformer most. Elsewhere they mostly tie.
- **The likely cause is the prior.** Both selectors learn feature selection from synthetic tables. CD-PFN was trained on at most 512 features and 1,024 rows; the GAMformer checkpoint on at most 10 features and 500 rows. Wide, few-row tables are outside what they have seen.
- **Plan, part 1: improve the prior for wide, few-row tables.** Generate synthetic tables with many features and few rows, continue pretraining a selector on them, and check that it improves on wide data without losing performance elsewhere.
- **Plan, part 2: measure and use symmetry.** A selector should give the same answer whatever the column order. Measure how much the selection and the downstream performance change when columns are permuted, then use this, for example by averaging over permutations.
- **Thesis link.** Both parts study the bias of feature selection methods (relevant features missed, irrelevant ones selected) and target the high-dimensional, interdependent data of the application (meteorological profiles and fields, extreme events). This diverges from the original search-based plan; the supervisor approved the change.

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
- **The cause is not yet proven.** On real data, "beyond the trained width" and "fewer rows than features" happen together: 11 of the 17 datasets with p > 512 are microarrays with n < 300. Only controlled synthetic data can separate them.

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

1. **Diagnose on synthetic data (p × n sweep).** Generate tables with known relevant features, p from 64 to 4,096 and n from 60 to 5,000. Run CD-PFN and GAMformer and measure relevant features found, irrelevant features selected, and downstream error. This separates "beyond the trained width" (p > 512 with many rows) from "fewer rows than features" (n < p at any width).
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

### Baselines

LGBMGain, LassoNet, RFImportance, original CD-PFN, GAMformer, and TabPFN-Wide attention importance.

### What we learn about TFMs

- Whether the wide-data failure of TFM selectors is a prior problem (fixed by training data) or a capacity problem (not fixed).
- Which prior properties matter for selection: width, row count, correlation structure.
- Whether a selector can be widened without forgetting, as TabPFN-Wide showed for prediction.

### Risks

- **Memory:** attention over thousands of features is expensive; it may limit the maximum width in training.
- **Few real test datasets:** SelectArena has only about 17 datasets with p > 512, mostly microarrays. Synthetic results will carry most of the evidence; meteorological data add real wide cases later.
- **The fix may be mostly n < p, not width.** Step 1 decides which, before any training.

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

### What we learn about TFMs

- How far current TFM architectures are from the symmetry they should have, measured where it matters for users: the selected features.
- Whether permutation averaging is a cheap, general fix, or whether symmetry needs to be built into the architecture.

### Risks

- **The effect may be small** for some models. That is still a useful result (a reliability check), but part 2 then becomes a short section rather than a chapter.
- **Cost:** averaging over permutations multiplies inference time by the number of permutations.

## Next steps

1. Run the p × n synthetic sweep (part 1, step 1) to confirm the cause of the wide-data losses.
2. Run the permutation measurement on SelectArena (part 2, step 1); it needs no training and gives a first result quickly.
3. Set up continued pretraining of CD-PFN with a wide, few-row prior (part 1, steps 2–3).
4. Prepare a first wide meteorological dataset (profiler levels or ERA5 fields around coastal events) as a real application test.

## Literature at a glance

- **Pretrained selectors:** [CD-PFN](https://arxiv.org/abs/2611.05966), [GAMformer](https://arxiv.org/abs/2410.04560), [SelectPFN](https://arxiv.org/abs/2610.21950), [LinearPFN](https://arxiv.org/abs/2610.06580), [MambaPFN](https://arxiv.org/abs/2611.04848).
- **Wide data and priors:** [TabPFN-Wide](https://arxiv.org/abs/2510.06162), [TabICL](https://arxiv.org/abs/2502.05564), [Mitra](https://arxiv.org/abs/2510.21204), [TabForestPFN](https://arxiv.org/abs/2405.13396), [Real-TabPFN](https://arxiv.org/abs/2507.03971).
- **Symmetry:** [Biloš et al.](https://arxiv.org/abs/2605.21288), [EquiTabPFN](https://arxiv.org/abs/2502.06684).
- **Benchmark:** [SelectArena](https://arxiv.org/abs/2610.13644).

The full literature review, the Step 1 analysis tables and the other ideas considered are in the long version of this document.
