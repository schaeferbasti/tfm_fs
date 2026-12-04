# Part 2: permutations to understand TFMs and to stabilise selections

**Framing (2026-12-04, agreed).** Part 2 started as "measure and use column-order symmetry". CD-PFN, the strongest
TFM selector, turned out to be column-order equivariant, so the framing is widened: **permutations as a tool**.
Three kinds of permutation fall under it:
- **column order:** does the selection depend on it (the original steps 1–5, now mainly GAMformer and Kumo);
- **row subsamples and seeds:** the randomness from a limited context, and averaging it out (the context-budget
  idea below);
- **value shuffles within a column:** used as a probe of what a TFM's representation encodes. This is the
  Kumo CLS study below, done together with Markus Herre, the author of Kumo CLS.

"Kumo" in this repo means Kumo CLS (`KumoCLSMarkusFeatureSelector` in SelectArena-dev): Kumo-Tabular's forward
pass only up to the CLS row embedding. The whole model is called "full Kumo-Tabular".

| Step (plan) | Script | Status |
|---|---|---|
| 1. Measure variability under column permutations | `01_measure_permutations.py` (synthetic); SelectArena mode (below) | synthetic runs |
| 2. Separate from seed / row-order randomness | same script, `--kinds column row seed`; on real data the cluster experiment `seed` (`tfmfs.cluster`, [README](../src/tfmfs/cluster/README.md): 25 seeds vs bootstraps, CD-PFN and GAMformer, 15 datasets; analysed by `part0_diagnosis/03_robustness.py --seed-runs`) | synthetic runs; local seed preview `02_seed_preview.py` done 2026-12-02 (below); `seed` cluster results not collected yet |
| 3. Duplicates: split, random, or lost? | `03_duplicates.py` using `tfmfs.synthetic.add_duplicates` | to do |
| 4. Permutation averaging + per-feature uncertainty | `tfmfs.selectors.PermutationEnsemble` (`last_std`) | implemented, not evaluated |
| 5. Repeat for part 1's widened selector | rerun step 1 with its checkpoint | to do |
| 6. Context budget: row ensemble and feature chunks for CD-PFN | (below) | idea, not started |
| 7. Kumo CLS: what is in the CLS token, and how to improve it | (below) | designed 2026-12-04; phase 0 (code reading) done, nothing run |

## First finding (2026-12-02): CD-PFN is column-order equivariant by design

`varselpfn/model.py` has no covariate-index or random feature embeddings ("the output is invariant to row order and
equivariant to covariate order"). Measured: max score difference across column orders is about 2e-7 to 5e-7 (float
rounding) at p = 64 and p = 700. So for CD-PFN, and for part 1's widened CD-PFN, column order has no effect; its
only randomness is row subsampling when n exceeds its row budget.

Part 2 therefore needs selectors that break the symmetry:
- **GAMformer**: splits wide tables into feature chunks, so which features share a chunk depends on the order.
- **TabPFN v2 / TabPFN-Wide attention importance**: random feature embeddings.
- **TabICLv2 / Kumo** (e.g. the shuffle importance from `prior_for_tabfs@test_2`): Biloš et al. measured their
  prediction is not order-invariant.

## Conclusions so far (2026-12-02)

- **CD-PFN** is column-order equivariant (above), so it is the reference in every measurement. Any order effect
  is specific to the other models or their wrappers.
- **GAMformer** is the first real target.
  - Above p ≈ 2²⁰ / n, it splits the features into a random partition of chunks, each fitted as a separate GAM.
  - In the part 1 sweep, the step from p = 2,048 to 4,096 (where chunking starts) costs it another 0.08 recall
    against LGBMGain (H3c, [part 1](../part1_prior/README.md#step-1-results-2026-12-02)).
  - Column order and seed act through that partition.
- **Real-data instability is mostly wrapper randomness.**
  - CD-PFN: row subsampling and case-control chunks. GAMformer: one 2,048-row context drawn per fit.
  - This is in [part 0](../part0_diagnosis/README.md#conclusions), rows 3–4.
  - So step 2 (separate column order from seed and row-order randomness) comes before any claim about symmetry.
    The `seed` cluster runs provide it on real data and are still to be collected.
- **Next measurements:**
  - GAMformer at p > 2²⁰ / n under column permutations vs seeds;
  - TabPFN-family importances (random feature embeddings);
  - then step 4, permutation averaging.
  - Possibly first: the context-budget idea below, which targets a loss already measured.

## Idea (2026-12-04, not started): how should CD-PFN spend its context?

**Why.** CD-PFN, the strongest TFM selector, does not depend on column order, so a column-order study mostly
concerns the weaker selectors. The randomness and losses measured so far come from the limited context instead:
- one row subsample per fit costs stability and, on interactions, accuracy (part 0 rows 3–4; seed preview above);
- with all rows, CD-PFN closes about a third of its gap to LGBMGain on the 18 subsampled SelectArena datasets
  (part 0, 2026-12-03).

A TFM has a fixed context (about rows × columns), so on large or wide data something has to give. How to spend
it is a property of TFM selectors in general, and a design choice for a better selector.

**Compare, on the same datasets:**

| Variant | What it does |
|---|---|
| A. Default | one row subsample at `row_budget(p)` |
| B. All rows | `max_rows=None` (SelectArena split 0 done: `CDPFNAllRowsFeatureSelector`) |
| C. Row ensemble | several row subsamples, scores averaged (averaging over seeds instead of column orders) |
| D. Feature chunks | random column groups, each run with more rows, scores averaged over several partitions (GAMformer's strategy applied to CD-PFN) |

**What it would show.**
- Whether a TFM selector is limited more by too few rows or by too many columns at once, and what each costs
  for main effects, interactions and correlated decoys (synthetic copula data, known truth).
- Whether C or D is a better selector without retraining (the 18 subsampled SelectArena datasets). Part 1's
  prior can be added on top.
- GAMformer's chunking question, measured on the stronger model: D finds the product pair only when both of
  its features share a chunk.

**First steps.**
1. C locally on the seed preview (`02_seed_preview.py`, 6 seeds per dataset): average the scores over seeds and
   check the pair rank and the top-k stability. Later the same with the 25 seeds per real dataset of the `seed`
   cluster experiment.
2. D as a wrapper in `tfmfs.selectors`, first on copula data, then the 18 datasets on the cluster.

The column-order test of GAMformer and Kumo then becomes optional, at narrow width only (p ≤ 240, no chunks or
blocks), where the order effect is not mixed with the wrappers' seeded splits.

## Kumo CLS study (design 2026-12-04; phase 0 done, nothing run)

Together with Markus Herre, the author of Kumo CLS.

**The general question:** what is in a TFM's CLS token, and how can we improve it, both for feature selection
and for the TFM itself?

**Where Kumo CLS stands** (SelectArena-dev leaderboard artifact `main_figure.csv`, read 2026-12-04):

| Method | Elo | Stability | Validity |
|---|---|---|---|
| LGBMGain | 1357 | 0.578 | 0.665 |
| CD-PFN | 1317 | 0.513 | 0.774 |
| RFImportance | 1291 | 0.643 | 0.669 |
| **Kumo CLS** | **1280** | **0.512** | **0.829** |
| MI | 1232 | 0.647 | 0.785 |
| F-Test | 1217 | 0.679 | 0.846 |

Kumo CLS is clearly above the filters in performance (+48 Elo over MI, +62 over F-Test). It is nearly as valid
as F-Test. Its weakest point is stability. (Part 0's split-0 effect sizes put it "about level with F-Test and MI";
the Elo over all splits is the better summary.)

**Targets.** A Kumo-CLS-based selector should be:
- better than **LGBMGain in performance** (Elo > 1357; now −77);
- better than **F-Test in stability** (> 0.679; now −0.17);
- better than **F-Test in validity** (> 0.846; now −0.02).

### Phase 0 (done 2026-12-04): what the code does

Read from NVIDIA's `sdm` at commit `98f61289` (the version SelectArena-dev uses: `sdm/models/kumo/tabular/`,
`sdm/processing/`) and SelectArena-dev's `methods/kumo_cls_markus.py`. Kumo-Tabular Large, encoder part:

1. **Preprocessing** (`recipe.py`), per estimator: standardise, then one of four transforms chosen round robin
   (identity, power transform, robust scale with soft clipping, rank-Gaussian), random sign flips, a random
   column order (`ShuffleColumns`), at most 500 columns. Classes are shifted at random. Kumo CLS calls the model
   with `num_estimators=1` and a fixed seed, so it uses **one** random column order, sign pattern and transform.
   The same seed is used for the unshuffled and every shuffled pass, so these choices are equal across them.
2. **Cell tokens** (`tabfm/cell_embedding.py`): token c combines the cells of columns c, c+1 and c+3 (mod C,
   `group_size=3`) with learned Fourier features. **Each column enters 3 tokens**, together with different
   neighbours. So shuffling column j changes 3 tokens, and **which columns share a token depends on the column
   order**.
3. **The label is added to every cell of every context row** (`row_embedding.py`:
   `x[..., :R_train, :, :] += y_emb`). Query rows get no label.
4. **6 encoder layers**, each:
   - a column-wise stage: induced attention over the rows, with keys and values from the labelled context rows
     only. Here each token sees the joint distribution of its columns and y;
   - a row-wise stage: attention over the row's feature tokens and 4 readout tokens, **with rotary position
     embeddings (RoPE)**, so the position of a token in the row matters.
5. **CLS:** in the last layer only the 4 readout tokens are updated. After an RMS norm they are concatenated:
   4 × 256 = 1,024 numbers per row. The ICL transformer, which never runs in Kumo CLS, takes it from there.

**What Kumo CLS computes from this** (SelectArena-dev):
- At most 4,096 rows, all used **as context rows**. The single query row is dropped from E.
- Blocks of at most 240 columns (a seeded random partition), each embedded alone.
- Per feature, **one** shuffle of its values across the rows (drawn from the same `_rng` as the row subsample
  and the blocks).
- Score = mean over rows of ‖E(shuffled) − E‖, divided by the mean ‖E‖.

**What follows for the design:**
- **Every row that is scored carries its own label in each of its cells.** So the score mixes two things:
  how much the encoder's view of x_j depends on y (column stage), and the row's own label. Any probe from CLS to
  y on these rows leaks the label. Probes and a label-free score must use query rows (embedded without label,
  same context).
- **Column order matters twice:** through the token grouping (c, c+1, c+3) and through RoPE. Kumo's own
  predictions average over random column orders (estimators); Kumo CLS uses one. This is the clearest link to
  the rest of part 2.
- **The randomness of a Kumo CLS run** has five sources: the row subsample, the block partition, the shuffle per
  feature, the recipe (column order, signs, transform) and the bootstrap. Only the last one is wanted. This is
  the first suspect for the stability gap.

### The data

| Kind | What it is | Why |
|---|---|---|
| **Synthetic** | The copula tables of part 1: 8 known relevant features (3 linear, sine, quadratic, threshold, and a product pair with no marginal effect), correlated but irrelevant decoys, noise. Plus irrelevant but "distinctive" columns: high-cardinality categories, heavy-tailed and bimodal noise, an exact copy of a relevant feature | Full control. CD-PFN, LGBMGain and the filters already have results on the same tables (reuse the sweep's dataset seeds) |
| **Semi-synthetic** | Real X from 6–10 SelectArena datasets (spread over `interaction_gain`, size and feature types), with y generated from known real columns: main effects and a pair | Known truth under real feature structure (categoricals, missing values, real correlations) |

- **Size:** p = 64 (within Kumo's pretraining range of ≤ 100 columns) and p = 200 (beyond it), both in one
  240-column block. n from 200 to 4,000, below the 4,096-row cap. Regression and binary, which use separate
  checkpoints.
- **Difficulty in steps:** signal strength (including weak main effects), n, and the strength of the product
  pair. On the copula data every good method finds the main effects (CD-PFN ranks them first at every p for
  n ≥ 1,000), so a fixed easy setting would not separate methods.
- **Paired comparisons:** each feature's shuffle is seeded by its name, and the recipe seed is fixed, so all
  variants and conditions see the same randomness.

### Phase 1: pilot, then pre-registration

A few small runs to set the difficulty steps (no metric stuck at 0 or 1) and the number of tables per setting.
Then a short written pre-registration: the hypotheses of A1, A3 and A4, the primary metrics, the unit of analysis
(a table, paired comparisons), BH correction, the decision rule for B, and that the variants for SelectArena are
chosen only from synthetic and semi-synthetic results.

### Phase 2, question 1: what is in the CLS token?

Run on Kumo and, for comparison, on TabICL, which also compresses each row into CLS tokens (and which PACE
already loads). If both agree, the finding is about TFMs, not only about Kumo.

| | Experiment | What it tells us |
|---|---|---|
| **A1** | **Target swap:** same X, y generated from a *different* known set of features. Does the score follow the new relevant set? Also the label share of the score: score(true y) − score(swapped y) | Whether the CLS sensitivity is about relevance or about the structure of the features. A swapped target stays realistic, unlike a shuffled y |
| **A2** | **Context rows vs query rows:** the same rows scored as context (own label in every cell, as now) and as queries (no label, same context) | How much of the current score is the row's own label, and how good a label-free score is |
| **A3** | **Score by feature type,** each with a normal and a **conditional shuffle** (values swapped only between rows that are similar on the correlated block) | Which signal the CLS reacts to: does it see the product pair that filters miss? Does it confuse distinctive noise or decoys with relevance? The conditional shuffle tells whether decoy mistakes are Kumo's or come from the impossible rows a plain shuffle creates |
| **A4** | **Probes** on query rows, cross-validated ridge: CLS → y and CLS → each x_j, next to the same probes on raw X and on a random projection of the same width (1,024) | How much information about y the CLS holds, and whether it keeps relevant features better than noise. Read as "what is present"; the shuffle scores say what the encoder reacts to |
| **A5** | **Per token and per layer:** the 4 readout tokens separately, and the readout tokens after each of the 6 layers | Whether one token carries the label information, and where in the encoder relevance appears |
| **A6** | **Column order:** reruns with permuted columns, everything else fixed; does a feature's score depend on which columns share its tokens (c, c+1, c+3) and on its position (RoPE)? | The original symmetry question of part 2, with two known mechanisms |

A1, A2, A3 and A4 come first.

### Phase 3, question 2: a better CLS selector

| | Variant | Targets | Matched baseline |
|---|---|---|---|
| B0 | Current Kumo CLS, rerun in our pipeline | — | — |
| B1 | **Averaging out the wrapper's randomness:** several Kumo estimators (column orders, sign flips, transforms: Kumo's own ensemble) and several shuffles per feature | Stability | B0 at equal compute where possible |
| B2 | **Probe score:** a CLS → y probe fitted on query rows; score = how much its loss grows when j is shuffled | Performance (only the CLS directions that matter for y) | The same probe on raw X |
| B3 | **Label-free scoring:** score on query rows instead of context rows (if A2 shows the own label distorts the score) | Performance, validity | B0 |
| B4 | **Shadows:** shuffled copies of all features as a noise threshold | Validity | B0 |
| B5 | **Pair score:** score(j, k) − score(j) − score(k) among the top m features | Performance on interactions | Pair scores without Kumo (raw X or LightGBM) |
| B6 | **Group shuffle:** shuffle correlated features together | Decoys, validity | B0 |

Which variants are built depends on phase 2:
- If the score barely follows the target (A1), B2 is the main route.
- If the own label dominates the score (A2), B3.
- If the pair is invisible (A3), B5 is dropped.
- If one token or layer carries y (A5), B2 uses it.

**Evaluation:**
- **Synthetic and semi-synthetic:** recall@8, AUPRC, rank of the product pair, decoy share.
- **SelectArena:** the 1–2 best variants on a subset of datasets first, then the full benchmark (performance,
  stability, validity).

**Decision rule (fixed in advance):**
- A variant is a success if it reaches the targets: Elo above LGBMGain, stability and validity above F-Test.
- It is progress if it closes a pre-stated share of a gap (for example half of the 77 Elo, or of the 0.17
  stability) without losing on the other two.
- It must beat its matched baseline, so that the gain comes from Kumo, not from the readout.

### Phase 4 (later, open): improving the CLS token itself

Phases 2–3 change only how the CLS is read. If they show what the CLS lacks for feature selection (for example
label-relevant compression, or interactions), the next step is to change the encoder:
- fine-tune or continue pretraining Kumo's encoder with an auxiliary objective on the CLS, for example that its
  shuffle sensitivity matches the known relevant features of synthetic tables (as CD-PFN learns it), using the
  part 1 prior;
- check whether this also helps Kumo's predictions (wide data, noise robustness): a CLS that keeps the relevant
  features may predict better too.

**Risk:** Kumo's training recipe and prior generators are not released (as of the survey record), so continued
pretraining would rely on our own prior and the `sdm` modules. Decide after phase 3.

### Cost

One score costs (p + 1) encoder passes per shuffle and estimator: 65 at p = 64. B1 multiplies this by the
number of estimators and shuffles, pair scores by about m² (256 for m = 16). Probes are cheap. One synthetic
table takes minutes on a GPU; SelectArena scale runs on the cluster GPU last.

### Open, to settle with Markus

- What `m-herre/kumo-cls-studies` already measured; A1, A4 or B1 may exist.
- Whether the phase 0 reading matches his understanding (own label in context cells, token grouping, RoPE).
- The pre-registration (phase 1).

## Seed preview (2026-12-02): what CD-PFN's seed changes

Script: `02_seed_preview.py` (local; outputs in `results/part2/seed_preview/`). Default CD-PFN, seeds 0–5, on
three copula datasets with n = 5,000, where the wrapper subsamples rows. Only the seed changes between runs, so
every difference comes from which rows are kept. One dataset per setting: a preview, not a measurement.

| Dataset (rows kept) | top 8: Jaccard / Nogueira | top 8: in every seed / ever | top 16: Jaccard / Nogueira | top 16: in every seed / ever |
|---|---|---|---|---|
| p = 1,024, regression (53%) | 0.82 / 0.90 | 7 / 11 | 0.44 / 0.61 | 7 / 38 |
| p = 1,024, binary (53%) | 0.61 / 0.76 | 6 / 17 | 0.30 / 0.45 | 6 / 53 |
| p = 4,096, regression (20%) | 0.60 / 0.75 | 6 / 18 | 0.23 / 0.37 | 6 / 66 |

- **The relevant features are stable.** The 6 main effects are in the top 8 for every seed, at ranks 0–6, and
  their scores do not move (relative score std ≈ 0: they are saturated).
- **Everything else is a lottery.** The features "in every seed" are exactly the relevant ones. The remaining
  slots are filled by noise features with near-zero scores, and which ones changes with the seed: up to 66
  different features enter the top 16 over 6 seeds at p = 4,096.
- **Borderline signal flips.** At p = 1,024 (regression) one pair feature sits at rank 5–6 in every seed; the
  other is at rank 7 in three seeds and 14–26 in the others, so it is in or out of the top 8 depending on the
  seed. On binary and at p = 4,096 the pair is not found by any seed (ranks 85–2,097).
- **Fewer rows kept, less stable:** top-16 Nogueira 0.61 at 53% of rows vs 0.37 at 20%.

**What it means.** Seed instability is large in the Nogueira numbers but sits almost entirely in slots beyond
the strong features. It barely changes which relevant features are found, so it costs little downstream, but it
does make stability metrics look bad at large k. Averaging scores over seeds, or using all rows (CD-PFN-full),
should remove most of it. On real data with weaker signals more features are borderline, so the effect on
relevant features may be larger there; the `seed` cluster experiment measures that.

## On SelectArena

SelectArena's `extra_benchmark` already runs selection-only reruns with modes `stability` (bootstrap) and
`validity` (noise). Column permutation, row order and seed are natural extra modes there, which gives the real-data
measurement (with Nogueira stability on the same footing as the existing stability numbers).
