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
| 2. Separate from seed / row-order randomness | same script, `--kinds column row seed`; on real data the cluster experiment `seed_stability` (`tfmfs.cluster`, [README](../src/tfmfs/cluster/README.md): 25 seeds vs bootstraps, CD-PFN and GAMformer, 15 datasets; analysed by `part0_diagnosis/03_robustness.py --seed-runs`) | synthetic runs; local seed preview `02_seed_preview.py` done 2026-12-02 (below); `seed_stability` cluster results not collected yet |
| 3. Duplicates: split, random, or lost? | `03_duplicates.py` using `tfmfs.synthetic.add_duplicates` | to do |
| 4. Permutation averaging + per-feature uncertainty | `tfmfs.selectors.PermutationEnsemble` (`last_std`) | implemented, not evaluated |
| 5. Repeat for part 1's widened selector | rerun step 1 with its checkpoint | to do |
| 6. Context budget: row ensemble and feature chunks for CD-PFN | (below) | idea, not started |
| 7. Kumo CLS: what is in the CLS token (Q1), and how to use it for selection (Q2); main line since 2026-12-07 | `03_cls_probe.py`; cluster `cls_probe` | designed 2026-12-04; phase 0 done; first experiments (E1–E3) written 2026-12-07, run on calculco 2026-12-07 (280/280 ok), analysed 2026-12-09 ([first results](#first-results-2026-12-09-exploratory)) |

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
    The `seed_stability` cluster runs provide it on real data and are still to be collected.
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
   check the pair rank and the top-k stability. Later the same with the 25 seeds per real dataset of the `seed_stability`
   cluster experiment.
2. D as a wrapper in `tfmfs.selectors`, first on copula data, then the 18 datasets on the cluster.

The column-order test of GAMformer and Kumo then becomes optional, at narrow width only (p ≤ 240, no chunks or
blocks), where the order effect is not mixed with the wrappers' seeded splits.

## Kumo CLS study (design 2026-12-04, refocused 2026-12-07; phase 0 done, first experiments ready to run)

Together with Markus Herre, the author of Kumo CLS. *2026-12-07:* this is now the main line of part 2 (agreed with
Markus): **Q1, what is encoded in the CLS tokens, and Q2, how can we use it for feature selection.** Improving the
CLS itself (phase 4) comes after.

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

### First experiments (2026-12-07): what is in the CLS, and what it gives for selection

**What makes them feasible now: reading the CLS is cheap, shuffling is not.** One encoder pass embeds every row.
A probe, a CKA or a retention measurement needs one pass per context labelling; a shuffle score needs p + 1 passes.
So the Q1 measurements run on every table, and the scores of Q2 that can be read off the same passes come for free.
One cluster experiment, `cls_probe` (GPU, 280 jobs; checked locally on CPU 2026-12-07):

- **Data:** the probe tables of `tfmfs.synthetic.probe`: synthetic copula tables with known truth and 3
  semi-synthetic ones (real X, y from 8 known columns); targets a / b on the same X; 4 signal levels; p = 80, 200;
  n = 200–4,000 context rows.
- **Per table:** B0 (published Kumo CLS), the shuffle conditions (A1–A5), the atlas (E1) and the free scores (E2).
- **No real data in this round** (decided 2026-12-07): without ground truth it would only give probe quality and
  score stability, too little for its cost.

**Context and query rows.** Each table has n labelled **context** rows (the table Kumo CLS would see; n is the
difficulty knob) and **2,000 extra unlabelled query rows** from the same distribution. Query rows never carry a
label and do not see each other or change the context, so whatever their CLS holds about y came through the
context (phase 0). Kumo's preprocessing is fitted on the context only (sdm's tests: `fit(context).transform(query)`;
and changing one query row changes only that row's embedding, checked 2026-12-06), so adding query rows does not
change what Kumo does with the context. All probes are 5-fold cross-validated ridge on the query rows, so they are
equally reliable at every n. The semi-synthetic tables take the query rows from the dataset itself: at most half
its rows (`qsar_biodeg`, 1,054 rows: 527 context, 527 query; `polish_companies_bankruptcy`: 3,790 + 2,000;
`superconductivity`: 4,000 + 2,000).

**E1: the CLS atlas (Q1).** The same X is embedded three times, with the context labelled by the true y (`own`),
by the other target's y on the same X (`other`: still a supervised task, with a different relevant set) and by
permuted labels (`perm`: the null, where the labels carry no information). We care only about the supervised
setting; the labellings measure how much the labels shape the CLS, which decides whether a Kumo CLS score
follows relevance or the structure of X. For each labelling:

| Measurement | Question | Reading |
|---|---|---|
| Probe of y and of the noiseless signal f, next to raw X and random ReLU features (width 1,024) | How much does the CLS know about y? | CLS > raw X: the encoder computes useful nonlinear features. CLS ≈ random features: nothing beyond a generic expansion |
| Probe of each component of f: linear, sin, quadratic, threshold, **the product x₆·x₇** | Which kinds of signal does it make linearly readable? | The product is invisible to univariate filters; if the CLS reads it, Kumo has an advantage on interactions |
| **Label steering:** f under `own` vs `other` vs `perm` labels; CKA between the embeddings | Is the CLS a supervised summary (shaped by the context labels) or a generic one? | f_own read better from `own` than from `other`/`perm`: supervised. CKA near 1: the labels barely change the embedding |
| **Retention** of each x_j (R² of x_j from the CLS), by type: relevant, the other target's relevant, decoy, noise, distinctive noise | Does it keep what matters for its target, and drop the rest? | Relevant > other target's relevant under `own`, and the reverse under `other`: label-aware compression |
| The y and f probes per layer (6 layers) | Where in the encoder does the label information enter? | Rises late: the readout tokens; early: the column stage |

**E2: free scores (Q2).** Read off the same passes, scored like the selectors (recall@8, AUPRC):

| Score | Definition | Extra cost |
|---|---|---|
| probe score (B2) | increase of the cross-fitted CLS → y probe's squared error when x_j is shuffled in the query rows only | none (uses the `qonly` passes) |
| retention | R² of x_j from the CLS (labels `own`) | none |
| steering | retention under `own` minus under `perm` (also minus `other`) | none |

These three scores are a secondary result (decided 2026-12-07): kept because they cost nothing.

**E3: the shuffle conditions (A1–A5 below).** Context vs query rows (does B0 mostly measure the row's own label?),
plain vs conditional vs query-only shuffles, the label share under the target swap, per token and per layer. The
plain shuffle scored on the context rows is B0's computation with paired randomness, so B0 vs `plain_ctx` is
Kumo CLS's own randomness.

**What each outcome would mean for Q2:**
- CLS clearly above raw X and steered by the labels → read the CLS with a target-aware head: the probe score (B2).
- Not steered (`own` ≈ `perm`) → the CLS is a generic row summary; Kumo CLS's selection power then comes from the
  context rows' own labels (E3: context ≫ query score), and a label-free query score (B3) would be closer to
  "structure" than to relevance.
- The product read from the CLS but missed by the shuffle scores → a pair score (B5) is worth building.
- The free scores as accurate as B0 → a cheaper selector without new passes (stability then on SelectArena).

**Plan for the meeting with Markus (2026-12-09).**

| When | What |
|---|---|
| ~~now~~ | ~~pull this repo on calculco, install, smoke test~~ done 2026-12-07 |
| ~~+1 h~~ | ~~submit `cls_probe` (280 jobs)~~ done 2026-12-07: OAR array 20958–20961, 4 workers on chimay33 |
| ~~+~12 h~~ | ~~collect; `03_cls_probe.py`~~ done: 280/280 ok, no reruns; analysed 2026-12-09 |
| before the meeting | a one-page summary: E1 tables (probes, steering, retention, layers), E2 vs B0, E3; the questions below. Results: [First results](#first-results-2026-12-09-exploratory) |

Total compute: estimated 13 GPU-hours, measured 28 GPU-hours (sum of job wall times; about 8 h on 4 A100s).

**Bring to the meeting** (to decide with Markus): whether the phase 0 reading is right (own label in every
context cell, token grouping, RoPE); what `m-herre/kumo-cls-studies` already measured; which of B2/B3/B5 to build
first; and the pre-registration of the confirmatory run (the pilot's difficulty steps fix the grid).

#### First results (2026-12-09, exploratory)

`cls_probe` on calculco (2026-12-07): 280/280 tables ok (208 synthetic, 72 semi-synthetic). Analysis:
`03_cls_probe.py --runs <cluster>/cls_probe` → `results/part2/cls_probe/` (the CSVs are committed with this note).
Nothing here is a test: about 4 tables per cell and one repetition, so recall@8 moves in steps of about 0.03.

**Q2: the free probe score beats published Kumo CLS everywhere.** Mean over all settings (`per_table.csv`):

| Score | recall@8 semi | recall@8 synth | AUPRC semi | AUPRC synth | decoy share of top 8, semi / synth |
|---|---|---|---|---|---|
| **probe (B2)** | **0.73** | **0.76** | **0.83** | **0.79** | 0.23 / 0.12 |
| qonly_qry (label-free, B3) | 0.63 | 0.63 | 0.71 | 0.64 | 0.32 / 0.20 |
| plain_ctx / plain_qry | 0.57 / 0.58 | 0.66 / 0.66 | 0.64 | 0.68 | 0.30 / 0.19 |
| cond_ctx / cond_qry | 0.58 / 0.58 | 0.65 / 0.65 | 0.65 | 0.68 | 0.29 / 0.23 |
| b0 (published Kumo CLS) | 0.55 | 0.65 | 0.63 | 0.68 | 0.33 / 0.22 |
| retain | 0.39 | 0.61 | 0.42 | 0.63 | 0.45 / 0.22 |
| steer / steer_other | 0.31 / 0.27 | 0.19 / 0.16 | 0.36 / 0.33 | 0.23 / 0.19 | — |

- The probe score is best in every kind × task block (binary: semi 0.65 vs b0 0.46, synth 0.68 vs 0.54;
  regression: 0.82 vs 0.65, 0.84 vs 0.76). Its gain is largest in the hard cells: synthetic p = 80, n = 200,
  binary, medium signal 0.78 vs 0.34; weak 0.59 vs 0.28. It also has the fewest decoys in the top 8 and the best
  product-pair rank on synthetic tables (49 vs 64 for b0; on semi-synthetic tables tied with `qonly`, 12.6 vs 17.5).
- **The shuffle details don't matter much.** b0, plain and conditional shuffles are within about 0.03 of each
  other. So b0's own randomness (b0 vs `plain_ctx`) and the impossible rows of a plain shuffle (plain vs `cond`)
  cost little accuracy. Whether they cost stability is not measured here.
- **A2: context ≈ query rows.** Scoring the same shuffle on the labelled context rows or on unlabelled query rows
  gives the same recall (0.57 vs 0.58 semi, 0.66 vs 0.66 synth), and the same per token and per layer
  (`a5_tokens_layers.csv`). So **b0 is not mainly the row's own label**, against the phase 0 suspicion.
- The label-free `qonly` score beats b0 on semi-synthetic tables (0.63 vs 0.55) and is slightly below it on
  synthetic ones (0.63 vs 0.65).
- Retention and steering are poor scores (steering near chance). Drop them as selectors.
- **Difficulty grid:** 51 cell × condition entries at chance (mostly synthetic `very_weak` and n = 200 binary),
  33 at the ceiling (mostly regression at n = 4,000). Useful for the pre-registration's difficulty steps.

**Q1: what is in the CLS.** Probes are 5-fold ridge on query rows, R² (medians, `e1_atlas.csv`):

| Probe target | synth: own | other | perm | random ReLU | semi: own | other | perm | random ReLU |
|---|---|---|---|---|---|---|---|---|
| f (own target's signal) | **0.85** | 0.54 | 0.47 | 0.59 | **0.96** | 0.83 | 0.86 | 0.24 |
| y | 0.71 | 0.52 | 0.48 | 0.56 | 0.80 | 0.71 | 0.74 | 0.46 |
| linear parts | 1.00 | 0.84–0.89 | 0.69–0.80 | 0.95–0.96 | 0.99 | 0.93–0.95 | 0.95–0.97 | −0.11–0.43 |
| sin / quadratic / threshold | 0.98–0.99 | 0.33–0.59 | 0.29–0.52 | 0.23–0.66 | 0.97–0.98 | 0.70–0.83 | 0.74–0.90 | 0.28–0.45 |
| **product x₆·x₇** | **0.10** | 0.03 | 0.00 | 0.18 | 0.81 | 0.67 | 0.69 | 0.53 |

- **The CLS is a supervised summary: the context labels steer it.** The own target's f is read much better under
  the own labelling than under the other target's or permuted labels, and the reverse for f_other (synthetic
  0.54 own vs 0.85 other). Linear CKA between own and other/perm embeddings falls through the layers (synthetic:
  0.53 → 0.29 / 0.16 at the CLS; semi: 0.80 → 0.66 / 0.72). The y and f probes rise steadily over the 6 layers
  under `own` (synthetic f 0.56 → 0.83) but much less under `other`/`perm`, so the label information builds up
  through the encoder, not only in the readout (`e1_layers.csv`).
- **It makes nonlinear main effects linearly readable** (synthetic: sin, quadratic, threshold at 0.98–0.99 vs
  0.14–0.71 for raw X or random features), but only under its own labels.
- **It does not encode the pure product** on synthetic data (0.10, below random ReLU features). This matches the
  interaction weakness of the other TFM selectors (part 1). The semi-synthetic 0.81 is likely not a real
  interaction read-out: real columns are correlated, so the product has marginal signal there.
- **Retention is label-aware** (`e1_retention.csv`, R² of x_j from the CLS, mean): relevant features are kept
  better under the own labels (linear 0.92, sin 0.89, threshold 0.92) than under the other target's (0.82, 0.76,
  0.79); the other target's relevant features the other way round (0.76 own vs 0.86 other). With permuted labels
  the CLS keeps more noise (0.62 vs 0.40), missing-value and odd columns (missing40 0.54 vs 0.28, highcard 0.21–0.24
  vs 0.06–0.07): without meaningful labels it falls back to a generic summary of X.
- **A1, target swap:** only about half of a relevant feature's b0 score disappears when the target is swapped
  (median label share 0.50 semi, 0.56 synth; `qonly` 0.60 / 0.68). The rest of the score does not depend on the
  label.
- **A3, feature types** (mean percentile rank under b0, synthetic): main effects 0.90–0.93, interaction members
  0.56, decoys 0.59, noise 0.40; the exact copy of a relevant feature 0.79. Distinctive noise is ranked at or *below*
  plain noise (bimodal 0.20, missing40 0.14, highcard 0.26–0.40, heavy tail 0.39), so Kumo CLS is not fooled by
  odd columns.

**Caveats.**
- The raw-X ridge probe fails on the semi-synthetic tables (R² −2 to −134: unscaled, heavy-tailed real columns),
  so there compare the CLS with the random-ReLU baseline, not with raw X.
- **Data source of the semi-synthetic tables:** all 72 record `data_source = data_foundry_container`, not
  `tabarena_task` (the TabArena cache was not found). X is the same dataset; whether its preprocessing exactly
  matches what the benchmark feeds Kumo CLS is not checked.
- Target b is a correlated proxy of target a (latent ρ = 0.6, see the deviations), which makes the
  own-vs-other contrasts conservative.

**What follows (to discuss with Markus).**
- Build **B2, the probe score**, first. It is the best score here and costs no extra passes. Then measure its
  stability and validity on SelectArena, the targets that matter (stability is Kumo CLS's weak point).
- B3 (label-free) is a second candidate. B5 (pair score) has little support: the CLS does not hold the pure
  product, so a pair score from it would have nothing to read.
- Since b0 ≈ plain ≈ conditional in accuracy, the stability gap must be looked for in the randomness (row
  subsample, blocks, recipe, one shuffle per feature), not in the shuffle type.

#### Design details

**The data.**

| Kind | What it is | Why |
|---|---|---|
| **Synthetic** | The copula design of part 1: 8 known relevant features (3 linear, sine, quadratic, threshold, and a product pair with no marginal effect), correlated but irrelevant decoys, noise. Plus irrelevant but "distinctive" columns: high-cardinality categories, heavy-tailed and bimodal noise, 40% missing, an exact copy of a relevant feature | Full control |
| **Semi-synthetic** | Real X (AutoGluon-preprocessed, as the benchmark feeds Kumo CLS) of 3 SelectArena datasets, y from 8 known numeric columns with the same roles | Known truth under real feature structure |

- **Size:** p = 80 (inside Kumo's pretraining range of ≤ 100 columns) and p = 200 (beyond it), both in one
  240-column block. n (context rows) from 200 to 4,000, below the 4,096-row cap, plus 2,000 query rows. Regression
  and binary, which use separate checkpoints.
- **Difficulty in steps:** `signal` (strong / medium / weak / very weak: regression noise sd 0.25–2, binary logit
  slope 4–0.5; medium = the part 1 sweep's), n, and the product weight (`pair` 1 or 2). On the copula data every
  good method finds the main effects (CD-PFN ranks them first at every p for n ≥ 1,000), so a fixed easy setting
  would not separate methods.
- **Target swap:** target a = first member of the 8 signal blocks, target b = fifth member of the *same* blocks,
  same X. The signal f depends only on (X, target, pair), the noise also on (task, signal), so difficulty steps
  share f exactly.
- **Paired comparisons:** each feature's shuffle is seeded by its name and the mode, and Kumo's recipe seed is
  fixed, so all variants, conditions and targets see the same randomness.

**Code** (written 2026-12-06, extended 2026-12-07):

| Part | Where |
|---|---|
| Probe tables (+ f and its components as probe targets) | `tfmfs.synthetic.probe` |
| Controlled scorer, labellings, atlas, probe score | `tfmfs.selectors.kumo_cls` (`shuffle_scores`, `atlas`) |
| B0 | `tfmfs.selectarena.selectors` (published Kumo CLS, SelectArena-dev) |
| Grid | `tfmfs.cluster.experiments.jobs_cls_probe` (frozen list `jobs_cls_probe.jsonl`) |
| Analysis | `03_cls_probe.py` → `results/part2/cls_probe/` (`difficulty.csv` incl. the free scores; A1, A3, A4, A5; `e1_atlas`, `e1_layers`, `e1_cka`, `e1_retention`) |

**Deviations from the 2026-12-04 design:** p = 80 instead of 64 (the 9 distinctive columns need room in the noise
blocks); target b swaps *within* the signal blocks (at p = 80 there are no 8 further blocks), so a and b are
correlated proxies of each other (latent ρ = 0.6), which makes A1 and the steering test harder, not easier; the
random-feature baseline uses ReLU features (a linear projection would add nothing over ridge on raw X); TabICL is
not in the first experiments; the pre-registration comes after these exploratory runs, not before. Changes of
2026-12-07: the atlas and the free scores were added; the context is the whole table of n rows and the query rows
are 2,000 extra rows (before: half of the n rows each, which halved the context and gave only 100 query rows at
n = 200), so the `full` mode, which separated the halved context from the scoring method, was dropped; the
real-data experiment was dropped.

**Local checks (CPU, Kumo large).** 2026-12-06: a pass at 200 rows takes about 1 s; repeated passes are identical;
changing one query row changes only that row's embedding; the per-layer readout tokens are (6, R, 4, 256).
2026-12-07, the final design end to end on CPU (runner, then `03_cls_probe.py`): two synthetic tables (p = 80,
n = 200 context + 300 query rows, targets a and b; about 5 min each) and one semi-synthetic `qsar_biodeg` table
(528 context + 527 query rows; about 3 min). All ok; every analysis table is written. Too few tables for any result.

### The shuffle experiments A1–A6 (Q1, from the 2026-12-04 design)

A1–A5 run in `cls_probe` (E3 above; A4 is now part of the atlas E1). A6 and the comparison with TabICL, which also
compresses each row into CLS tokens (and which PACE already loads), come after the first results. If Kumo and
TabICL agree, the finding is about TFMs, not only about Kumo.

| | Experiment | What it tells us |
|---|---|---|
| **A1** | **Target swap:** same X, y generated from a *different* known set of features. Does the score follow the new relevant set? Also the label share of the score: score(true y) − score(swapped y) | Whether the CLS sensitivity is about relevance or about the structure of the features. A swapped target stays realistic, unlike a shuffled y |
| **A2** | **Context rows vs query rows:** the same rows scored as context (own label in every cell, as now) and as queries (no label, same context) | How much of the current score is the row's own label, and how good a label-free score is |
| **A3** | **Score by feature type,** each with a normal and a **conditional shuffle** (values swapped only between rows that are similar on the correlated block) | Which signal the CLS reacts to: does it see the product pair that filters miss? Does it confuse distinctive noise or decoys with relevance? The conditional shuffle tells whether decoy mistakes are Kumo's or come from the impossible rows a plain shuffle creates |
| **A4** | **Probes** on query rows, cross-validated ridge: CLS → y and CLS → each x_j, next to the same probes on raw X and on a random projection of the same width (1,024) | How much information about y the CLS holds, and whether it keeps relevant features better than noise. Read as "what is present"; the shuffle scores say what the encoder reacts to |
| **A5** | **Per token and per layer:** the 4 readout tokens separately, and the readout tokens after each of the 6 layers | Whether one token carries the label information, and where in the encoder relevance appears |
| **A6** | **Column order:** reruns with permuted columns, everything else fixed; does a feature's score depend on which columns share its tokens (c, c+1, c+3) and on its position (RoPE)? | The original symmetry question of part 2, with two known mechanisms |

### Q2: a better CLS selector (variants B0–B6)

B2 (probe score) is computed for free in the first experiments (E2), and B3 (label-free) is the `qonly` / query-row
score of E3; the others need their own passes.

| | Variant | Targets | Matched baseline |
|---|---|---|---|
| B0 | Current Kumo CLS, rerun in our pipeline | — | — |
| B1 | **Averaging out the wrapper's randomness:** several Kumo estimators (column orders, sign flips, transforms: Kumo's own ensemble) and several shuffles per feature | Stability | B0 at equal compute where possible |
| B2 | **Probe score:** a CLS → y probe fitted on query rows; score = how much its loss grows when j is shuffled | Performance (only the CLS directions that matter for y) | The same probe on raw X |
| B3 | **Label-free scoring:** score on query rows instead of context rows (if A2 shows the own label distorts the score) | Performance, validity | B0 |
| B4 | **Shadows:** shuffled copies of all features as a noise threshold | Validity | B0 |
| B5 | **Pair score:** score(j, k) − score(j) − score(k) among the top m features | Performance on interactions | Pair scores without Kumo (raw X or LightGBM) |
| B6 | **Group shuffle:** shuffle correlated features together | Decoys, validity | B0 |

*First evidence for B1 (2026-12-06, [part 0, check 1a](../part0_diagnosis/README.md#check-1a-seed-only-vs-bootstrap-stability-done-2026-12-06)):*
on 15 real datasets, 84% of Kumo CLS's bootstrap instability is its own seed (S_seed 0.64, S_boot 0.59).
Averaging the scores of 5 seeds raises bootstrap stability from 0.59 to 0.69 (significant on 10 of 15 datasets):
LGBMGain's level, still 0.08 below F-Test. What the seed averages over is all of Kumo's randomness at once (row
subsample, blocks, shuffles, recipe), so B1 should still separate the sources; the accuracy cost is unmeasured.

Which variants are built depends on the first experiments (see also "What each outcome would mean" above):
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

Q1 and Q2 change only how the CLS is read. If they show what the CLS lacks for feature selection (for example
label-relevant compression, or interactions), the next step is to change the encoder:
- fine-tune or continue pretraining Kumo's encoder with an auxiliary objective on the CLS, for example that its
  shuffle sensitivity matches the known relevant features of synthetic tables (as CD-PFN learns it), using the
  part 1 prior;
- check whether this also helps Kumo's predictions (wide data, noise robustness): a CLS that keeps the relevant
  features may predict better too.

**Risk:** Kumo's training recipe and prior generators are not released (as of the survey record), so continued
pretraining would rely on our own prior and the `sdm` modules. Decide after Q2.

### Cost

One shuffle score costs (p + 1) encoder passes per shuffle and estimator: 81 at p = 80. B1 multiplies this by
the number of estimators and shuffles, pair scores by about m² (256 for m = 16). The atlas costs one pass per
context labelling, and its probes are CPU ridge fits. SelectArena scale runs on the cluster GPU last.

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
relevant features may be larger there; the `seed_stability` cluster experiment measures that.

## On SelectArena

SelectArena's `extra_benchmark` already runs selection-only reruns with modes `stability` (bootstrap) and
`validity` (noise). Column permutation, row order and seed are natural extra modes there, which gives the real-data
measurement (with Nogueira stability on the same footing as the existing stability numbers).
