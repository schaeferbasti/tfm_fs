# Handoff

Read this first, then the [plan](docs/plan.md) (Summary and "Conclusions so far"). Last updated
2026-12-09.

## The project in three lines

- **Thesis:** feature selection with tabular foundation models (TFMs). The two TFM selectors are CD-PFN
  (`varselpfn`) and GAMformer, evaluated on the SelectArena benchmark.
- **Part 1:** improve CD-PFN's prior (its synthetic training data), then continue pretraining.
- **Part 2:** permutations as a tool. Main line since 2026-12-07: the Kumo CLS study with Markus Herre: what is
  encoded in Kumo-Tabular's CLS tokens, and how to use it for feature selection.
- **Part 0**, the diagnosis on SelectArena, motivates both parts.

## Documentation rule

- **Details go in the README of the folder they belong to.** Results, tables, methods, caveats and how to run
  sit next to the code: `part0_diagnosis/`, `part1_prior/`, `part2_symmetry/`, `src/tfmfs/<package>/`.
- **Only the important insights go into [`docs/plan.md`](docs/plan.md).** Update its Summary,
  "Conclusions so far", the risks and the Next steps, and link to the folder README for the details.
- **`docs/` stays small:** the plan, `prior_work.md` and `figures/`. Don't add reports there.
- **Imported code is integrated**, not kept in a separate folder. Library code goes into `src/tfmfs`, scripts
  into a numbered `partN_*/NN_*.py`, and the text into that part's README.
- **Never edit a pre-registered protocol** (`part1_prior/step1_preregistration.md`). Add deviations to the
  part's README instead.
- **Date every finding** (YYYY-MM-DD). Keep the status columns of the step tables current.

## Where things are

| What | Where |
|---|---|
| Plan, conclusions, next steps | [`docs/plan.md`](docs/plan.md) |
| Real-data diagnosis: 9 findings, robustness checks, GAMformer internals | [`part0_diagnosis/README.md`](part0_diagnosis/README.md) |
| Step 1 synthetic sweep: protocol, H1–H4 tests, tables, deviations | [`part1_prior/README.md`](part1_prior/README.md), [`step1_preregistration.md`](part1_prior/step1_preregistration.md) |
| Symmetry findings so far | [`part2_symmetry/README.md`](part2_symmetry/README.md) |
| Cluster experiments: how to run, frozen job lists, LISIC record | [`src/tfmfs/cluster/README.md`](src/tfmfs/cluster/README.md) |
| Shared library | `src/tfmfs/`: `selectors`, `synthetic` (incl. `copula`, `noise`), `metrics` (incl. `stats`), `selectarena`, `cluster`, `paths` |
| Generated outputs (git-ignored) | `results/part0`, `results/part1/selectarena_sweep`, cluster run JSONs in `results/selectarena_runs/<exp>/` |

## State (2026-12-02)

**Done:**
- Part 0, step 1 (real-data diagnosis), and robustness checks 1b, 1c and 1d.
- Part 1, step 1: the pre-registered sweep on the copula generator (`width_sweep`, `width_downstream`, `noise_validity`, `noise_validity_real`).
- Part 2: the first synthetic finding, that CD-PFN is column-order equivariant.

**Main insights:**
- **Kumo CLS probe experiment (`cls_probe`, run 2026-12-07, analysed 2026-12-09, exploratory;
  [part 2 README](part2_symmetry/README.md#first-results-2026-12-09-exploratory)):** the CLS is a supervised
  summary steered by the context labels; it makes nonlinear main effects linearly readable but does not hold the pure
  product. The free probe score (B2) beats published Kumo CLS (recall@8 0.73 vs 0.55 semi-synthetic, 0.76 vs 0.65
  synthetic). Context vs query rows and plain vs conditional shuffles barely matter (within 0.03). The semi-synthetic
  jobs used `data_foundry_container`, not TabArena.
- Check 1a (2026-12-06): for GAMformer, PACE and Kumo CLS most bootstrap instability is their own seed
  (share 0.55–0.84), and a 5-seed score average recovers 0.07–0.10 stability; for CD-PFN the seed is a minority
  (0.28) and averaging does nothing.
- GAMformer's wide-data loss is width.
- CD-PFN's is not width or few rows. On real data it is a loss to LightGBM gain importance specifically.
- Both TFMs miss pure interactions.
- CD-PFN's seed (local synthetic preview, part 2 README): with subsampling, the strong relevant features are in
  the top k for every seed. The slots beyond them are filled by near-zero noise that changes with the seed
  (top-16 Nogueira 0.37–0.61 from the seed alone), and borderline interaction features flip in and out.
- On real data, CD-PFN's case-control step costs 0.06–0.34 bootstrap stability on all 4 imbalanced binary
  datasets of the `seed_stability` experiment; without it CD-PFN is about as stable as F-Test there. Where the wrapper
  does nothing, CD-PFN is still less stable than F-Test, so part of the instability is the model
  (`06_cdpfn_full_stability.py`, 2026-12-03).
- CD-PFN's row heuristics cost stability, and on interactions also accuracy: with subsampling the product pair
  drops from rank 7 to 454 as p grows to 4,096; with all rows it stays at 13 (re-analysis 2026-12-02).
- The sweep's null result on width is partly built in: added columns are easy, independent noise. Main effects
  alone show no hidden width effect (CD-PFN ranks them first at every p for n ≥ 1,000). See "Weaknesses of the
  sweep" in the [part 1 README](part1_prior/README.md).
- The other TFM selectors (PACE, Kumo CLS) have no wide-data weakness and F-Test-level validity. PACE is
  univariate and filter-level; Kumo CLS is clearly above the filters (Elo 1280 vs MI 1232; corrected 2026-12-04)
  but much less stable. The TFM encoding adds only 1–4 pp over the matched Raw statistic. PACE's 2,000-row cap
  costs stability, like CD-PFN's row budget ([part 0](part0_diagnosis/README.md), `05_tfm_family.py`).
- On SelectArena, CD-PFN never beats LGBMGain on the 18 datasets where it subsamples rows (13 losses, 0 wins).
  6 of them are p > 512 and carry much of the wide-data loss. **Partly the wrapper** (2026-12-03,
  `07_cdpfn_allrows.py`): CD-PFN with all rows is better on 10 of these 18 datasets and worse on 1
  (`homesite_quote_conversion`), closing about a third of the gap to LGBMGain (+6.0 → +3.8 pp). All 6 wide
  ones improve.

**Not done or open:**
- **Kumo CLS and PACE in the synthetic experiments (2026-12-06, collected, not analysed):** `width_sweep` (+3,200 runs),
  `noise_validity` (+3,840), `noise_validity_real` (+640) and `width_downstream` (+800 files `methods=ext__…`, downstream errors of Kumo and PACE) are
  in `results/selectarena_runs/`. These are an exploratory extension of the pre-registered sweep. The analysis
  scripts (`01a_selectarena_sweep.py`, `METHODS`) ignore them so far. The job code is integrated (2026-12-06): `python -m tfmfs.cluster … --ext`,
  frozen lists `jobs_<exp>_ext.jsonl`, run record in the cluster README. The cluster's SelectArena had an
  uncommitted imputer patch (`keep_empty_features=True`), noted there.
- **`noise_validity_real`'s 80 errors are rerun** (2026-12-06, now ok; part 1, deviation 7). The old error files are in
  `results/selectarena_runs/_replaced_2026-12-06/noise_validity_real/`. The part 1 numbers that excluded them are not yet
  updated.
- **CD-PFN with all rows on the 18 subsampled datasets** is collected for split 0 only
  (`CDPFNAllRowsFeatureSelector`, run `selectarena_cd_pfn_allrows` on another cluster; files in
  `results/selectarena_runs/cdpfn_allrows/`). Its code is not in SelectArena-dev, so it is unconfirmed whether
  it also switches off case-control (`balance`). Splits 1–2 and stability runs would allow per-dataset tests.
- **Kumo CLS, full runs are done** (checked 2026-12-06): performance splits 1–2, stability and validity are in
  SelectArena-dev's `results/added` (`performance_kumo_cls_markus_r0f1-r0f2.csv`, `stability_/validity_kumo_cls_markus.csv`).
  So Next step 3 (fully include PACE and Kumo in part 0) can start.

## Next steps (in order)

0. **Kumo CLS: after the meeting with Markus (2026-12-09).** The first experiments (`cls_probe`, 280 jobs) ran on
   calculco 2026-12-07 (all ok, 28 GPU-hours) and are analysed
   ([first results](part2_symmetry/README.md#first-results-2026-12-09-exploratory)). The analysis tables are
   committed in `results/part2/cls_probe/`; the raw JSONs (57 MB) are on calculco in
   `/nfs/data/unprotected/lisic/bschafer/selectarena_ws/analysis_runs/cdpfn_gamformer/cls_probe/`. Next: decide
   with Markus which variant to build (the results favour the probe score B2), check the semi-synthetic data source
   (`data_foundry_container` instead of `tabarena_task`), pre-register the confirmatory run, then B2's stability
   and validity on SelectArena.
1. **Seed ensembles on SelectArena.** Check 1a (done 2026-12-06, part 0 README) shows that averaging scores over
   5 seeds adds 0.07–0.10 bootstrap stability for GAMformer, PACE and Kumo CLS (Kumo 0.59 → 0.69, PACE to F-Test
   level), but nothing for CD-PFN. Next: run the averaged variants on SelectArena's performance and validity
   tasks to see what they cost in Elo.
2. **Finish the CD-PFN all-rows comparison.** Split 0 is done (`07_cdpfn_allrows.py`: the wrapper explains
   about a third of the large-n loss). Still to do:
   - confirm `CDPFNAllRowsFeatureSelector`'s settings (`max_rows=None`; `balance`?);
   - run splits 1–2 (per-dataset tests) and stability;
   - look at `homesite_quote_conversion`, the one dataset where all rows hurts (+16 pp);
   - run it on the 4 imbalanced datasets of `06_cdpfn_full_stability.py` to see whether case-control's
     stability cost buys accuracy.
3. **Fully include PACE and Kumo CLS in part 0** once the Kumo runs are in SelectArena-dev's `results/added`:
   - add them as focus methods to `01_weaknesses.py` (findings table, regime tests, metafeature correlations,
     figures 1–9) and to `03_robustness.py`. Kumo then also leaves `results.SINGLE_SPLIT`, and its files go into
     `results.RAW_FILES`;
   - this enlarges the BH families, so the q-values the part 0 README quotes for CD-PFN and GAMformer change.
     Rerun everything, recheck every quoted number, and say in the README which ones moved;
   - then fold step 5 (`05_tfm_family.py`) into the main tables, or keep it only for the PACE − Raw comparison;
   - delete `results/cache/selectarena` first: it caches parsed results.
4. **Rerun the sweep on CD-PFN's own prior and on densely correlated tables** (`part1_prior/01_sweep_pxn.py`,
   `tfmfs.synthetic.transforms`). This tests the remaining explanations of CD-PFN's real-data loss. Also fix the
   sweep's limits (correlated proxies growing with p, k < s, an interaction dose-response, 2b at p > 512,
   multiclass).
5. **Part 2** (widened 2026-12-04 to "permutations as a tool"; [part 2 README](part2_symmetry/README.md)):
   - **Kumo CLS study** (main line; step 0 above): Q1 what is encoded in the CLS tokens, Q2 how to use it for
     selection. Phase 0 (reading Kumo's `sdm` code, commit `98f61289`) done 2026-12-04. First experiments
     (2026-12-07): the CLS atlas (probes under true, other-target and permuted context labels; retention; layers;
     CKA), free scores (probe score, retention, steering) and the shuffle conditions A1–A5, on n context rows plus
     2,000 query rows per table (`tfmfs.synthetic.probe`, `tfmfs.selectors.kumo_cls`, cluster `cls_probe`,
     `part2_symmetry/03_cls_probe.py`).
     Targets: Elo above LGBMGain, stability and validity above F-Test (now 1280 vs 1357; 0.51 vs 0.68; 0.83 vs
     0.85). After the meeting: pre-register, then build the first selector variant.
   - **Context budget for CD-PFN:** an idea; a first local check is averaging scores over the seed preview's
     seeds.
   - **Column order of GAMformer and Kumo:** lower priority, at narrow width only.
   - In this repo "Kumo" means Kumo CLS (`KumoCLSMarkusFeatureSelector`, encoder only up to the CLS tokens).
6. **Part 1, steps 2–3:** build a prior with interaction mechanisms and dense correlation, keeping wide,
   few-row tables, and continue pretraining CD-PFN (`varselpfn.train`, see the part 1 README).
7. **Application test:** a first wide meteorological dataset.

## Environment and gotchas

- **Install:** `pip install -e . --no-deps`. (As of 2026-12-02 `tfmfs` is not installed in the `selectarena`
  environment; scripts run there with `PYTHONPATH=src`.) Set `SELECTARENA_REPO` to a SelectArena checkout; its `src/` is
  put on `sys.path` by `tfmfs.selectarena`. For the part 0 scripts use the dev checkout
  `~/Programming/Ptivate/SelectArena-dev`: its git-ignored `results/added` and leaderboard artifact hold the added
  methods (CD-PFN, GAMformer, LGBMGain, PACE/Raw, Kumo CLS, …). The public `~/Programming/ULCO/SelectArena` has
  only the published methods.
- **`varselpfn` runs locally** in the `feature-selection-benchmark` environment (import works despite its broken
  scipy). One CD-PFN fit at the row budget takes about 2.5 minutes on the laptop CPU.
- **Conda environments:**
  - `selectarena`: runs the analysis and the tests, but lacks `varselpfn`, so `test_core.py::test_tasks_and_transforms`
    fails (12 of 13 tests pass).
  - `feature-selection-benchmark`: has a broken scipy (`scipy._cyutility`).
- **Part 0 scripts** need SelectArena's `results/added`, from branch `analysis/cdpfn-gamformer`. The local
  checkout lacks it, so these scripts were only import-checked after the move.
- **Frozen job lists:** `src/tfmfs/cluster/jobs/*.jsonl` must not be regenerated, because result files are
  named by job id.
- **Experiment names (renamed 2026-12-07):** `seed` → `seed_stability`, `s2a` → `width_sweep`, `d2a` →
  `width_downstream`, `s2b` → `noise_validity`, `r2b` → `noise_validity_real`, `kp` → `cls_probe`. Data and result
  file names are unchanged; the mapping and the pre-registration labels (2a, 2b) are in the cluster README. Result
  folders on the clusters still have the old names. Rebuilding `width_sweep` needs `varselpfn`.
- **Cluster runs** are not in git. Copy them from the cluster into `results/selectarena_runs/`.
