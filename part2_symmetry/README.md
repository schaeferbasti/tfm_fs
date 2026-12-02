# Part 2: measure and use symmetry

| Step (plan) | Script | Status |
|---|---|---|
| 1. Measure variability under column permutations | `01_measure_permutations.py` (synthetic); SelectArena mode (below) | synthetic runs |
| 2. Separate from seed / row-order randomness | same script, `--kinds column row seed` | synthetic runs |
| 3. Duplicates: split, random, or lost? | `03_duplicates.py` using `tfmfs.synthetic.add_duplicates` | to do |
| 4. Permutation averaging + per-feature uncertainty | `tfmfs.selectors.PermutationEnsemble` (`last_std`) | implemented, not evaluated |
| 5. Repeat for part 1's widened selector | rerun step 1 with its checkpoint | to do |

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

## On SelectArena

SelectArena's `extra_benchmark` already runs selection-only reruns with modes `stability` (bootstrap) and
`validity` (noise). Column permutation, row order and seed are natural extra modes there, which gives the real-data
measurement (with Nogueira stability on the same footing as the existing stability numbers).
