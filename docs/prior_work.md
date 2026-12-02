# Earlier work (repository `prior_for_tabfs`)

The branches there are kept as they are. How they relate to this plan:

| Branch | What it is | Use here |
|---|---|---|
| `main` | nanoTabPFN-based selector, internship version (LOCO loop left as an exercise) | none |
| `test` | v1: nanoTabPFN + row pooling, trained on Random-Forest LOCO importance from synthetic tasks. Did not learn (Spearman ~0.05; row-mean pooling of standardized embeddings made features nearly identical). | Part 1 later: a second, self-trained selector whose prior can be varied, once it is shown to learn. CD-PFN is the working version of the same idea, so it comes first. |
| `test_2` | Kumo-Tabular (frozen, zero-shot): importance = change of the 4-CLS row embedding when one column's values are shuffled across rows. Prior AUC 0.84 vs 0.81 for abs. Spearman; weaker than MI on real data. TabICL-CLS readout attempt at `2d231d0`. | Part 2: a TabICLv2-family selector that is likely *not* column-order invariant. Note its shuffle is within a column (permutation importance), not a reordering of columns. |
| `test_3` | GAMformer-style model on the nanoTabPFN backbone, ticl prior, relevance from GAM shape functions. | Reference for GAMformer internals (chunking); the plan uses the released GAMformer checkpoint. |
| `MetaTabFS` | metafeature-based variant | not touched |
