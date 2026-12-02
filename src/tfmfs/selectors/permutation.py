"""Column-order permutations (part 2).

`permuted_scores` runs a selector under random column orders and maps the scores back to the original columns, so
row r of the result is "what the selector said about each original feature under permutation r". Its spread per
column is the symmetry-breaking signal; its mean is the permutation ensemble.
"""

from __future__ import annotations

import numpy as np

from tfmfs.selectors.base import Selector


def permuted_scores(selector: Selector, X, y, n_permutations: int, seed: int = 0,
                    include_identity: bool = True) -> np.ndarray:
    """Scores of shape (n_permutations, p) in the original column order."""
    X = np.asarray(X)
    p = X.shape[1]
    rng = np.random.default_rng(seed)
    out = np.empty((n_permutations, p))
    for r in range(n_permutations):
        perm = np.arange(p) if (include_identity and r == 0) else rng.permutation(p)
        s = selector.scores(X[:, perm], y)
        out[r, perm] = s  # column perm[j] of the original got score s[j]
    return out


class PermutationEnsemble(Selector):
    """Mean score over random column orders; `last_std` holds the per-feature spread of the last call."""

    def __init__(self, selector: Selector, n_permutations: int = 8, seed: int = 0):
        self.selector, self.n_permutations, self.seed = selector, n_permutations, seed
        self.name = f"{selector.name}+perm{n_permutations}"
        self.last_std: np.ndarray | None = None

    def scores(self, X, y):
        s = permuted_scores(self.selector, X, y, self.n_permutations, self.seed)
        self.last_std = s.std(axis=0)
        return s.mean(axis=0)
