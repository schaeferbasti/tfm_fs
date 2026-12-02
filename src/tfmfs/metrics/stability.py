"""Agreement of selected sets across reruns (part 2)."""

from __future__ import annotations

from itertools import combinations

import numpy as np


def _matrix(selections: list[np.ndarray], p: int) -> np.ndarray:
    Z = np.zeros((len(selections), p), bool)
    for r, s in enumerate(selections):
        Z[r, np.asarray(s, int)] = True
    return Z


def mean_jaccard(selections: list[np.ndarray], p: int) -> float:
    Z = _matrix(selections, p)
    vals = [(a & b).sum() / max((a | b).sum(), 1) for a, b in combinations(Z, 2)]
    return float(np.mean(vals)) if vals else float("nan")


def nogueira(selections: list[np.ndarray], p: int) -> float:
    """Nogueira, Sechidis & Brown (2018) stability: 1 = identical sets, ~0 = as random selections of the same sizes."""
    return nogueira_matrix(_matrix(selections, p))


def nogueira_matrix(Z: np.ndarray) -> float:
    """Nogueira stability of a 0/1 matrix (reruns x features); same formula as SelectArena's leaderboard."""
    Z = np.asarray(Z, dtype=float)
    M, p = Z.shape
    if M < 2 or p == 0:
        return float("nan")
    k_bar = Z.sum(axis=1).mean()
    denom = (k_bar / p) * (1 - k_bar / p)
    if denom == 0:
        return float("nan")
    var_f = Z.var(axis=0, ddof=1)  # unbiased, = M/(M-1) * p_f (1 - p_f)
    return float(1 - var_f.mean() / denom)
