"""Selection quality against known relevant features (synthetic data)."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score


def score_auc(scores: np.ndarray, relevant: np.ndarray) -> float:
    """Ranking quality of the scores; NaN if all features are (ir)relevant."""
    relevant = np.asarray(relevant, bool)
    if relevant.all() or not relevant.any():
        return float("nan")
    return float(roc_auc_score(relevant, scores))


def selection_errors(selected: np.ndarray, relevant: np.ndarray) -> dict:
    """The two biases in the plan: relevant features missed, irrelevant features selected."""
    relevant = np.asarray(relevant, bool)
    chosen = np.zeros(len(relevant), bool)
    chosen[np.asarray(selected, int)] = True
    tp = int((chosen & relevant).sum())
    return {
        "n_selected": int(chosen.sum()),
        "recall": tp / max(int(relevant.sum()), 1),  # share of relevant features found
        "fdr": int((chosen & ~relevant).sum()) / max(int(chosen.sum()), 1),  # share of the selection that is irrelevant
    }
