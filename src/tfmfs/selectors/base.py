"""One interface for every selector: a score per feature (higher = more relevant), and top-k selection on it."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class Selector(ABC):
    name: str = "selector"

    @abstractmethod
    def scores(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Importance per column of X, shape (p,)."""

    def select(self, X: np.ndarray, y: np.ndarray, k: int) -> np.ndarray:
        """Indices of the k highest-scoring columns (ties broken by index)."""
        return top_k(self.scores(X, y), k)


def top_k(scores: np.ndarray, k: int) -> np.ndarray:
    scores = np.asarray(scores, dtype=float)
    order = np.lexsort((np.arange(len(scores)), -scores))
    return np.sort(order[:k])
