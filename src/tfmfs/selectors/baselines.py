"""Light-weight baselines for synthetic experiments.

For results on SelectArena, use SelectArena's own implementations (`selectarena.methods`) so that numbers match the
leaderboard; these versions are only for fast synthetic sweeps.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr

from tfmfs.selectors.base import Selector


def _is_classification(y) -> bool:
    y = np.asarray(y)
    return y.dtype.kind not in "f" or len(np.unique(y)) <= 2


class LGBMGain(Selector):
    name = "LGBMGain"

    def __init__(self, seed: int = 0, n_estimators: int = 200):
        self.seed, self.n_estimators = seed, n_estimators

    def scores(self, X, y):
        import lightgbm as lgb

        cls = lgb.LGBMClassifier if _is_classification(y) else lgb.LGBMRegressor
        model = cls(n_estimators=self.n_estimators, importance_type="gain", random_state=self.seed, verbose=-1,
                    min_child_samples=min(20, max(2, len(y) // 10)))
        model.fit(np.asarray(X), np.asarray(y))
        return model.feature_importances_.astype(float)


class RFImportance(Selector):
    name = "RFImportance"

    def __init__(self, seed: int = 0, n_estimators: int = 300):
        self.seed, self.n_estimators = seed, n_estimators

    def scores(self, X, y):
        from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

        cls = RandomForestClassifier if _is_classification(y) else RandomForestRegressor
        model = cls(n_estimators=self.n_estimators, random_state=self.seed, n_jobs=-1)
        model.fit(np.asarray(X), np.asarray(y))
        return model.feature_importances_.astype(float)


class AbsSpearman(Selector):
    name = "|Spearman|"

    def scores(self, X, y):
        X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
        out = np.zeros(X.shape[1])
        varying = X.std(axis=0) > 0
        if varying.any() and y.std() > 0:
            rho = spearmanr(X[:, varying], y[:, None]).statistic
            rho = np.atleast_2d(rho)[:-1, -1] if np.ndim(rho) else np.array([rho])
            out[varying] = np.abs(np.nan_to_num(rho))
        return out
