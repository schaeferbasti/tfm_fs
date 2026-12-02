"""Statistics shared by the analyses: multiple-testing corrections and bootstrap CIs."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
from scipy import stats


def bh(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg q-values (NaN-safe)."""
    p = np.asarray(p, dtype=float)
    q = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    if ok.any():
        q[ok] = stats.false_discovery_control(p[ok])
    return q


def holm(p: np.ndarray) -> np.ndarray:
    """Holm-adjusted p-values (NaN-safe)."""
    p = np.asarray(p, dtype=float)
    out = np.full_like(p, np.nan)
    ok = np.flatnonzero(~np.isnan(p))
    order = ok[np.argsort(p[ok])]
    m = len(order)
    running = 0.0
    for i, j in enumerate(order):
        running = max(running, min(1.0, (m - i) * p[j]))
        out[j] = running
    return out


def bootstrap_mean_ci(x: np.ndarray, rng: np.random.Generator, n_boot: int = 2000) -> tuple[float, float]:
    """95% percentile-bootstrap CI of the mean."""
    if len(x) < 2:
        return np.nan, np.nan
    means = rng.choice(x, size=(n_boot, len(x)), replace=True).mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def resample_within(units: pd.DataFrame, strata: list[str], rng: np.random.Generator) -> pd.DataFrame:
    """Resample rows (datasets) with replacement within each stratum (e.g. a (p, n) cell)."""
    parts = []
    for _, g in units.groupby(strata):
        parts.append(g.iloc[rng.integers(0, len(g), len(g))])
    return pd.concat(parts)


def boot_stat(units: pd.DataFrame, strata: list[str], stat: Callable[[pd.DataFrame], float], *, n_boot: int = 5000,
              seed: int = 0) -> tuple[float, float, float, float]:
    """Point estimate, 95% CI and two-sided bootstrap p (2 x the share of resamples on the other side of 0),
    resampling within strata. NaNs when there are fewer than 3 units."""
    rng = np.random.default_rng(seed)
    if len(units) < 3:
        return np.nan, np.nan, np.nan, np.nan
    point = stat(units)
    draws = np.array([stat(resample_within(units, strata, rng)) for _ in range(n_boot)])
    draws = draws[np.isfinite(draws)]
    if not len(draws) or not np.isfinite(point):
        return point, np.nan, np.nan, np.nan
    p = 2 * min((draws <= 0).mean(), (draws >= 0).mean())
    return float(point), float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975)), float(max(p, 1 / n_boot))
