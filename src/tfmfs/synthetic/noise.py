"""Noise features of four shapes for the noise-shape validity test (part 1, step 1: 2b in
``part1_prior/step1_preregistration.md``).

Each noise column copies a randomly chosen original column j (``rng.integers(0, p)``, as SelectArena's
``add_noise`` does) and is named ``__noise_feature_<i>__``:

* ``gaussian``: SelectArena's ``add_noise`` itself (numeric j: N(mean_j, std_j); categorical j: sampled with
  j's category frequencies, so for categorical columns it already equals a permutation in distribution);
* ``permuted``: a row-permuted copy of j (same marginal, independent of X and y);
* ``binary``: numeric j: Bernoulli with j's share of non-modal values, rescaled to j's mean and std;
  categorical j: the two most frequent categories with j's share of non-modal values;
* ``heavy``: numeric j: Student-t (df 2) scaled to j's median and IQR; categorical j: as ``gaussian`` (recorded).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SHAPES = ("gaussian", "permuted", "binary", "heavy")


def _numeric(col: pd.Series) -> bool:
    return col.dtype.kind in "biufc"


def _categorical_like(col: pd.Series, n: int, rng: np.random.Generator) -> np.ndarray:
    vals = col.dropna()
    probs = vals.value_counts(normalize=True)
    return rng.choice(probs.index.to_numpy(), n, p=probs.to_numpy())


def add_shaped_noise(X: pd.DataFrame, *, noise: float, shape: str, rng: np.random.Generator) -> pd.DataFrame:
    n_noise = int(len(X.columns) * noise)  # as get_dataset_for_validity
    if shape == "gaussian":  # SelectArena's own noise, so the published validity runs are reproduced exactly
        import tfmfs.selectarena  # noqa: F401
        from selectarena.extra_benchmark.validity import add_noise

        return add_noise(X=X, n_noise=n_noise, noise_type="gaussian", rng=rng)
    n, p = X.shape
    cols = {}
    for i in range(n_noise):
        col = X.iloc[:, rng.integers(0, p)]
        if shape == "permuted":
            v = col.to_numpy()[rng.permutation(n)]
        elif shape == "binary":
            mode = col.mode(dropna=True)
            if len(mode) == 0:
                v = np.zeros(n)
            elif _numeric(col):
                share = float((col != mode.iloc[0]).mean())
                b = (rng.random(n) < share).astype(float)
                sd = b.std()
                v = (b - b.mean()) / (sd if sd > 0 else 1.0) * (col.std() or 1.0) + col.mean()
            else:
                top = col.value_counts().index[:2].to_numpy()
                share = float((col != top[0]).mean())
                v = np.where(rng.random(n) < share, top[-1], top[0])
        elif shape == "heavy":
            if _numeric(col):
                q1, med, q3 = np.nanquantile(col.to_numpy(dtype=float), [0.25, 0.5, 0.75])
                iqr = (q3 - q1) or (col.std() or 1.0)
                v = med + iqr / 1.632993 * rng.standard_t(2, n)  # t(2) IQR = 1.633
            else:
                v = _categorical_like(col, n, rng)
        else:
            raise ValueError(shape)
        cols[f"__noise_feature_{i}__"] = v
    return pd.concat([X, pd.DataFrame(cols, index=X.index)], axis=1)
