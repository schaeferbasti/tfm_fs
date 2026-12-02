"""Gaussian-copula tables with a known, typed relevant set: the generator of part 1, step 1 (SelectArena sweep).

Pre-registered in ``part1_prior/step1_preregistration.md`` (common setup); do not change the numerics, the
cluster results are keyed to these seeds. Unlike `tfmfs.synthetic.tasks` (CD-PFN's own prior), every table has
the same structure, so selectors can be compared feature type by feature type (`ROLES`).

Gaussian copula with blocks of 8 features at rho = 0.6; one true feature in each of the first 8 blocks, the
other 7 features of those blocks are correlated but conditionally irrelevant decoys; mixed marginals (Gaussian
0.5, uniform 0.2, exponential 0.15, binary 0.15). Signal: 3 linear, 3 nonlinear main effects (sin, quadratic,
threshold), 1 pure pairwise product; components standardised, summed and standardised. Regression:
y = f + N(0, 0.25); binary: y ~ Bernoulli(sigmoid(2 f)).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import special, stats

from tfmfs.synthetic.tasks import Task

BLOCK = 8
RHO = 0.6
S = 8
N_TEST = 2000
MARGINALS = ("gaussian", "uniform", "exponential", "binary")
MARGINAL_P = (0.5, 0.2, 0.15, 0.15)
#: role of each entry of ``SyntheticData.truth`` (the list keeps the order of the signal components)
ROLES = ("linear", "linear", "linear", "sin", "quadratic", "threshold", "interaction", "interaction")


@dataclass
class SyntheticData:
    X: pd.DataFrame
    y: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series
    problem_type: str
    truth: list[str]  # S*
    decoys: list[str]  # features in the blocks of S* (correlated, conditionally irrelevant)
    marginals: dict[str, str]

    def to_task(self, seed: int | None = None) -> Task:
        """The training rows as a `tfmfs` Task (numpy; binary y as 0/1), for the `tfmfs.selectors` interface.
        ``groups`` holds the latent block of each column: a true feature shares its block with its 7 decoys."""
        names = list(self.X.columns)
        truth = set(self.truth)
        block = {f: i for i, f in enumerate(self.truth)}
        decoy_block = {d: i // (BLOCK - 1) for i, d in enumerate(self.decoys)}
        groups = np.array([block.get(f, decoy_block.get(f, S + j)) for j, f in enumerate(names)])
        return Task(X=self.X.to_numpy(np.float32), y=self.y.to_numpy(np.float32),
                    relevant=np.array([f in truth for f in names]), family="copula", seed=seed if seed is not None else -1,
                    groups=groups, meta={"roles": dict(zip(self.truth, ROLES)), "problem_type": self.problem_type})


def dataset_seed(*parts) -> int:
    """Deterministic 32-bit seed from the identifying parts (experiment, cell, task, replicate)."""
    h = hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()
    return int(h[:8], 16)


def _latent(n: int, p: int, rng: np.random.Generator) -> np.ndarray:
    # block-equicorrelated Gaussian: z = sqrt(rho) * block factor + sqrt(1 - rho) * noise
    n_blocks = int(np.ceil(p / BLOCK))
    factor = rng.standard_normal((n, n_blocks))
    block_of = np.arange(p) // BLOCK
    return np.sqrt(RHO) * factor[:, block_of] + np.sqrt(1 - RHO) * rng.standard_normal((n, p))


def _standardise(v: np.ndarray, ref: np.ndarray) -> np.ndarray:
    sd = ref.std()
    return (v - ref.mean()) / (sd if sd > 0 else 1.0)


def generate(p: int, n: int, problem_type: str, seed: int) -> SyntheticData:
    """One dataset: n training rows and N_TEST test rows with p features; S* = 8 features."""
    if p < BLOCK * S:
        raise ValueError(f"p must be at least {BLOCK * S} so that every true feature has its own block")
    rng = np.random.default_rng(seed)
    Z = _latent(n + N_TEST, p, rng)
    U = stats.norm.cdf(Z)
    kinds = rng.choice(MARGINALS, size=p, p=MARGINAL_P)
    X = np.empty_like(Z)
    for j, kind in enumerate(kinds):
        if kind == "gaussian":
            X[:, j] = Z[:, j]
        elif kind == "uniform":
            X[:, j] = U[:, j]
        elif kind == "exponential":
            X[:, j] = -np.log1p(-np.clip(U[:, j], 0, 1 - 1e-12))
        else:
            X[:, j] = (U[:, j] > rng.uniform(0.3, 0.7)).astype(float)

    true_idx = np.arange(S) * BLOCK  # first feature of each of the first 8 blocks
    tr = slice(0, n)
    xt = [_standardise(X[:, j], X[tr, j]) for j in true_idx]
    comps = []
    for i in range(3):
        comps.append(rng.uniform(0.5, 1.0) * rng.choice([-1, 1]) * xt[i])
    comps += [np.sin(2 * xt[3]), xt[4] ** 2 - 1, (xt[5] > 0).astype(float)]
    comps.append(xt[6] * xt[7])
    f = sum(_standardise(c, c[tr]) for c in comps)
    f = _standardise(f, f[tr])
    if problem_type == "regression":
        yv = f + rng.normal(0, 0.5, len(f))
    elif problem_type == "binary":
        yv = (rng.random(len(f)) < special.expit(2 * f)).astype(int)
    else:
        raise ValueError(problem_type)

    order = rng.permutation(p)  # shuffle columns; names f0.. follow the shuffled order
    names = [f"f{i}" for i in range(p)]
    name_of = {int(src): names[dst] for dst, src in enumerate(order)}
    df = pd.DataFrame(X[:, order], columns=names)
    truth = [name_of[int(j)] for j in true_idx]
    decoys = [name_of[j] for b in range(S) for j in range(b * BLOCK, (b + 1) * BLOCK) if j not in set(true_idx)]
    marg = {name_of[j]: str(kinds[j]) for j in range(p)}
    y = pd.Series(yv, name="target")
    return SyntheticData(
        X=df.iloc[:n].reset_index(drop=True),
        y=y.iloc[:n].reset_index(drop=True),
        X_test=df.iloc[n:].reset_index(drop=True),
        y_test=y.iloc[n:].reset_index(drop=True),
        problem_type=problem_type,
        truth=truth,
        decoys=decoys,
        marginals=marg,
    )
