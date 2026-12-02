"""Transforms of a Task, shared by part 1 (wide prior, step 2) and part 2 (duplicate test, step 3).

Label caveat (matters for part 1 training): CD-PFN's label is *conditional* dependence. Adding a copy of a relevant
feature changes it: a noisy copy x' = x + e is conditionally independent of y given x (label 0, x stays 1); an
exact copy makes both conditionally independent given the other (both 0 under the strict definition). Here
`relevant` keeps the conditional-dependence meaning, and `groups` records which original each column came from, so
evaluations can also score at the group level ("was the signal found in any copy?").
Correlated blocks via sparse random projection (TabPFN-Wide) are not implemented yet: they mix features, and how
to label a mixture is a design decision for part 1, step 2.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from tfmfs.synthetic.tasks import Task


def _shuffle_columns(task: Task, rng: np.random.Generator) -> Task:
    """New columns are appended; shuffle so their position carries no information."""
    perm = rng.permutation(task.p)
    return replace(task, X=task.X[:, perm], relevant=task.relevant[perm], groups=task.groups[perm])


def add_irrelevant(task: Task, k: int, seed: int, shuffle: bool = True) -> Task:
    """k independent standard-normal columns (irrelevant by construction)."""
    rng = np.random.default_rng(seed)
    X = np.hstack([task.X, rng.standard_normal((task.n, k)).astype(np.float32)])
    out = replace(task, X=X, relevant=np.r_[task.relevant, np.zeros(k, bool)],
                  groups=np.r_[task.groups, np.arange(task.p, task.p + k)],
                  meta=task.meta | {"added_irrelevant": k})
    return _shuffle_columns(out, rng) if shuffle else out


def add_duplicates(task: Task, k: int, seed: int, noise: float = 0.0, of_relevant: bool = True,
                   shuffle: bool = True) -> Task:
    """k copies (noise = 0: exact; else + noise * std(x) Gaussian noise) of random relevant (or any) columns.

    Labels follow the conditional-dependence definition (see module docstring).
    """
    rng = np.random.default_rng(seed)
    pool = np.flatnonzero(task.relevant) if of_relevant else np.arange(task.p)
    src = rng.choice(pool, size=k, replace=len(pool) < k)
    copies = task.X[:, src].astype(np.float64)
    if noise > 0:
        copies += noise * copies.std(axis=0, keepdims=True) * rng.standard_normal(copies.shape)
    relevant = np.r_[task.relevant, np.zeros(k, bool)]
    if noise == 0:
        relevant[src] = False  # an exact copy makes the source redundant given the copy
    out = replace(task, X=np.hstack([task.X, copies.astype(np.float32)]), relevant=relevant,
                  groups=np.r_[task.groups, task.groups[src]],
                  meta=task.meta | {"added_duplicates": k, "duplicate_noise": noise})
    return _shuffle_columns(out, rng) if shuffle else out
