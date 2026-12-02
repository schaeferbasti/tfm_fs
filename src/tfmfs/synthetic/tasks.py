"""Synthetic tables with known relevant features, from CD-PFN's own prior (`varselpfn.prior`).

"Relevant" = CD-PFN's training label: y depends on x_j given all other observed features (Markov blanket of y).
Using the same prior as the model means part 1, step 1 measures the model inside vs. outside its *trained ranges*
(p up to 512, n up to 1,024), not a shift in the kind of data.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Task:
    X: np.ndarray  # (n, p) float32
    y: np.ndarray  # (n,) float32; binary y is 0/1
    relevant: np.ndarray  # (p,) bool
    family: str
    seed: int
    groups: np.ndarray | None = None  # (p,) source column of each column (itself for originals); set by transforms
    meta: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return self.X.shape[0]

    @property
    def p(self) -> int:
        return self.X.shape[1]

    @property
    def is_classification(self) -> bool:
        return set(np.unique(self.y)) <= {0.0, 1.0}


def cdpfn_prior() -> dict:
    from varselpfn.train import load_config

    return load_config("cd_pfn")["prior"]


def sample_task(n: int, p: int, seed: int, family: str | None = None, prior: dict | None = None,
                max_tries: int = 20) -> Task:
    """One task with at least one relevant and one irrelevant feature (redrawn otherwise, up to max_tries).

    family: 'scm', 'xfirst', or None for CD-PFN's own mixture weights.
    """
    from varselpfn import prior as vp

    prior = prior or cdpfn_prior()
    rng = np.random.default_rng(seed)
    for _ in range(max_tries):
        fam = family
        if fam is None:
            w = prior.get("component_weights", {"scm": 1.0})
            fam = "xfirst" if rng.random() < w.get("xfirst", 0.0) / sum(w.values()) else "scm"
        sampler = vp.sample_dataset_xfirst if fam == "xfirst" else vp.sample_dataset_scm
        X, y, labels, _, _ = sampler(rng, prior, n, p)
        relevant = labels[:, 0] > 0.5
        if 0 < relevant.sum() < p and np.unique(y).size > 1:
            return Task(X, y, relevant, fam, seed, groups=np.arange(p))
    raise RuntimeError(f"no task with both relevant and irrelevant features after {max_tries} draws (n={n}, p={p})")
