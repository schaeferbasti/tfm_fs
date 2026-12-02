"""CD-PFN (`varselpfn`): posterior inclusion probabilities (PIPs) in one forward pass.

`weights` is 'cd_pfn' (the bundled checkpoint) or a path to a checkpoint written by `python -m varselpfn.train`,
so part 1's continued-pretraining runs plug in here unchanged.
"""

from __future__ import annotations

import numpy as np
from varselpfn import CDPFN as _CDPFN
from varselpfn import bayes_select

from tfmfs.selectors.base import Selector


class CDPFN(Selector):
    def __init__(self, weights: str = "cd_pfn", device: str = "cpu", seed: int = 0, **kwargs):
        self.name = "CD-PFN" if weights == "cd_pfn" else f"CD-PFN[{weights}]"
        self.model = _CDPFN(weights=weights, device=device, seed=seed, **kwargs)

    def scores(self, X, y):
        return np.asarray(self.model.predict(np.asarray(X, dtype=np.float32), np.asarray(y)), dtype=float)

    def select_fdr(self, X, y, alpha: float = 0.1) -> np.ndarray:
        """CD-PFN's own selection rule (Bayesian FDR on the PIPs), as an alternative to top-k."""
        return np.sort(bayes_select(self.scores(X, y), alpha))
