"""Bridge to SelectArena: its selectors, its published results and its datasets.

Real-data numbers in this repository come from SelectArena's own code, so they stay comparable with the
leaderboard. SelectArena is not a dependency of `tfmfs` itself; this subpackage needs it importable, either
installed in the environment or from a checkout given by `SELECTARENA_REPO` (its `src/` is then put first on
`sys.path`, so that checkout's code is used even if another version is installed). Reading the published result
files (`tfmfs.selectarena.results`) always needs `SELECTARENA_REPO`.

Modules:
    selectors     call SelectArena's selector classes (scores, top-k, the CD-PFN-full / GAMformer-allrows variants)
    data          load a SelectArena task as the extra benchmark does; preprocessing per method
    results       the published performance / stability / validity results (needs SELECTARENA_REPO)
    compare       paired per-dataset comparisons of two selectors on those results
    metafeatures, regimes, robustness, artifacts, seed_stability
                  pieces of the real-data diagnosis (part0_diagnosis/)
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


def selectarena_repo() -> Path | None:
    value = os.environ.get("SELECTARENA_REPO")
    return Path(value).expanduser().resolve() if value else None


_repo = selectarena_repo()
if _repo is not None and str(_repo / "src") not in sys.path:
    sys.path.insert(0, str(_repo / "src"))
