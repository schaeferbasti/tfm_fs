"""Repository locations. Outputs go to `results/` (git-ignored), as for every script in this repository."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # the repository (tfmfs is installed editable)
RESULTS = ROOT / "results"
CACHE = RESULTS / "cache"
RUNS = RESULTS / "selectarena_runs"  # cluster results, one JSON per job: <exp>/<job id>.json
