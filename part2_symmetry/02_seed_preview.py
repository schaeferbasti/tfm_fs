"""Part 2, step 2 (local preview, 2026-12-02): what CD-PFN's seed changes in the selected features.

CD-PFN's seed only drives the wrapper's row subsampling (``max_rows='auto'``, `varselpfn.api.row_budget`) and its
case-control sets; the network is deterministic. This runs default CD-PFN with several seeds on copula datasets
(`tfmfs.synthetic.copula`, the part 1 sweep generator) where it subsamples, and compares the selections: top-k
overlap across seeds and the rank of each relevant feature (by role) per seed. A cheap local stand-in for the
`seed_stability` cluster experiment, on synthetic data with known S*.

Two steps, because varselpfn lives in a different environment than the analysis:

    # environment with varselpfn (feature-selection-benchmark); about 2.5-6 min per fit on a laptop CPU
    python part2_symmetry/02_seed_preview.py run
    # any environment with tfmfs
    python part2_symmetry/02_seed_preview.py analyse

Outputs: ``results/part2/seed_preview/`` (scores per dataset and seed, ``summary.csv``).
"""

from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
OUT = ROOT / "results" / "part2" / "seed_preview"
#: (p, task): at n = 5,000 CD-PFN keeps 2,670 rows (53%) at p = 1,024 and 1,024 rows (20%) at p = 4,096
DATASETS = [(1024, "regression"), (1024, "binary"), (4096, "regression")]
N = 5000
SEEDS = range(6)


def ds_name(p: int, task: str, rep: int = 0) -> str:
    return f"d_{p}_{task}_{rep}"


def run() -> None:
    import pandas as pd
    from varselpfn import CDPFN

    from tfmfs.synthetic.copula import dataset_seed, generate

    OUT.mkdir(parents=True, exist_ok=True)
    for p, task in DATASETS:
        name = ds_name(p, task)
        d = generate(p, N, task, dataset_seed("seedprobe", p, task, 0))
        np.savez(OUT / f"{name}.npz", cols=np.array(d.X.columns), truth=np.array(d.truth))
        for seed in SEEDS:
            path = OUT / f"{name}_seed{seed}.npy"
            if path.exists():
                continue
            scores = CDPFN(response=task, seed=seed).predict(d.X, pd.Series(d.y.to_numpy()))
            np.save(path, scores.reindex(d.X.columns).to_numpy(dtype=float))
            print(name, seed, flush=True)


def nogueira(sets: list[set], p: int) -> float:
    Z = np.zeros((len(sets), p))
    for i, s in enumerate(sets):
        Z[i, list(s)] = 1
    k = Z.sum(1).mean()
    return float(1 - Z.var(0, ddof=1).mean() / ((k / p) * (1 - k / p)))


def analyse() -> None:
    import pandas as pd

    from tfmfs.synthetic.copula import ROLES

    rows = []
    for p, task in DATASETS:
        name = ds_name(p, task)
        meta = np.load(OUT / f"{name}.npz", allow_pickle=True)
        cols = list(meta["cols"])
        truth = [cols.index(t) for t in meta["truth"]]
        sc = np.array([np.load(OUT / f"{name}_seed{s}.npy") for s in SEEDS])
        ranks = np.argsort(np.argsort(-sc, axis=1), axis=1)
        print(f"\n== {name}")
        for k in (8, 16):
            sets = [set(np.argsort(-s)[:k]) for s in sc]
            jac = np.mean([len(a & b) / len(a | b) for a, b in itertools.combinations(sets, 2)])
            row = {"dataset": name, "p": p, "task": task, "k": k, "jaccard": jac, "nogueira": nogueira(sets, len(cols)),
                   "in_every": len(set.intersection(*sets)), "ever": len(set().union(*sets)),
                   "true_found_mean": np.mean([len(s & set(truth)) for s in sets])}
            rows.append(row)
            print({kk: round(v, 2) if isinstance(v, float) else v for kk, v in row.items()})
        for role, j in zip(ROLES, truth):
            print(f"  {role:11s} rank per seed: {ranks[:, j].tolist()}")
    pd.DataFrame(rows).to_csv(OUT / "summary.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["run", "analyse"])
    {"run": run, "analyse": analyse}[ap.parse_args().step]()
