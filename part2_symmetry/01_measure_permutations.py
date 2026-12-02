"""Part 2, steps 1-2 on synthetic tasks: how much does the selection depend on column order?

For each task and selector, three kinds of reruns (step 2 separates them):
- column:  random column orders (scores mapped back to the original columns)   <- symmetry breaking
- row:     random row orders, same columns
- seed:    the selector's own seed only (for CD-PFN this only matters when rows are subsampled)
Records per kind: Nogueira stability and mean Jaccard of the top-k sets (k = number of relevant features), the
mean per-feature score std, and the spread of the AUC.

The same measurement on SelectArena datasets (with downstream error) is planned as an extra-benchmark mode in
SelectArena itself; see part2_symmetry/README.md.

    python part2_symmetry/01_measure_permutations.py --p 32 128 512 --n 200 --tasks 10 --reruns 20
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from tfmfs.metrics import mean_jaccard, nogueira, score_auc
from tfmfs.selectors import get_selector, permuted_scores, top_k
from tfmfs.synthetic import sample_task


def rerun_scores(kind: str, name: str, task, reruns: int, seed: int) -> np.ndarray:
    if kind == "column":
        return permuted_scores(get_selector(name), task.X, task.y, reruns, seed=seed)
    if kind == "row":
        rng = np.random.default_rng(seed)
        sel = get_selector(name)
        out = []
        for _ in range(reruns):
            perm = rng.permutation(task.n)
            out.append(sel.scores(task.X[perm], task.y[perm]))
        return np.array(out)
    if kind == "seed":
        return np.array([get_selector(name, seed=seed + r).scores(task.X, task.y) for r in range(reruns)])
    raise ValueError(kind)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--p", type=int, nargs="+", default=[32, 128, 512])
    ap.add_argument("--n", type=int, nargs="+", default=[200])
    ap.add_argument("--tasks", type=int, default=10)
    ap.add_argument("--reruns", type=int, default=20)
    ap.add_argument("--selectors", nargs="+", default=["cdpfn"])
    ap.add_argument("--kinds", nargs="+", default=["column", "row", "seed"])
    ap.add_argument("--out", type=Path, default=Path("results/part2/permutations_synthetic.csv"))
    args = ap.parse_args()

    rows = []
    for p in args.p:
        for n in args.n:
            for t in range(args.tasks):
                seed = hash((p, n, t)) % 2**31
                task = sample_task(n, p, seed=seed)
                k = int(task.relevant.sum())
                for name in args.selectors:
                    for kind in args.kinds:
                        if kind == "seed" and name == "spearman":
                            continue  # deterministic
                        S = rerun_scores(kind, name, task, args.reruns, seed)
                        sets = [top_k(s, k) for s in S]
                        aucs = [score_auc(s, task.relevant) for s in S]
                        rows.append({"p": p, "n": n, "task": t, "selector": name, "kind": kind, "n_relevant": k,
                                     "nogueira": nogueira(sets, p), "jaccard": mean_jaccard(sets, p),
                                     "score_std": float(S.std(axis=0).mean()),
                                     "score_std_rel": float(S.std(axis=0).mean() / (np.abs(S).mean() + 1e-12)),
                                     "auc_mean": float(np.nanmean(aucs)), "auc_std": float(np.nanstd(aucs)),
                                     "auc_of_mean": score_auc(S.mean(axis=0), task.relevant)})
                print(f"p={p} n={n} task={t} done", flush=True)
            args.out.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(rows).to_csv(args.out, index=False)

    df = pd.DataFrame(rows)
    print(df.groupby(["selector", "kind", "p", "n"])[["nogueira", "jaccard", "score_std_rel", "auc_std",
                                                     "auc_mean", "auc_of_mean"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
