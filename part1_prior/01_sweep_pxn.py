"""Part 1, step 1: diagnose on synthetic data (p x n sweep).

Separates "beyond the trained width" (p > 512 with many rows) from "fewer rows than features" (n < p at any
width). Tasks come from CD-PFN's own prior, so only the size changes, not the kind of data.

Per (p, n, task, selector): AUC of the scores, and recall / FDR of the top-k selection with k = number of relevant
features (oracle k, so the two error types are comparable across selectors). For CD-PFN also its own Bayesian-FDR
selection. Downstream error on held-out rows is not computed yet.

    python part1_prior/01_sweep_pxn.py --p 64 512 4096 --n 60 300 1000 --tasks 10 --out results/part1/sweep.csv
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd

from tfmfs.metrics import score_auc, selection_errors
from tfmfs.selectors import get_selector, top_k
from tfmfs.synthetic import sample_task


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--p", type=int, nargs="+", default=[64, 256, 512, 1024, 4096])
    ap.add_argument("--n", type=int, nargs="+", default=[60, 150, 300, 1000, 5000])
    ap.add_argument("--tasks", type=int, default=10, help="tasks per (p, n) cell")
    ap.add_argument("--selectors", nargs="+", default=["cdpfn", "lgbmgain", "spearman"])
    ap.add_argument("--family", choices=["scm", "xfirst"], default=None, help="default: CD-PFN's mixture")
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--out", type=Path, default=Path("results/part1/sweep_pxn.csv"))
    args = ap.parse_args()

    selectors = {name: get_selector(name) for name in args.selectors}
    rows = []
    for p in args.p:
        for n in args.n:
            for t in range(args.tasks):
                seed = hash((p, n, t)) % 2**31
                try:
                    task = sample_task(n, p, seed=seed, family=args.family)
                except RuntimeError as e:
                    print(f"skip p={p} n={n} task={t}: {e}")
                    continue
                k = int(task.relevant.sum())
                for name, sel in selectors.items():
                    t0 = time.time()
                    s = sel.scores(task.X, task.y)
                    row = {"p": p, "n": n, "task": t, "seed": seed, "family": task.family, "n_relevant": k,
                           "classification": task.is_classification, "selector": sel.name,
                           "seconds": time.time() - t0, "auc": score_auc(s, task.relevant),
                           **{f"topk_{m}": v for m, v in selection_errors(top_k(s, k), task.relevant).items()}}
                    if name == "cdpfn":
                        from varselpfn import bayes_select

                        row |= {f"fdr_rule_{m}": v for m, v in
                                selection_errors(bayes_select(s, args.alpha), task.relevant).items()}
                    rows.append(row)
                print(f"p={p} n={n} task={t} done ({task.family}, {k}/{p} relevant)", flush=True)
            args.out.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(rows).to_csv(args.out, index=False)  # save after every cell

    df = pd.DataFrame(rows)
    print(df.groupby(["selector", "p", "n"])[["auc", "topk_recall", "topk_fdr"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
