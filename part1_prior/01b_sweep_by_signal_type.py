"""Part 1, step 1 (exploratory): which kind of relevant feature each selector misses in the SelectArena p x n sweep.

The generator (`tfmfs.synthetic.copula`) builds S* from 8 features with known roles, and the stored `truth` list
keeps that order (`copula.ROLES`):

    0-2 linear | 3 sin(2x) | 4 x^2 - 1 | 5 1{x > 0} | 6-7 pure pairwise product x6 * x7

So recall can be split by signal type. Not part of the pre-registered tests (part1_prior/step1_preregistration.md);
exploratory. Needs only the run JSONs, not SelectArena.

    python part1_prior/01b_sweep_by_signal_type.py [--runs results/selectarena_runs]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from tfmfs.paths import RESULTS, RUNS
from tfmfs.synthetic.copula import ROLES, S as K


def topk(scores: dict[str, float], k: int) -> list[str]:
    # as tfmfs.selectarena.selectors.topk (stable, ties keep the input column order), with NaN last
    return sorted(scores, key=lambda c: -np.inf if scores[c] != scores[c] else scores[c], reverse=True)[:k]


def read(runs: Path) -> pd.DataFrame:
    rows = []
    for path in sorted((runs / "width_sweep").glob("*.json")):
        r = json.loads(path.read_text())
        if r.get("status") != "ok":
            continue
        j = r["job"]
        top = set(topk(r["scores"], K))
        order = topk(r["scores"], len(r["scores"]))
        rank = {c: i for i, c in enumerate(order)}
        for role, f in zip(ROLES, r["truth"]):
            rows.append({**{k: j[k] for k in ("p", "n", "task", "rep", "method")}, "role": role,
                         "found": f in top, "rank": rank[f]})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, default=RUNS)
    ap.add_argument("--out", type=Path, default=RESULTS / "part1" / "selectarena_sweep" / "tables")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    df = read(args.runs)
    df.to_csv(args.out / "width_sweep_by_signal_type.csv", index=False)

    pd.set_option("display.width", 200)
    roles = ["linear", "sin", "quadratic", "threshold", "interaction"]
    print("Recall@8 by signal type, all cells pooled")
    print(df.pivot_table(index="method", columns="role", values="found")[roles].round(2).to_string())
    for n in sorted(df["n"].unique()):
        print(f"\nn = {n}: recall@8 by signal type (pooled over p)")
        print(df[df["n"] == n].pivot_table(index="method", columns="role", values="found")[roles].round(2).to_string())
    print("\nInteraction features: recall@8 by p at n >= 1000")
    big = df[(df["n"] >= 1000) & (df["role"] == "interaction")]
    print(big.pivot_table(index="method", columns="p", values="found").round(2).to_string())

    # added 2026-12-02: the pair by task (default CD-PFN vs CD-PFN-full shows the row budget's effect)
    pair = df[(df["n"] == 5000) & (df["role"] == "interaction")]
    print("\nInteraction features at n = 5000: found in top 8 / median rank (0 = top), by task and p")
    for v, agg in (("found", "mean"), ("rank", "median")):
        print(pair.pivot_table(index=["method", "task"], columns="p", values=v, aggfunc=agg).round(2).to_string())

    # added 2026-12-02: main effects alone, so the saturated recall@8 does not hide a width effect
    main_fx = main_effects(df)
    main_fx.to_csv(args.out / "width_sweep_main_effects.csv", index=False)
    print("\nMain effects only: average precision (the pair removed from the ranking), mean over datasets")
    print(main_fx.pivot_table(index=["n", "method"], columns="p", values="ap_main").round(2).to_string())
    print("\nMain effects only: rank of the worst main effect (5 = all 6 on top), median over datasets")
    print(main_fx.pivot_table(index=["n", "method"], columns="p", values="worst_rank", aggfunc="median").to_string())


def main_effects(df: pd.DataFrame) -> pd.DataFrame:
    """Per dataset and method: average precision of the 6 main effects in the ranking with the 2 pair features
    removed (1 = the 6 main effects are ranked first), and the rank of the worst main effect in that ranking."""
    rows = []
    for key, g in df.groupby(["method", "n", "p", "task", "rep"]):
        main = np.sort(g.loc[g["role"] != "interaction", "rank"].to_numpy())
        pair = g.loc[g["role"] == "interaction", "rank"].to_numpy()
        adj = np.array([r - (pair < r).sum() for r in main])
        ap = float(np.mean([(i + 1) / (r + 1) for i, r in enumerate(adj)]))
        rows.append({**dict(zip(["method", "n", "p", "task", "rep"], key)), "ap_main": ap,
                     "worst_rank": int(adj.max())})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    main()
