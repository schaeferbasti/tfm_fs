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
    for path in sorted((runs / "s2a").glob("*.json")):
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
    df.to_csv(args.out / "s2a_by_signal_type.csv", index=False)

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


if __name__ == "__main__":
    main()
