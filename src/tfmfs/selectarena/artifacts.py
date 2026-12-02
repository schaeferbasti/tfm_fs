"""Checks of the evaluation itself: headroom / ceiling, held-out oracle, validity difficulty, top-k overlap."""

from __future__ import annotations

import numpy as np
import pandas as pd
from tfmfs.selectarena.compare import EPS, KEYS, jaccard


def _sym(a, b):
    return (a - b) / np.maximum((a + b) / 2, EPS)


def headroom(perf: pd.DataFrame, focus: list[str]) -> pd.DataFrame:
    """Per group: oracle (best of all 3-split methods) and Random errors, and the gaps of Random and of the
    focus methods to the oracle (symmetric relative error)."""
    wide = perf.pivot_table(index=KEYS, columns="method", values="metric_error")
    out = pd.DataFrame(index=wide.index)
    out["oracle"] = wide.min(axis=1)
    out["median_method"] = wide.median(axis=1)
    out["random_gap"] = _sym(wide["Random"], out["oracle"])
    out["median_gap"] = _sym(out["median_method"], out["oracle"])
    for m in focus:
        out[f"{m}_gap"] = _sym(wide[m], out["oracle"])
        out[f"{m}_rank"] = wide.rank(axis=1)[m]
    out["n_methods"] = wide.notna().sum(axis=1)
    return out.reset_index()


def heldout_oracle_gap(perf: pd.DataFrame, focus: list[str]) -> pd.DataFrame:
    """Gap of each focus method to a *realistic* oracle: per (dataset, model, budget), the method with the lowest
    mean error on the two other splits, evaluated on the held-out split. Removes the optimism of picking the
    best of ~26 methods on the same split. Negative gap: the focus method beats the held-out choice."""
    wide = perf.pivot_table(index=KEYS, columns="method", values="metric_error")
    rows = []
    for (dataset, model, budget), g in wide.groupby(level=["dataset", "model", "budget_index"]):
        g = g.droplevel(["dataset", "model", "budget_index"])
        for s in g.index:
            others = g.drop(index=s)
            if others.empty:
                continue
            # rank-normalise per split so a split with large errors does not dominate the choice
            choice = others.rank(axis=1).mean().idxmin()
            row = {"dataset": dataset, "model": model, "budget_index": budget, "split_idx": s, "choice": choice}
            for m in focus:
                row[f"{m}_gap"] = _sym(g.loc[s, m], g.loc[s, choice])
            rows.append(row)
    return pd.DataFrame(rows)


def validity_saturation(val: pd.DataFrame) -> pd.DataFrame:
    """Per method and noise level: mean normalised validity, share of (dataset, budget) runs at the attainable
    maximum, and the same at the smallest budget (the easiest case)."""
    g = val.dropna(subset=["validity_norm"]).groupby(["method", "noise"])
    out = g.agg(
        validity_norm=("validity_norm", "mean"),
        at_max=("validity_norm", lambda v: float((v >= 0.999).mean())),
        n=("validity_norm", "size"),
    ).reset_index()
    small = (
        val[val["budget_index"] == 0]
        .groupby(["method", "noise"])["validity_norm"]
        .apply(lambda v: float((v >= 0.999).mean()))
        .rename("at_max_budget0")
    )
    return out.merge(small.reset_index(), on=["method", "noise"])


def topk_overlap(sel_a: pd.DataFrame, sel_b: pd.DataFrame) -> pd.DataFrame:
    """Jaccard overlap of the top-k sets of two methods per (dataset, split, budget)."""
    j = sel_a.merge(sel_b, on=["dataset", "split_idx", "budget_index"], suffixes=("_a", "_b"))
    j["jaccard"] = [jaccard(a, b) for a, b in zip(j["selected_a"], j["selected_b"])]
    return j[["dataset", "split_idx", "budget_index", "k_a", "jaccard"]].rename(columns={"k_a": "k"})
