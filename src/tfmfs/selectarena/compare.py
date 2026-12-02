"""Paired per-dataset comparisons of two feature selectors on performance, stability and validity.

Performance effect: the symmetric relative error difference of method A against method B in one comparison
group (dataset, split, downstream model, budget),

    r = (e_A - e_B) / max((e_A + e_B) / 2, 1e-4),

negative when A has the lower error. Metrics differ across datasets (1 - AUC, log loss, RMSE), so raw
differences cannot be pooled; the symmetric denominator keeps r in [-2, 2] even when an error is 0.

Unit of replication within a dataset: the 15 (split x model) cells, budgets averaged within a cell (the
budgets of one split share the selector's fit). Cells of one split share that split's selection, so they
are not independent; the rule therefore also requires the three split means to agree in sign.

A dataset is a *clear loss* for A if (i) the Wilcoxon signed-rank test over the 15 cells is significant
after Benjamini-Hochberg over the datasets (q < 0.05), (ii) the mean effect exceeds the ROPE and (iii) all
three split means have the same sign; *clear win* symmetrically; otherwise *tie*.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from tfmfs.metrics.stability import nogueira_matrix
from tfmfs.metrics.stats import bh, bootstrap_mean_ci, holm  # noqa: F401  (re-exported for the analyses)

ROPE = 0.01  # 1% relative error; sensitivity reported for 0.5% and 2%
EPS = 1e-4
KEYS = ["dataset", "split_idx", "model", "budget_index"]


def paired_cells(perf: pd.DataFrame, a: str, b: str, *, by_budget: bool = False) -> pd.DataFrame:
    """Per-group effect r of method a vs b, averaged over budgets within (dataset, split, model) unless by_budget."""
    ea = perf[perf["method"] == a].set_index(KEYS)["metric_error"]
    eb = perf[perf["method"] == b].set_index(KEYS)["metric_error"]
    j = pd.concat([ea.rename("ea"), eb.rename("eb")], axis=1, join="inner").reset_index()
    j["r"] = (j["ea"] - j["eb"]) / np.maximum((j["ea"] + j["eb"]) / 2, EPS)
    if by_budget:
        return j
    return j.groupby(["dataset", "split_idx", "model"], as_index=False)["r"].mean()


def per_dataset(cells: pd.DataFrame, *, rope: float = ROPE, seed: int = 0) -> pd.DataFrame:
    """One row per dataset: mean effect, cell-bootstrap CI, Wilcoxon p, BH/Holm q, split signs, class."""
    rng = np.random.default_rng(seed)
    rows = []
    for dataset, g in cells.groupby("dataset"):
        x = g["r"].to_numpy()
        split_means = g.groupby("split_idx")["r"].mean().to_numpy()
        lo, hi = bootstrap_mean_ci(x, rng)
        p = stats.wilcoxon(x).pvalue if np.any(x != 0) else 1.0
        rows.append(
            {
                "dataset": dataset,
                "effect": float(x.mean()),
                "median": float(np.median(x)),
                "ci_low": lo,
                "ci_high": hi,
                "p": float(p),
                "split_min": float(split_means.min()),
                "split_max": float(split_means.max()),
                "split_consistent": bool((split_means > 0).all() or (split_means < 0).all()),
                "n_cells": len(x),
            }
        )
    df = pd.DataFrame(rows)
    df["q"] = bh(df["p"].to_numpy())
    df["q_holm"] = holm(df["p"].to_numpy())
    df["cls"] = classify(df, rope=rope)
    return df


def classify(df: pd.DataFrame, *, rope: float = ROPE, q_col: str = "q") -> pd.Series:
    sig = (df[q_col] < 0.05) & df["split_consistent"]
    out = pd.Series("tie", index=df.index)
    out[sig & (df["effect"] > rope)] = "loss"  # A has the higher error
    out[sig & (df["effect"] < -rope)] = "win"
    return out


def placebo_false_calls(cells: pd.DataFrame, *, rope: float = ROPE, seed: int = 0) -> float:
    """Calibration under a split-level null: flip the sign of whole splits with a random mixed pattern
    (the correlation within a split is kept), re-run the rule, and return the share of datasets called
    win or loss. Under that null nothing should be called."""
    rng = np.random.default_rng(seed)
    patterns = [np.array(s) for s in [(1, 1, -1), (1, -1, 1), (-1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)]]
    calls = []
    for rep in range(20):
        flipped = cells.copy()
        signs = {d: patterns[rng.integers(len(patterns))] for d in flipped["dataset"].unique()}
        flipped["r"] = flipped["r"] * [signs[d][s] for d, s in zip(flipped["dataset"], flipped["split_idx"])]
        res = per_dataset(flipped, rope=rope, seed=seed + rep)
        calls.append((res["cls"] != "tie").mean())
    return float(np.mean(calls))


def across_datasets(effects: pd.Series, *, seed: int = 0, n_boot: int = 5000) -> dict:
    """Mean of per-dataset effects with a bootstrap CI over datasets and a Wilcoxon test across datasets."""
    x = effects.dropna().to_numpy()
    rng = np.random.default_rng(seed)
    lo, hi = bootstrap_mean_ci(x, rng, n_boot)
    return {
        "n": len(x),
        "mean": float(x.mean()) if len(x) else np.nan,
        "ci_low": lo,
        "ci_high": hi,
        "median": float(np.median(x)) if len(x) else np.nan,
        "p_wilcoxon": float(stats.wilcoxon(x).pvalue) if len(x) > 5 and np.any(x != 0) else np.nan,
    }


# ----------------------------------------------------------------------------------------------- stability


def _z_matrix(selections: list[list[str]], features: list[str]) -> np.ndarray:
    index = {f: i for i, f in enumerate(features)}
    Z = np.zeros((len(selections), len(features)))
    for m, sel in enumerate(selections):
        for f in sel or []:
            if f in index:
                Z[m, index[f]] = 1
    return Z


def stability_pairs(sa: pd.DataFrame, sb: pd.DataFrame, *, n_boot: int = 300, seed: int = 0) -> pd.DataFrame:
    """Per dataset: Nogueira stability of a and b (mean over budgets) and a paired bootstrap of the difference.

    Repeat r of every method uses the same bootstrap sample (``np.random.default_rng(42 + r)`` in the
    extra benchmark), so resampling the repeat indices jointly gives a paired bootstrap.
    """
    rng = np.random.default_rng(seed)
    merged = sa.merge(sb, on=["dataset", "budget_index"], suffixes=("_a", "_b"))
    rows = []
    for dataset, g in merged.groupby("dataset"):
        mats = []
        for _, row in g.iterrows():
            ra = dict(zip(row["repeats_a"], row["selections_a"]))
            rb = dict(zip(row["repeats_b"], row["selections_b"]))
            common = sorted(r for r in set(ra) & set(rb) if ra[r] is not None and rb[r] is not None)
            mats.append(
                (
                    _z_matrix([ra[r] for r in common], row["features_a"]),
                    _z_matrix([rb[r] for r in common], row["features_a"]),
                )
            )
        point_a = np.nanmean([nogueira_matrix(za) for za, _ in mats])
        point_b = np.nanmean([nogueira_matrix(zb) for _, zb in mats])
        diffs = []
        for _ in range(n_boot):
            da, db = [], []
            for za, zb in mats:
                idx = rng.integers(0, len(za), len(za))
                da.append(nogueira_matrix(za[idx]))
                db.append(nogueira_matrix(zb[idx]))
            diffs.append(np.nanmean(da) - np.nanmean(db))
        diffs = np.asarray(diffs)
        p = 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())
        rows.append(
            {
                "dataset": dataset,
                "stab_a": point_a,
                "stab_b": point_b,
                "effect": point_a - point_b,  # > 0: a is more stable
                "ci_low": float(np.nanquantile(diffs, 0.025)),
                "ci_high": float(np.nanquantile(diffs, 0.975)),
                "p": float(min(1.0, max(p, 1 / n_boot))),  # all-zero differences (identical selections) give 2
                "n_budgets": len(mats),
            }
        )
    df = pd.DataFrame(rows)
    df["q"] = bh(df["p"].to_numpy())
    rope = 0.05  # on the Nogueira scale (0..1)
    df["cls"] = "tie"
    df.loc[(df["q"] < 0.05) & (df["effect"] > rope), "cls"] = "win"
    df.loc[(df["q"] < 0.05) & (df["effect"] < -rope), "cls"] = "loss"
    return df


def stability_points(s: pd.DataFrame) -> pd.DataFrame:
    """Nogueira stability per (dataset, budget) of one method."""
    out = s[["dataset", "budget_index"]].copy()
    out["stability"] = [
        nogueira_matrix(_z_matrix([x for x in sel if x is not None], feats))
        for sel, feats in zip(s["selections"], s["features"])
    ]
    return out


# ------------------------------------------------------------------------------------------------- top-k sets


def jaccard(a, b) -> float:
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if a | b else np.nan
