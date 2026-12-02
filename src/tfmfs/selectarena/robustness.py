"""Robustness checks of the Step 1 regime findings (package 1b).

Every Step 1 regime effect is recomputed with neighbouring cut-offs, other budget sets and, for the
interaction regime, other interaction proxies. The BH family covers every cell examined here (not only the
ones reported in Step 1), so the global q-values are the honest ones.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from tfmfs.selectarena import compare as C
import numpy as np
import pandas as pd
from tfmfs.selectarena import regimes as R

COMPARATORS = ["LGBMGain", "RFImportance", "MI"]
BUDGET_SETS = {"{0}": [0], "{0,1}": [0, 1], "{0,1,2}": [0, 1, 2], "all": [0, 1, 2, 3, 4]}


@dataclass
class Cell:
    finding: str  # Step 1 row this cell belongs to
    outcome: str  # performance / stability / validity
    model: str  # CD-PFN or GAMformer
    cutoff: str  # label of the regime cut-off
    budgets: str  # budget set (performance), "all" otherwise; noise level for validity
    mask: pd.Series  # boolean over mf rows (inside the regime)
    reported: bool  # the exact cell reported in the Step 1 table


def perf_effects(perf: pd.DataFrame) -> dict[tuple[str, str, str], pd.Series]:
    """(model, comparator, budget set) -> per-dataset mean effect (positive: the focus model is worse)."""
    out = {}
    for a in ("CD-PFN", "GAMformer"):
        for b in COMPARATORS:
            j = C.paired_cells(perf, a, b, by_budget=True)
            for label, budgets in BUDGET_SETS.items():
                cells = (
                    j[j["budget_index"].isin(budgets)]
                    .groupby(["dataset", "split_idx", "model"], as_index=False)["r"]
                    .mean()
                )
                out[(a, b, label)] = cells.groupby("dataset")["r"].mean()
    return out


def _top(mf: pd.DataFrame, col: str, share: float) -> pd.Series:
    return mf[col] >= mf[col].quantile(1 - share)


def cells(mf: pd.DataFrame, interaction_cols: dict[str, str] | None = None) -> list[Cell]:
    """Every regime cell examined: neighbouring cut-offs around each Step 1 regime."""
    interaction_cols = interaction_cols or {"GBDT stumps→full": "interaction_gain"}
    out: list[Cell] = []
    p, n = mf["p"], mf["n_train"]
    for b in BUDGET_SETS:
        for cut in (256, 512, 1024):
            out.append(
                Cell("CD-PFN high-d", "performance", "CD-PFN", f"p > {cut}", b, p > cut, cut == 512 and b == "{0,1}")
            )
        for cut in (50, 100, 200):
            out.append(
                Cell(
                    "GAMformer high-d",
                    "performance",
                    "GAMformer",
                    f"p > {cut}",
                    b,
                    p > cut,
                    cut == 100 and b == "{0,1}",
                )
            )
        for proxy, col in interaction_cols.items():
            for share, lab in ((0.25, "top quarter"), (1 / 3, "top third"), (0.5, "top half")):
                for model in ("CD-PFN", "GAMformer"):
                    out.append(
                        Cell(
                            f"{model} interactions",
                            "performance",
                            model,
                            f"{proxy}: {lab}",
                            b,
                            _top(mf, col, share),
                            lab == "top third" and b == "all" and col == "interaction_gain",
                        )
                    )
        out.append(
            Cell(
                "GAMformer multiclass",
                "performance",
                "GAMformer",
                "multiclass",
                b,
                mf["problem_type"] == "multiclass",
                b == "all",
            )
        )
    for cut in (1024, 2048, 4096):
        for model in ("CD-PFN", "GAMformer"):
            out.append(
                Cell(
                    f"{model} stability large n",
                    "stability",
                    model,
                    f"n > {cut}",
                    "all",
                    n > cut,
                    (model == "GAMformer" and cut == 2048) or (model == "CD-PFN" and cut == 1024),
                )
            )
    out.append(
        Cell(
            "CD-PFN stability large n",
            "stability",
            "CD-PFN",
            "rows subsampled",
            "all",
            mf["cdpfn_subsampled"].astype(bool),
            True,
        )
    )
    out.append(
        Cell(
            "CD-PFN stability large n",
            "stability",
            "CD-PFN",
            "case-control",
            "all",
            mf["cdpfn_case_control"].astype(bool),
            True,
        )
    )
    for cut in (256, 512, 1024):
        for noise in ("0.5", "1.0"):
            for model in ("CD-PFN", "GAMformer"):
                out.append(
                    Cell(
                        f"{model} validity high-d",
                        "validity",
                        model,
                        f"p > {cut}",
                        noise,
                        p > cut,
                        model == "CD-PFN" and cut == 512 and noise == "1.0",
                    )
                )
    return out


def did(mf: pd.DataFrame, effect: pd.Series, mask: pd.Series, rng: np.random.Generator) -> dict:
    """Difference-in-differences: mean effect inside minus outside, bootstrap CI, permutation p."""
    inside = set(mf.loc[mask, "dataset"])
    e = effect.dropna()
    ins = e[e.index.isin(inside)].to_numpy()
    out = e[~e.index.isin(inside)].to_numpy()
    row = {"n_in": len(ins), "n_out": len(out)}
    if len(ins) < 2 or len(out) < 2:
        return {**row, "diff": np.nan, "diff_low": np.nan, "diff_high": np.nan, "p": np.nan}
    lo, hi = R._bootstrap_diff(ins, out, rng, n_boot=3000)
    return {
        **row,
        "mean_in": ins.mean(),
        "mean_out": out.mean(),
        "diff": ins.mean() - out.mean(),
        "diff_low": lo,
        "diff_high": hi,
        "p": R._perm_p(ins, out, rng, n_perm=3000),
    }


def sensitivity_table(
    mf: pd.DataFrame,
    cell_list: list[Cell],
    effect_of: Callable[[Cell, str], pd.Series | None],
    seed: int = 0,
) -> pd.DataFrame:
    """One row per (cell, comparator), with local (per finding) and global BH q-values.

    Sign convention: performance diff > 0 = the focus model loses more inside the regime; stability and
    validity diff < 0 = the focus model is less stable / valid inside (effects are focus minus comparator).
    """
    rng = np.random.default_rng(seed)
    rows = []
    for c in cell_list:
        for comp in c_comparators(c):
            eff = effect_of(c, comp)
            if eff is None:
                continue
            rows.append(
                {
                    "finding": c.finding,
                    "outcome": c.outcome,
                    "model": c.model,
                    "comparator": comp,
                    "cutoff": c.cutoff,
                    "budgets": c.budgets,
                    "reported_in_step1": c.reported,
                    **did(mf, eff, c.mask, rng),
                }
            )
    df = pd.DataFrame(rows)
    df["q_global"] = C.bh(df["p"].to_numpy())
    df["q_finding"] = np.nan
    for _, idx in df.groupby("finding").groups.items():
        df.loc[idx, "q_finding"] = C.bh(df.loc[idx, "p"].to_numpy())
    bad_sign = df["outcome"].eq("performance")
    df["weakness_direction"] = np.where(bad_sign, df["diff"] > 0, df["diff"] < 0)
    df["significant_global"] = (df["q_global"] < 0.05) & df["weakness_direction"]
    return df


def c_comparators(c: Cell) -> list[str]:
    if c.outcome in ("validity", "stability"):  # F-Test for stability: added after Step 1
        return ["LGBMGain", "RFImportance", "MI", "F-Test"]
    return COMPARATORS


def finding_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Per finding: cells examined, share with the weakness sign, share significant (global BH), and the
    reported cell's global q."""
    rows = []
    for f, g in df.groupby("finding", sort=False):
        rep = g[g["reported_in_step1"]]
        rows.append(
            {
                "finding": f,
                "cells": len(g),
                "share_weakness_sign": float(g["weakness_direction"].mean()),
                "share_sig_global": float(g["significant_global"].mean()),
                "reported_cells": len(rep),
                "reported_sig_global": int(rep["significant_global"].sum()),
                "reported_min_q_global": float(rep["q_global"].min()) if len(rep) else np.nan,
                "reported_max_q_global": float(rep["q_global"].max()) if len(rep) else np.nan,
            }
        )
    return pd.DataFrame(rows)
