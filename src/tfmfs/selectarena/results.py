"""SelectArena's published results, as used by the real-data diagnosis (part0_diagnosis/).

Sources, all under the SelectArena checkout given by SELECTARENA_REPO (nothing is downloaded):

* performance: ``generated_website_artifacts/raw_website_artifacts/per_group_scores.csv``, the leaderboard's own
  per-group table (published results + ``results/added``, added methods replacing their published rows, exactly
  as the update-preview-leaderboard skill builds it). :func:`check_performance_against_raw` re-reads the raw CSVs
  of the focus methods and checks that the errors match.
* selections (top-k sets) of the performance runs, stability (25 bootstrap repeats) and validity runs: the raw
  CSVs, read only for the methods that need them.

Parsed tables are cached as pickles in ``results/cache/selectarena`` (git-ignored).
"""

from __future__ import annotations

import ast
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from tfmfs.paths import CACHE as _RESULTS_CACHE
from tfmfs.selectarena import selectarena_repo

from selectarena.evaluation.leaderboard import feature_names, method_label, task_dataset  # noqa: E402

# without SELECTARENA_REPO the paths below do not exist and reading them fails with a FileNotFoundError naming this
REPO = selectarena_repo() or Path("<set SELECTARENA_REPO to a SelectArena checkout>")

RESULTS = REPO / "results"
PUBLISHED = RESULTS / "published" / "methods"
ADDED = RESULTS / "added"
ARTIFACTS = REPO / "generated_website_artifacts" / "raw_website_artifacts"
CACHE = _RESULTS_CACHE / "selectarena"
DATA_CACHE = Path.home() / "Downloads" / "data_foundry_cache"

FOCUS = ["CD-PFN", "GAMformer"]
#: Comparators fixed before any per-dataset analysis: the best non-TFM method by overall Elo on the current
#: leaderboard (LGBMGain, main_figure.csv) and two simple baselines.
COMPARATORS = ["LGBMGain", "RFImportance", "MI"]
#: Methods with one split only (r0f0): left out of every paired analysis.
SINGLE_SPLIT = {"Kumo-CLS-Markus", "STG"}

#: Raw files per method and kind, following the leaderboard rule (an added file replaces the published one).
RAW_FILES = {
    "CD-PFN": {
        "performance": ADDED / "performance" / "performance_cd_pfn_r0f0-r0f2.csv",
        "stability": ADDED / "stability" / "stability_cd_pfn.csv",
        "validity": ADDED / "validity" / "validity_cd_pfn.csv",
    },
    "GAMformer": {
        "performance": ADDED / "performance" / "performance_gamformer_r0f0-r0f2.csv",
        "stability": ADDED / "stability" / "stability_gamformer.csv",
        "validity": ADDED / "validity" / "validity_gamformer.csv",
    },
    "LGBMGain": {
        "performance": ADDED / "performance" / "performance_lgbm_gain_r0f0-r0f2.csv",
        "stability": ADDED / "stability" / "stability_lgbm_gain.csv",
        "validity": ADDED / "validity" / "validity_lgbm_gain.csv",
    },
}
for _m in ["RFImportance", "MI", "F-Test"]:
    RAW_FILES[_m] = {k: PUBLISHED / _m / f"{k}_{_m}.csv" for k in ("performance", "stability", "validity")}
#: PACE screening (TabICL column encoder + a dependence statistic) and its matched Raw baselines share one file per
#: kind; the readers below keep only the requested method's rows.
PACE = ["PACE-SIS", "PACE-DC", "PACE-HSIC"]
RAW = ["Raw-SIS", "Raw-DC", "Raw-HSIC"]
for _m in [*PACE, *RAW]:
    RAW_FILES[_m] = {
        "performance": ADDED / "performance" / "performance_pace_r0f0-r0f2.csv",
        "stability": ADDED / "stability" / "stability_pace.csv",
        "validity": ADDED / "validity" / "validity_pace.csv",
    }


def _cached(name: str, build):
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"{name}.pkl"
    if path.exists():
        with path.open("rb") as f:
            return pickle.load(f)
    value = build()
    with path.open("wb") as f:
        pickle.dump(value, f)
    return value


def performance() -> pd.DataFrame:
    """Per-group downstream errors of every method with all 3 splits (one row per dataset, split, model,
    budget, method)."""
    df = pd.read_csv(ARTIFACTS / "per_group_scores.csv")
    df = df[~df["method"].isin(SINGLE_SPLIT)].copy()
    return df[["dataset", "split_idx", "model", "budget_index", "problem_type", "method", "metric_error", "fs_time_s"]]


def check_performance_against_raw(perf: pd.DataFrame) -> dict[str, float]:
    """Max abs difference between the artifact's errors and the raw CSV errors, per focus/comparator method."""
    from selectarena.evaluation.leaderboard import prepare_results

    out = {}
    for method in [*FOCUS, *COMPARATORS]:
        raw = pd.read_csv(RAW_FILES[method]["performance"], usecols=lambda c: c != "selected_features")
        raw = prepare_results(raw)
        keys = ["dataset", "split_idx", "model", "budget_index"]
        merged = perf[perf["method"] == method].merge(raw[[*keys, "metric_error"]], on=keys, suffixes=("", "_raw"))
        assert len(merged) == 5325, (method, len(merged))
        out[method] = float((merged["metric_error"] - merged["metric_error_raw"]).abs().max())
    return out


def selections(method: str) -> pd.DataFrame:
    """Top-k sets of a method's performance runs, one row per (dataset, split, budget).

    The selection does not depend on the downstream model; this is checked (all models give the same set).
    """

    def build():
        from selectarena.evaluation.leaderboard import prepare_results

        raw = pd.read_csv(RAW_FILES[method]["performance"])
        raw = prepare_results(raw)
        raw["selected"] = raw["selected_features"].map(lambda v: tuple(sorted(feature_names(v))))
        keys = ["dataset", "split_idx", "budget_index"]
        n_distinct = raw.groupby(keys)["selected"].nunique()
        return {
            "table": raw.groupby(keys, as_index=False).agg(selected=("selected", "first"), k=("max_features", "first")),
            "share_model_independent": float((n_distinct == 1).mean()),
        }

    return _cached(f"selections_{method}", build)


def stability_selections(method: str) -> pd.DataFrame:
    """The 25 bootstrap selections per (dataset, budget) of a method's stability runs, ordered by repeat."""

    def build():
        rows = []
        cols = ["method", "data_foundry_task_id", "repeat", "selected_features", "original_features", "num_samples"]
        for chunk in pd.read_csv(RAW_FILES[method]["stability"], usecols=cols, chunksize=20_000):
            rows.append(chunk)
        df = pd.concat(rows, ignore_index=True)
        df = df.drop_duplicates(["method", "data_foundry_task_id", "repeat"], keep="last")
        df["label"] = df["method"].map(method_label)
        df = df[df["label"] == method].copy()  # files shared by several methods (PACE / Raw)
        assert len(df), method
        df["budget_index"] = df["method"].str.split("__").str[3].astype(int)
        df["dataset"] = df["data_foundry_task_id"].map(task_dataset)
        out = []
        for (dataset, budget), g in df.groupby(["dataset", "budget_index"]):
            g = g.sort_values("repeat")
            out.append(
                {
                    "dataset": dataset,
                    "budget_index": budget,
                    "repeats": g["repeat"].tolist(),
                    "selections": [feature_names(s) if isinstance(s, str) else None for s in g["selected_features"]],
                    "features": feature_names(g["original_features"].iloc[0]),
                    "num_samples": g["num_samples"].iloc[0],
                }
            )
        return pd.DataFrame(out)

    return _cached(f"stability_{method}", build)


def _validity_file_rows(path: Path) -> pd.DataFrame:
    cols = ["method", "data_foundry_task_id", "mode_kwargs", "original_features", "max_features", "selected_features"]
    df = pd.read_csv(path, usecols=cols)
    df = df.drop_duplicates(["method", "data_foundry_task_id", "mode_kwargs"], keep="last")
    df["noise"] = df["mode_kwargs"].map(lambda v: ast.literal_eval(v).get("noise"))
    df["budget_index"] = df["method"].str.split("__").str[3].astype(int)
    df["dataset"] = df["data_foundry_task_id"].map(task_dataset)
    df["label"] = df["method"].map(method_label)
    originals = {t: set(feature_names(t)) for t in df["original_features"].unique()}
    df["d_orig"] = df["original_features"].map(lambda t: len(originals[t]))

    def n_original_selected(row) -> float:
        if not isinstance(row["selected_features"], str):
            return np.nan
        original = originals[row["original_features"]]
        return sum(f in original for f in feature_names(row["selected_features"]))

    df["n_orig_selected"] = df.apply(n_original_selected, axis=1)
    df["validity"] = df["n_orig_selected"] / df["max_features"]
    # The budget is computed on the augmented feature set, so at k > d_orig even a perfect selector cannot
    # reach 1: normalise by the attainable maximum.
    df["validity_max"] = np.minimum(1.0, df["d_orig"] / df["max_features"])
    df["validity_norm"] = df["validity"] / df["validity_max"]
    return df[
        [
            "label",
            "dataset",
            "budget_index",
            "noise",
            "d_orig",
            "max_features",
            "validity",
            "validity_max",
            "validity_norm",
        ]
    ].rename(columns={"label": "method"})


def validity_all() -> pd.DataFrame:
    """Validity runs of every leaderboard method (published, with added files replacing their methods)."""

    def build():
        frames = {}
        for path in sorted(PUBLISHED.glob("*/validity_*.csv")):
            df = _validity_file_rows(path)
            for m, g in df.groupby("method"):
                frames[m] = g
        for path in sorted((ADDED / "validity").glob("*.csv"), key=lambda p: p.stat().st_mtime):
            df = _validity_file_rows(path)
            for m, g in df.groupby("method"):
                frames[m] = g  # an added file replaces the published rows of its method
        return pd.concat(frames.values(), ignore_index=True)

    return _cached("validity_all", build)
