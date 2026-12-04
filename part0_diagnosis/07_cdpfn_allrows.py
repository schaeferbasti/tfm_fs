"""Part 0 (2026-12-03): is CD-PFN's loss on large datasets its row subsampling? CD-PFN-AllRows vs default.

`CDPFNAllRowsFeatureSelector` was run through the SelectArena benchmark (split 0, 5 downstream models, 5 budgets)
on the 18 datasets where default CD-PFN subsamples rows (n > `row_budget(p)`) plus `credit_card_clients_default`,
where it does not (a control: the two variants should agree there). Its code is not in SelectArena-dev; the
results come from a separate run (``selectarena_cd_pfn_allrows``).

Compares, per dataset (split 0, same groups), with the effect of `tfmfs.selectarena.compare` (> 0 = first worse):
* AllRows vs default CD-PFN: what subsampling costs;
* AllRows vs LGBMGain next to default CD-PFN vs LGBMGain: how much of the gap to LGBMGain closes;
* overlap of the selected sets (Jaccard, mean over budgets) and selection time.

    SELECTARENA_REPO=<SelectArena-dev checkout> python part0_diagnosis/07_cdpfn_allrows.py \
        [--allrows results/selectarena_runs/cdpfn_allrows/performance_cd_pfn_allrows_r0f0.csv]

Writes ``results/part0/tables/cdpfn_allrows*.csv``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from tfmfs.paths import RESULTS, RUNS
from tfmfs.selectarena import compare as C
from tfmfs.selectarena import results as load

from selectarena.evaluation.leaderboard import feature_names, prepare_results  # noqa: E402

TAB = RESULTS / "part0" / "tables"
KEYS = ["dataset", "model", "budget_index"]
SMALL_K = (0, 1)
OTHERS = ["CD-PFN", "LGBMGain", "RFImportance", "MI"]


def read_allrows(path: Path) -> pd.DataFrame:
    raw = prepare_results(pd.read_csv(path))
    raw["method"] = "CD-PFN-AllRows"
    raw["selected"] = raw["selected_features"].map(lambda v: tuple(sorted(feature_names(v))))
    return raw[[*KEYS, "split_idx", "method", "metric_error", "feature_selection_fit_time", "selected"]]


def effect(a: pd.DataFrame, b: pd.DataFrame, small_k: bool) -> pd.Series:
    """Per dataset: mean over models of the budget-averaged symmetric relative error difference a vs b."""
    j = a.set_index(KEYS)["metric_error"].rename("ea").to_frame().join(b.set_index(KEYS)["metric_error"].rename("eb"),
                                                                      how="inner").reset_index()
    if small_k:
        j = j[j["budget_index"].isin(SMALL_K)]
    j["r"] = (j["ea"] - j["eb"]) / np.maximum((j["ea"] + j["eb"]) / 2, C.EPS)
    return j.groupby(["dataset", "model"])["r"].mean().groupby("dataset").mean()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--allrows", type=Path, default=RUNS / "cdpfn_allrows" / "performance_cd_pfn_allrows_r0f0.csv")
    args = ap.parse_args()
    allrows = read_allrows(args.allrows)
    assert set(allrows["split_idx"]) == {0}, set(allrows["split_idx"])
    perf = pd.read_csv(load.ARTIFACTS / "per_group_scores.csv")
    perf = perf[(perf["split_idx"] == 0) & perf["dataset"].isin(set(allrows["dataset"]))]
    by = {m: perf[perf["method"] == m] for m in OTHERS}
    mf = pd.read_csv(TAB / "metafeatures.csv").set_index("dataset")

    # selections: default CD-PFN from its raw performance file (split 0), AllRows from its own file
    sel_def = load.selections("CD-PFN")["table"]
    sel_def = sel_def[sel_def["split_idx"] == 0].set_index(["dataset", "budget_index"])["selected"]
    sel_all = allrows.groupby(["dataset", "budget_index"])["selected"].first()
    jac = pd.Series({key: C.jaccard(sel_all[key], sel_def[key]) for key in sel_all.index if key in sel_def.index})
    jac = jac.groupby(level=0).mean()

    rows = {}
    for small_k in (False, True):
        tag = "small_k" if small_k else "all_k"
        rows[f"allrows_vs_cdpfn_{tag}"] = effect(allrows, by["CD-PFN"], small_k)
        for c in OTHERS[1:]:
            rows[f"allrows_vs_{c}_{tag}"] = effect(allrows, by[c], small_k)
            rows[f"cdpfn_vs_{c}_{tag}"] = effect(by["CD-PFN"], by[c], small_k)
    df = pd.DataFrame(rows)
    df["jaccard_selections"] = jac
    # the fit is run once per dataset and reused by the other groups (most rows record ~0.1 s): take the maximum
    fit_all = allrows.groupby("dataset")["feature_selection_fit_time"].max()
    fit_def = by["CD-PFN"].groupby("dataset")["fs_time_s"].max()
    df["fit_s_allrows"], df["fit_s_default"] = fit_all, fit_def
    for col in ("n_train", "p", "cdpfn_rows_used", "cdpfn_case_control", "problem_type", "interaction_gain"):
        df[col] = mf[col]
    df["rows_share"] = df["cdpfn_rows_used"] / df["n_train"]
    df.index.name = "dataset"
    df.sort_values("allrows_vs_cdpfn_all_k").to_csv(TAB / "cdpfn_allrows.csv")

    summary = []
    sub = df[df["rows_share"] < 1]
    for col in [c for c in df.columns if "_vs_" in c]:
        summary.append({"effect": col, **C.across_datasets(sub[col]), "better": int((sub[col] < -C.ROPE).sum()),
                        "worse": int((sub[col] > C.ROPE).sum())})
    summary = pd.DataFrame(summary)
    summary.to_csv(TAB / "cdpfn_allrows_summary.csv", index=False)

    pd.set_option("display.width", 250)
    cols = ["n_train", "p", "rows_share", "cdpfn_case_control", "jaccard_selections", "allrows_vs_cdpfn_all_k",
            "allrows_vs_cdpfn_small_k", "cdpfn_vs_LGBMGain_small_k", "allrows_vs_LGBMGain_small_k",
            "fit_s_default", "fit_s_allrows"]
    print(df.sort_values("allrows_vs_cdpfn_all_k")[cols].round(3).to_string())
    print(f"\nSubsampled datasets only ({len(sub)}); effect > 0 = first method worse; better / worse beyond ROPE "
          f"{C.ROPE}")
    print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
