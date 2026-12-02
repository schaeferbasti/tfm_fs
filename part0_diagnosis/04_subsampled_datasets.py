"""Part 0 (exploratory, 2026-12-02): how CD-PFN does on the SelectArena datasets where its wrapper subsamples rows.

CD-PFN's wrapper (`max_rows='auto'`, `varselpfn.api.row_budget`) keeps at most the rows that cost as much as
10,000 rows x 100 features, and never fewer than 1,024. In the synthetic sweep this loses the interaction pair as
p grows (part1_prior/README.md, "Weaknesses of the sweep"). This script lists the subsampled datasets with CD-PFN's
per-dataset effect against LGBMGain, RFImportance and MI, and splits the p > 512 regime by subsampling.

Reads only the tables written by `01_weaknesses.py` (metafeatures and per-dataset effects, budgets pooled):

    python part0_diagnosis/04_subsampled_datasets.py
"""

from __future__ import annotations

import pandas as pd

from tfmfs.paths import RESULTS

TABLES = RESULTS / "part0" / "tables"
COMPARATORS = ("LGBMGain", "RFImportance", "MI")


def main() -> None:
    mf = pd.read_csv(TABLES / "metafeatures.csv").set_index("dataset")
    for c in COMPARATORS:
        e = pd.read_csv(TABLES / f"perf_per_dataset_CD-PFN_vs_{c}.csv").set_index("dataset")
        mf[f"vs_{c}"] = e["effect"]
        mf[f"cls_{c}"] = e["cls"]
    mf["rows_share"] = mf["cdpfn_rows_used"] / mf["n_train"]

    cols = ["problem_type", "n_train", "p", "cdpfn_rows_used", "rows_share", "cdpfn_case_control",
            "interaction_gain", *[f"{k}_{c}" for c in COMPARATORS for k in ("vs", "cls")]]
    sub = mf[mf["cdpfn_subsampled"]][cols].sort_values("vs_LGBMGain", ascending=False)
    sub.to_csv(TABLES / "subsampled_datasets.csv")

    pd.set_option("display.width", 250)
    print("Datasets where CD-PFN subsamples rows (effect > 0 = CD-PFN worse; budgets pooled)")
    print(sub.round(3).to_string())
    for c in COMPARATORS:
        print(f"\nCD-PFN vs {c} by subsampling: losses / ties / wins and mean effect")
        print(mf.groupby("cdpfn_subsampled").agg(
            n=(f"vs_{c}", "size"), mean=(f"vs_{c}", "mean"),
            loss=(f"cls_{c}", lambda s: (s == "loss").sum()), win=(f"cls_{c}", lambda s: (s == "win").sum()),
        ).round(3).to_string())
    print("\np > 512 only, CD-PFN vs LGBMGain, split by subsampling")
    print(mf[mf["p"] > 512].groupby("cdpfn_subsampled")["vs_LGBMGain"].agg(["size", "mean", "median"]).round(3))


if __name__ == "__main__":
    main()
