"""Part 0 (2026-12-03): what CD-PFN's case-control step costs in bootstrap stability.

The `seed_stability` cluster experiment's deterministic condition runs CD-PFN-full (``max_rows=None, balance='off'``) on
bootstrap samples r = 0..9 of 9 datasets. The published SelectArena stability runs of default CD-PFN use the same
bootstrap samples (repeat r draws with ``np.random.default_rng(42 + r)``; repeat 0 was checked to reproduce), so
the two are paired sample by sample.

On these 9 datasets default CD-PFN never subsamples rows (n is below `row_budget(p)`), so:
* on the 4 datasets without case-control (balanced binary or multiclass) the two variants are the same method:
  their selections must agree exactly. This checks the pairing;
* on the 5 imbalanced binary datasets (minority < 20%) the only difference is case-control (``balance='auto'``),
  so default minus full is the stability cost of that step.

    SELECTARENA_REPO=<SelectArena-dev checkout> python part0_diagnosis/06_cdpfn_full_stability.py \
        [--seed-runs results/selectarena_runs/seed_stability]

Only the ``det`` runs are needed; the rest of the `seed_stability` experiment is analysed by `03_robustness.py --seed-runs`.
Writes ``results/part0/tables/cdpfn_full_stability.csv``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from tfmfs.metrics.stability import nogueira_matrix
from tfmfs.paths import RESULTS, RUNS
from tfmfs.selectarena import compare as C
from tfmfs.selectarena import results as load
from tfmfs.selectarena import seed_stability as SS

TAB = RESULTS / "part0" / "tables"


def table(runs: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    det = runs[(runs["condition"] == "det") & (runs["method"] == "CD-PFN-full") & (runs["status"] == "ok")]
    pub = {(row.dataset, row.budget_index): row for row in load.stability_selections("CD-PFN").itertuples()}
    ftest = {(row.dataset, row.budget_index): row for row in load.stability_selections("F-Test").itertuples()}
    mf = pd.read_csv(TAB / "metafeatures.csv").set_index("dataset")
    out = []
    for dataset, g in det.groupby("dataset"):
        dets = {int(x["r"]): x for _, x in g.iterrows()}
        z_def, z_full, z_f, agree = [], [], [], []
        for b in range(5):
            p = pub[(dataset, b)]
            published = dict(zip(p.repeats, p.selections))
            rs = sorted(r for r in dets if published.get(r) is not None)
            feats = p.features
            full = [SS._raw(dets[r]["scores"], dets[r]["sources"], b) for r in rs]
            default = [published[r] for r in rs]
            agree += [set(a) == set(f) for a, f in zip(default, full)]
            z_def.append(C._z_matrix(default, feats))
            z_full.append(C._z_matrix(full, feats))
            if (dataset, b) in ftest:
                ft = dict(zip(ftest[(dataset, b)].repeats, ftest[(dataset, b)].selections))
                if all(ft.get(r) is not None for r in rs):
                    z_f.append(C._z_matrix([ft[r] for r in rs], feats))
        s_def = np.nanmean([nogueira_matrix(z) for z in z_def])
        s_full = np.nanmean([nogueira_matrix(z) for z in z_full])
        diffs = []
        for _ in range(n_boot):
            idx = rng.integers(0, len(rs), len(rs))
            diffs.append(np.nanmean([nogueira_matrix(a[idx]) - nogueira_matrix(f[idx]) for a, f in zip(z_full, z_def)]))
        out.append({
            "dataset": dataset,
            "problem_type": mf.loc[dataset, "problem_type"],
            "n_train": int(mf.loc[dataset, "n_train"]),
            "p": int(mf.loc[dataset, "p"]),
            "minority_share": mf.loc[dataset, "minority_share"],
            "case_control": bool(mf.loc[dataset, "cdpfn_case_control"]),
            "n_bootstraps": len(rs),
            "share_identical_selections": float(np.mean(agree)),
            "S_default": s_def,
            "S_full": s_full,
            "full_minus_default": s_full - s_def,
            "ci_low": float(np.nanquantile(diffs, 0.025)),
            "ci_high": float(np.nanquantile(diffs, 0.975)),
            "S_ftest": float(np.nanmean([nogueira_matrix(z) for z in z_f])) if len(z_f) == 5 else np.nan,
            "sec_per_fit_full": float(g["seconds"].median()),
        })
    return pd.DataFrame(out).sort_values(["case_control", "dataset"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed-runs", type=Path, default=RUNS / "seed_stability")
    args = ap.parse_args()
    df = table(SS.read_runs(args.seed_runs))
    df.to_csv(TAB / "cdpfn_full_stability.csv", index=False)
    pd.set_option("display.width", 250)
    print(df.round(3).to_string(index=False))
    for cc, g in df.groupby("case_control"):
        print(f"\ncase-control = {cc}: {len(g)} datasets, mean S default {g['S_default'].mean():.3f}, "
              f"full {g['S_full'].mean():.3f}, F-Test {g['S_ftest'].mean():.3f}, "
              f"identical selections {g['share_identical_selections'].mean():.2f}")


if __name__ == "__main__":
    main()
