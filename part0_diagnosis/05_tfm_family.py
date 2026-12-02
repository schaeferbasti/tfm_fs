"""Part 0, step 5 (exploratory, 2026-12-02): the other TFM-based selectors on SelectArena, PACE and Kumo CLS.

Four ways of using a tabular foundation model for feature selection have SelectArena results:

* CD-PFN: trained to select (Markov blanket of y);
* GAMformer: fits an additive model, importance from its shape functions;
* PACE-{SIS, DC, HSIC}: univariate screening. Each column alone (rank-transformed) goes through the first two
  column-encoder blocks of the frozen TabICL v1.1 classifier (128 coordinates per row, no labels), and a
  dependence statistic with y scores it. At most 2,000 training rows (seeded subsample). Raw-{SIS, DC, HSIC} are
  the matched baselines: the same statistic on the raw column, so PACE - Raw isolates the TFM representation;
* Kumo CLS: Kumo-Tabular's encoder only; scores how much shuffling a feature changes the row embedding. Split 0
  only, so it is reported separately and descriptively.

Same effect definitions as `01_weaknesses.py` (`tfmfs.selectarena.compare`): symmetric relative error per
(dataset, split, model) cell, > 0 = the first method is worse. Small k = budgets 0-1. Everything here is
exploratory; it is not part of a pre-registered family.

    SELECTARENA_REPO=<SelectArena-dev checkout> python part0_diagnosis/05_tfm_family.py [--skip-stability]

Writes ``results/part0/tables/tfm_family/*.csv``.
"""

from __future__ import annotations

import argparse
import warnings

import numpy as np
import pandas as pd

from tfmfs.paths import RESULTS
from tfmfs.selectarena import compare as C
from tfmfs.selectarena import regimes as R
from tfmfs.selectarena import results as load
from tfmfs.metrics.stats import bh

warnings.filterwarnings("ignore")
TAB = RESULTS / "part0" / "tables"
OUT = TAB / "tfm_family"

TFM = ["CD-PFN", "GAMformer", *load.PACE]
COMPARATORS = ["LGBMGain", "RFImportance", "MI", "F-Test"]
MATCHED = list(zip(load.PACE, load.RAW))
SMALL_K = (0, 1)
PACE_ROWS = 2000


def cells(perf: pd.DataFrame, a: str, b: str, small_k: bool) -> pd.DataFrame:
    if not small_k:
        return C.paired_cells(perf, a, b)
    j = C.paired_cells(perf, a, b, by_budget=True)
    j = j[j["budget_index"].isin(SMALL_K)]
    return j.groupby(["dataset", "split_idx", "model"], as_index=False)["r"].mean()


def overview(perf: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Every TFM and Raw method against the fixed comparators: mean effect over datasets, wins / ties / losses."""
    rows, effects = [], {}
    pairs = [(m, c) for m in [*TFM, *load.RAW] for c in COMPARATORS] + MATCHED
    for a, b in pairs:
        for small_k in (False, True):
            d = C.per_dataset(cells(perf, a, b, small_k))
            k = "small k" if small_k else "all k"
            effects[(a, b, k)] = d.set_index("dataset")
            d.to_csv(OUT / f"perf_{a}_vs_{b}_{k.replace(' ', '_')}.csv", index=False)
            counts = d["cls"].value_counts()
            rows.append({"a": a, "b": b, "budgets": k, **C.across_datasets(d.set_index("dataset")["effect"]),
                         **{c: int(counts.get(c, 0)) for c in ("win", "tie", "loss")}})
    return pd.DataFrame(rows), effects


def family_regimes(mf: pd.DataFrame) -> dict[str, pd.Series]:
    third = lambda col: mf[col] >= mf[col].quantile(2 / 3)  # noqa: E731
    return {
        "p > 512": mf["p"] > 512,
        "n < p": mf["n_per_p"] < 1,
        f"n_train > {PACE_ROWS:,} (PACE subsamples)": mf["n_train"] > PACE_ROWS,
        "rows subsampled (CD-PFN row_budget)": mf["cdpfn_subsampled"].astype(bool),
        "multiclass": mf["problem_type"] == "multiclass",
        "categorical share > 50%": mf["cat_share"] > 0.5,
        "high redundancy (top third)": third("redundancy_max_abs_rho"),
        "strong interactions (top third)": third("interaction_gain"),
        "strong nonlinearity (top third)": third("nonlinearity_gain"),
    }


def regime_table(mf: pd.DataFrame, effects: dict, comparisons: list[tuple[str, str]], seed: int = 0) -> pd.DataFrame:
    """Regime contrast (mean effect inside minus outside) per comparison and budget group; BH over the table."""
    rng = np.random.default_rng(seed)
    rows = []
    for name, mask in family_regimes(mf).items():
        inside = set(mf.loc[mask, "dataset"])
        for a, b in comparisons:
            for k in ("all k", "small k"):
                e = effects[(a, b, k)]["effect"]
                ins, out = e[e.index.isin(inside)].to_numpy(), e[~e.index.isin(inside)].to_numpy()
                row = {"regime": name, "a": a, "b": b, "budgets": k, "n_in": len(ins), "n_out": len(out)}
                if len(ins) >= 2 and len(out) >= 2:
                    lo, hi = R._bootstrap_diff(ins, out, rng)
                    row.update(mean_in=ins.mean(), mean_out=out.mean(), diff=ins.mean() - out.mean(),
                               diff_low=lo, diff_high=hi, p=R._perm_p(ins, out, rng, n_perm=2000))
                row["enough"] = min(len(ins), len(out)) >= R.MIN_GROUP
                rows.append(row)
    df = pd.DataFrame(rows)
    df["q"] = bh(df["p"].fillna(1).to_numpy())
    return df


def stability(mf: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Nogueira stability over the 25 bootstraps: per method (mean over datasets and budgets), and paired
    comparisons (PACE vs Raw, PACE vs F-Test, the deterministic univariate filter)."""
    methods = [*TFM, *load.RAW, "LGBMGain", "F-Test", "MI"]
    stab = {m: load.stability_selections(m) for m in methods}
    big = set(mf.loc[mf["n_train"] > PACE_ROWS, "dataset"])
    rows = []
    for m, s in stab.items():
        pts = C.stability_points(s).groupby("dataset")["stability"].mean()
        rows.append({"method": m, "n": len(pts), "mean": pts.mean(),
                     f"mean_n_le_{PACE_ROWS}": pts[~pts.index.isin(big)].mean(),
                     f"mean_n_gt_{PACE_ROWS}": pts[pts.index.isin(big)].mean()})
    points = pd.DataFrame(rows)
    rows = []
    for a, b in [*MATCHED, *[(p, "F-Test") for p in load.PACE], ("CD-PFN", "F-Test")]:
        d = C.stability_pairs(stab[a], stab[b], n_boot=300)
        d.to_csv(OUT / f"stab_{a}_vs_{b}.csv", index=False)
        counts = d["cls"].value_counts()
        for subset, ds in (("all", d), (f"n_train > {PACE_ROWS:,}", d[d["dataset"].isin(big)]),
                           (f"n_train <= {PACE_ROWS:,}", d[~d["dataset"].isin(big)])):
            rows.append({"a": a, "b": b, "datasets": subset, **C.across_datasets(ds.set_index("dataset")["effect"]),
                         **({c: int(counts.get(c, 0)) for c in ("win", "tie", "loss")} if subset == "all" else {})})
    return points, pd.DataFrame(rows)


def validity(mf: pd.DataFrame) -> pd.DataFrame:
    """Normalised validity (share of original features among the selected, noise added), mean over datasets."""
    val = load.validity_all()
    val = val[val["method"].isin([*TFM, *load.RAW, *COMPARATORS])]
    per = val.groupby(["method", "dataset"])["validity_norm"].mean().reset_index()
    wide = set(mf.loc[mf["p"] > 512, "dataset"])
    rows = []
    for m, g in per.groupby("method"):
        s = g.set_index("dataset")["validity_norm"]
        rows.append({"method": m, "n": len(s), "all": s.mean(), "p <= 512": s[~s.index.isin(wide)].mean(),
                     "p > 512": s[s.index.isin(wide)].mean()})
    return pd.DataFrame(rows).sort_values("all", ascending=False)


def kumo(mf: pd.DataFrame) -> pd.DataFrame:
    """Kumo CLS has split 0 only: every method on split 0, effects vs the comparators (5 model cells per dataset,
    too few for per-dataset tests), overall and in the wide regimes. Descriptive."""
    perf = pd.read_csv(load.ARTIFACTS / "per_group_scores.csv")
    perf = perf[perf["split_idx"] == 0]
    regimes = {"all": mf["dataset"], "p > 512": mf.loc[mf["p"] > 512, "dataset"],
               "n < p": mf.loc[mf["n_per_p"] < 1, "dataset"]}
    rows = []
    for a in ["Kumo-CLS-Markus", *TFM]:
        for b in COMPARATORS:
            for small_k in (False, True):
                eff = cells(perf, a, b, small_k).groupby("dataset")["r"].mean()
                for reg, ds in regimes.items():
                    e = eff[eff.index.isin(set(ds))]
                    rows.append({"a": a, "b": b, "budgets": "small k" if small_k else "all k", "datasets": reg,
                                 **C.across_datasets(e)})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-stability", action="store_true", help="the stability files are large and slow to parse")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250)
    mf = pd.read_csv(TAB / "metafeatures.csv")
    perf = load.performance()
    missing = [m for m in [*TFM, *load.RAW, *COMPARATORS] if m not in set(perf["method"])]
    assert not missing, f"no results for {missing}: is SELECTARENA_REPO the SelectArena-dev checkout?"

    ov, effects = overview(perf)
    ov.to_csv(OUT / "overview.csv", index=False)
    print("Performance vs comparators (effect > 0 = first method worse)")
    print(ov.pivot_table(index=["a", "budgets"], columns="b", values="mean").round(3).to_string())
    print(ov[ov["b"].isin(load.RAW)][["a", "b", "budgets", "mean", "ci_low", "ci_high", "win", "tie", "loss"]]
          .round(3).to_string(index=False))

    comps = [*[(p, "LGBMGain") for p in load.PACE], *MATCHED, ("CD-PFN", "LGBMGain"), ("GAMformer", "LGBMGain")]
    reg = regime_table(mf, effects, comps)
    reg.to_csv(OUT / "regimes.csv", index=False)
    print("\nRegime contrasts (inside minus outside), q < 0.10 or |diff| > 0.05")
    show = reg[(reg["q"] < 0.10) | (reg["diff"].abs() > 0.05)]
    print(show[["regime", "a", "b", "budgets", "n_in", "mean_in", "mean_out", "diff", "diff_low", "diff_high", "q"]]
          .round(3).to_string(index=False))

    val = validity(mf)
    val.to_csv(OUT / "validity.csv", index=False)
    print("\nNormalised validity, mean over datasets")
    print(val.round(3).to_string(index=False))

    k = kumo(mf)
    k.to_csv(OUT / "kumo_split0.csv", index=False)
    print("\nSplit 0 only (Kumo CLS): mean effect vs comparators")
    print(k.pivot_table(index=["a", "budgets", "datasets"], columns="b", values="mean").round(3).to_string())

    if not args.skip_stability:
        pts, pairs = stability(mf)
        pts.to_csv(OUT / "stability_points.csv", index=False)
        pairs.to_csv(OUT / "stability_pairs.csv", index=False)
        print("\nNogueira stability, mean over datasets and budgets")
        print(pts.round(3).to_string(index=False))
        print(pairs[["a", "b", "datasets", "n", "mean", "ci_low", "ci_high", "win", "tie", "loss"]]
              .round(3).to_string(index=False))


if __name__ == "__main__":
    main()
