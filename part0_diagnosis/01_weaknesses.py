"""Part 0, step 1: where CD-PFN and GAMformer lose on SelectArena (every table and figure of the diagnosis).

    SELECTARENA_REPO=<SelectArena checkout with results/> python part0_diagnosis/01_weaknesses.py

Writes ``results/part0/tables/*.csv``, ``results/part0/figures/*.png`` and ``results/part0/tables/summary.json``.
The report (``part0_diagnosis/README.md``) quotes these numbers; rerunning this script after new results
regenerates them (parsed results are cached in ``results/cache/selectarena``; delete it after the results change).
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from tfmfs.paths import RESULTS
from tfmfs.selectarena import artifacts as A
from tfmfs.selectarena import compare as C
from tfmfs.selectarena import metafeatures as M
from tfmfs.selectarena import regimes as R
from tfmfs.selectarena import results as load

warnings.filterwarnings("ignore")
FIG = RESULTS / "part0" / "figures"
TAB = RESULTS / "part0" / "tables"

# Palette (dataviz reference instance, light surface). Entities: CD-PFN violet, GAMformer magenta; polarity:
# blue = focus method better, orange = focus method worse, gray = tie.
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
COL = {"CD-PFN": "#6250d6", "GAMformer": "#e87ba4"}
CLS = {"win": "#2a78d6", "tie": "#b9b8b2", "loss": "#eb6834"}

COMPARISONS = [
    ("CD-PFN", "LGBMGain"),
    ("CD-PFN", "RFImportance"),
    ("CD-PFN", "MI"),
    ("GAMformer", "LGBMGain"),
    ("GAMformer", "RFImportance"),
    ("GAMformer", "MI"),
    ("CD-PFN", "GAMformer"),
]


def _style():
    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "axes.edgecolor": GRID,
            "axes.labelcolor": INK2,
            "axes.titlesize": 11,
            "axes.titlecolor": INK,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "xtick.color": INK2,
            "ytick.color": INK2,
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "savefig.dpi": 150,
            "savefig.bbox": "tight",
        }
    )


def _jsonable(o):
    """Summary values as plain JSON (numpy keys and scalars converted)."""
    if isinstance(o, dict):
        return {str(k.item() if hasattr(k, "item") else k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    return o.item() if hasattr(o, "item") else o


def name(a, b):
    return f"{a} vs {b}"


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    _style()
    summary: dict = {}

    perf = load.performance()
    summary["artifact_vs_raw_max_abs_diff"] = load.check_performance_against_raw(perf)
    grid = perf.groupby("method").size()
    summary["methods"] = sorted(perf["method"].unique())
    summary["grid_complete"] = {m: int(n) for m, n in grid.items()}
    mf = M.metafeatures(sorted(perf["dataset"].unique()))
    mf.to_csv(TAB / "metafeatures.csv", index=False)

    # ---------------------------------------------------------------- performance: per dataset
    perf_effects, cells_by = {}, {}
    rows = []
    for a, b in COMPARISONS:
        cells = C.paired_cells(perf, a, b)
        cells_by[(a, b)] = cells
        d = C.per_dataset(cells)
        d.to_csv(TAB / f"perf_per_dataset_{a}_vs_{b}.csv", index=False)
        perf_effects[name(a, b)] = d.set_index("dataset")
        s = C.across_datasets(d.set_index("dataset")["effect"])
        counts = d["cls"].value_counts()
        row = {"comparison": name(a, b), **s}
        for cls in ("win", "tie", "loss"):
            row[cls] = int(counts.get(cls, 0))
        for rope in (0.005, 0.02):
            c2 = C.classify(d, rope=rope).value_counts()
            row[f"win_rope{rope}"], row[f"loss_rope{rope}"] = int(c2.get("win", 0)), int(c2.get("loss", 0))
        holm = C.classify(d, q_col="q_holm").value_counts()
        row["win_holm"], row["loss_holm"] = int(holm.get("win", 0)), int(holm.get("loss", 0))
        nosplit = d.assign(split_consistent=True)
        c3 = C.classify(nosplit).value_counts()
        row["win_no_split_rule"], row["loss_no_split_rule"] = int(c3.get("win", 0)), int(c3.get("loss", 0))
        rows.append(row)
    perf_summary = pd.DataFrame(rows)
    perf_summary.to_csv(TAB / "perf_summary.csv", index=False)
    summary["placebo_false_call_share"] = {
        name(a, b): C.placebo_false_calls(cells_by[(a, b)])
        for a, b in [("CD-PFN", "LGBMGain"), ("GAMformer", "LGBMGain")]
    }

    # by budget, by model, by task type
    rows = []
    for a, b in COMPARISONS:
        j = C.paired_cells(perf, a, b, by_budget=True)
        j = j.merge(perf[["dataset", "problem_type"]].drop_duplicates(), on="dataset")
        for col in ("budget_index", "model", "problem_type"):
            for v, g in j.groupby(col):
                s = C.across_datasets(g.groupby("dataset")["r"].mean())
                rows.append({"comparison": name(a, b), "by": col, "value": v, **s})
        # budget x model
        for (bud, mod), g in j.groupby(["budget_index", "model"]):
            s = C.across_datasets(g.groupby("dataset")["r"].mean(), n_boot=1000)
            rows.append({"comparison": name(a, b), "by": "budget_x_model", "value": f"{bud}|{mod}", **s})
    breakdown = pd.DataFrame(rows)
    breakdown.to_csv(TAB / "perf_breakdown.csv", index=False)

    # small-budget-only classification (budgets 0-1), the regime where the gaps are
    rows = []
    for a, b in COMPARISONS:
        j = C.paired_cells(perf, a, b, by_budget=True)
        for label, budgets in (("small k (budgets 0-1)", [0, 1]), ("large k (budgets 3-4)", [3, 4])):
            cells = (
                j[j["budget_index"].isin(budgets)]
                .groupby(["dataset", "split_idx", "model"], as_index=False)["r"]
                .mean()
            )
            d = C.per_dataset(cells)
            counts = d["cls"].value_counts()
            rows.append(
                {
                    "comparison": name(a, b),
                    "budgets": label,
                    **C.across_datasets(d.set_index("dataset")["effect"]),
                    **{c: int(counts.get(c, 0)) for c in ("win", "tie", "loss")},
                }
            )
    pd.DataFrame(rows).to_csv(TAB / "perf_small_vs_large_k.csv", index=False)

    # ---------------------------------------------------------------- stability
    # F-Test added as a stability comparator after Step 1 (deterministic: its instability is data sensitivity only)
    stab = {m: load.stability_selections(m) for m in [*load.FOCUS, *load.COMPARATORS, "F-Test"]}
    stab_effects, rows = {}, []
    for a, b in [*COMPARISONS, ("CD-PFN", "F-Test"), ("GAMformer", "F-Test")]:
        d = C.stability_pairs(stab[a], stab[b], n_boot=300)
        d.to_csv(TAB / f"stab_per_dataset_{a}_vs_{b}.csv", index=False)
        stab_effects[name(a, b)] = d.set_index("dataset")
        counts = d["cls"].value_counts()
        rows.append(
            {
                "comparison": name(a, b),
                **C.across_datasets(d.set_index("dataset")["effect"]),
                **{c: int(counts.get(c, 0)) for c in ("win", "tie", "loss")},
            }
        )
    pd.DataFrame(rows).to_csv(TAB / "stab_summary.csv", index=False)
    pts = pd.concat([C.stability_points(stab[m]).assign(method=m) for m in stab])
    pts.groupby(["method", "budget_index"])["stability"].mean().unstack().to_csv(TAB / "stab_by_budget.csv")

    # ---------------------------------------------------------------- validity
    val = load.validity_all()
    sat = A.validity_saturation(val)
    sat.to_csv(TAB / "validity_saturation.csv", index=False)
    w = val.pivot_table(index=["dataset", "budget_index", "noise"], columns="method", values="validity_norm")
    d_orig = val.groupby("dataset")["d_orig"].first()
    rows, val_effects = [], {}
    for a, b in [*COMPARISONS, ("CD-PFN", "F-Test"), ("GAMformer", "F-Test")]:
        for nz in (0.5, 0.75, 1.0):
            e = (w[a] - w[b]).xs(nz, level="noise").groupby("dataset").mean().dropna()
            rows.append({"comparison": name(a, b), "noise": nz, **C.across_datasets(e)})
            hi = e[d_orig.reindex(e.index) > 512]
            lo = e[d_orig.reindex(e.index) <= 512]
            if len(hi) > 1 and len(lo) > 1:
                rng = np.random.default_rng(0)
                dlo, dhi = R._bootstrap_diff(hi.to_numpy(), lo.to_numpy(), rng)
                rows[-1].update(
                    n_p_gt_512=len(hi),
                    mean_p_gt_512=hi.mean(),
                    mean_p_le_512=lo.mean(),
                    diff_hi_lo=hi.mean() - lo.mean(),
                    diff_low=dlo,
                    diff_high=dhi,
                    p_perm=R._perm_p(hi.to_numpy(), lo.to_numpy(), rng),
                )
            if nz == 1.0:
                val_effects[name(a, b)] = e
    pd.DataFrame(rows).to_csv(TAB / "validity_paired.csv", index=False)
    summary["datasets_between_256_and_512_features"] = int(((d_orig > 256) & (d_orig <= 512)).sum())

    # ---------------------------------------------------------------- runtime
    rt = perf.groupby(["dataset", "method"])["fs_time_s"].median().unstack()
    rt_rows = []
    for m in [*load.FOCUS, *load.COMPARATORS]:
        rt_rows.append({"method": m, "median_s": rt[m].median(), "p90_s": rt[m].quantile(0.9), "max_s": rt[m].max()})
    pd.DataFrame(rt_rows).to_csv(TAB / "runtime.csv", index=False)

    # ---------------------------------------------------------------- regimes and meta-features
    eff_for_regimes = {
        k: v for k, v in perf_effects.items() if k.split(" vs ")[1] in ("LGBMGain", "RFImportance", "MI")
    }
    reg = R.regime_table(mf, eff_for_regimes)
    reg.to_csv(TAB / "regimes_performance.csv", index=False)
    # regimes on small-k effects too (where the gaps are)
    small_effects = {}
    for k in eff_for_regimes:
        a, b = k.split(" vs ")
        j = C.paired_cells(perf, a, b, by_budget=True)
        cells = j[j["budget_index"].isin([0, 1])].groupby(["dataset", "split_idx", "model"], as_index=False)["r"].mean()
        small_effects[k] = C.per_dataset(cells).set_index("dataset")
    reg_small = R.regime_table(mf, small_effects)
    reg_small.to_csv(TAB / "regimes_performance_small_k.csv", index=False)
    stab_reg = R.regime_table(mf, {k: v for k, v in stab_effects.items() if k in eff_for_regimes})
    stab_reg.to_csv(TAB / "regimes_stability.csv", index=False)
    sp = R.spearman_table(mf, eff_for_regimes)
    sp.to_csv(TAB / "spearman_performance.csv", index=False)
    sp_small = R.spearman_table(mf, small_effects)
    sp_small.to_csv(TAB / "spearman_performance_small_k.csv", index=False)
    trees = {}
    for k in ("CD-PFN vs LGBMGain", "GAMformer vs LGBMGain"):
        t = R.shallow_tree(mf, perf_effects[k]["effect"])
        trees[k] = {kk: vv for kk, vv in t.items()}
        ts = R.shallow_tree(mf, small_effects[k]["effect"])
        trees[k + " (small k)"] = ts
    summary["trees"] = trees
    regime_counts = {n: int(mask.sum()) for n, (_, mask) in R.regimes(mf).items()}
    summary["regime_counts"] = regime_counts

    # ---------------------------------------------------------------- disagreement
    sel = {m: load.selections(m) for m in [*load.FOCUS, *load.COMPARATORS]}
    summary["selection_model_independent_share"] = {m: s["share_model_independent"] for m, s in sel.items()}
    ov = A.topk_overlap(sel["CD-PFN"]["table"], sel["GAMformer"]["table"])
    ov.to_csv(TAB / "overlap_cdpfn_gamformer.csv", index=False)
    j = C.paired_cells(perf, "CD-PFN", "GAMformer", by_budget=True)
    j = (
        j.groupby(["dataset", "split_idx", "budget_index"])["r"]
        .mean()
        .reset_index()
        .merge(ov, on=["dataset", "split_idx", "budget_index"])
    )
    per_ds = j.groupby("dataset").agg(J=("jaccard", "mean"), abs_r=("r", lambda x: np.abs(x).mean()), r=("r", "mean"))
    j["J_c"] = j["jaccard"] - j.groupby(["dataset", "budget_index"])["jaccard"].transform("mean")
    j["absr_c"] = j["r"].abs() - j.groupby(["dataset", "budget_index"])["r"].transform(lambda x: x.abs().mean())
    summary["overlap"] = {
        "jaccard_by_budget": ov.groupby("budget_index")["jaccard"].mean().round(3).to_dict(),
        "dataset_spearman_J_vs_abs_gap": list(stats.spearmanr(per_ds["J"], per_ds["abs_r"])),
        "dataset_spearman_J_vs_signed_gap": list(stats.spearmanr(per_ds["J"], per_ds["r"])),
        "within_dataset_budget_spearman_J_vs_abs_gap": list(stats.spearmanr(j["J_c"], j["absr_c"])),
    }
    overlap_cmp = []
    for m in load.COMPARATORS:
        for f in load.FOCUS:
            o = A.topk_overlap(sel[f]["table"], sel[m]["table"])
            overlap_cmp.append(
                {"focus": f, "other": m, **o.groupby("budget_index")["jaccard"].mean().round(3).to_dict()}
            )
    pd.DataFrame(overlap_cmp).to_csv(TAB / "overlap_vs_comparators.csv", index=False)
    # Does the CD-PFN vs GAMformer disagreement tell which one wins? sign of gap among low-overlap datasets
    low = per_ds[per_ds["J"] <= per_ds["J"].quantile(1 / 3)]
    summary["overlap"]["low_overlap_third_mean_signed_gap"] = C.across_datasets(low["r"])

    # ---------------------------------------------------------------- switch rule (how much would fixing high-d buy?)
    rows = []
    for thr in (512, 100):
        for base in load.FOCUS:
            hi_p = set(mf.loc[mf["p"] > thr, "dataset"])
            own, alt = perf[perf["method"] == base], perf[perf["method"] == "LGBMGain"]
            hybrid = pd.concat([own[~own["dataset"].isin(hi_p)], alt[alt["dataset"].isin(hi_p)]]).assign(
                method="hybrid"
            )
            p2 = pd.concat([perf, hybrid])
            for b in (base, "LGBMGain"):
                d = C.per_dataset(C.paired_cells(p2, "hybrid", b))
                counts = d["cls"].value_counts()
                rows.append(
                    {
                        "rule": f"{base}, LGBMGain if p > {thr}",
                        "vs": b,
                        **C.across_datasets(d.set_index("dataset")["effect"]),
                        **{c: int(counts.get(c, 0)) for c in ("win", "tie", "loss")},
                    }
                )
    pd.DataFrame(rows).to_csv(TAB / "switch_rule.csv", index=False)

    # ---------------------------------------------------------------- headroom
    h = A.headroom(perf, [*load.FOCUS, "LGBMGain"])
    ho = A.heldout_oracle_gap(perf, [*load.FOCUS, "LGBMGain"])
    hr = []
    for col in ["random_gap", "median_gap", "CD-PFN_gap", "GAMformer_gap", "LGBMGain_gap"]:
        hr.append({"quantity": f"in-split oracle: {col}", **C.across_datasets(h.groupby("dataset")[col].mean())})
    for m in [*load.FOCUS, "LGBMGain"]:
        hr.append(
            {"quantity": f"held-out oracle: {m}_gap", **C.across_datasets(ho.groupby("dataset")[f"{m}_gap"].mean())}
        )
        for bud, g in ho.groupby("budget_index"):
            hr.append(
                {
                    "quantity": f"held-out oracle: {m}_gap budget {bud}",
                    **C.across_datasets(g.groupby("dataset")[f"{m}_gap"].mean()),
                }
            )
    pd.DataFrame(hr).to_csv(TAB / "headroom.csv", index=False)
    summary["share_groups_random_within_1pct_of_oracle"] = float((h["random_gap"] < 0.01).mean())
    summary["heldout_choice_counts"] = ho["choice"].value_counts().head(10).to_dict()
    summary["cdpfn_mean_rank_by_budget"] = h.groupby("budget_index")["CD-PFN_rank"].mean().round(2).to_dict()
    summary["gamformer_mean_rank_by_budget"] = h.groupby("budget_index")["GAMformer_rank"].mean().round(2).to_dict()

    (TAB / "summary.json").write_text(
        json.dumps(_jsonable(summary), indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    )

    # ================================================================ figures
    fig_forest(perf_effects)
    fig_breakdown(breakdown)
    fig_regimes(reg, reg_small)
    fig_spearman(sp, sp_small)
    fig_validity_highdim(val_effects, d_orig)
    fig_overlap(per_ds, ov)
    fig_headroom(h, ho)
    fig_stability(stab_effects, pts)
    fig_meta_scatter(mf, perf_effects, small_effects)
    print("done")


# ------------------------------------------------------------------------------------------------ figures


def _forest(ax, d, title):
    d = d.sort_values("effect")
    y = np.arange(len(d))
    for cls, col in CLS.items():
        m = (d["cls"] == cls).to_numpy()
        ax.hlines(y[m], d["ci_low"].to_numpy()[m] * 100, d["ci_high"].to_numpy()[m] * 100, color=col, lw=1.2)
        ax.plot(d["effect"].to_numpy()[m] * 100, y[m], "o", color=col, ms=3.5, label=f"{cls} ({m.sum()})")
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(d.index, fontsize=5)
    ax.set_title(title)
    ax.set_xlabel("relative error difference, % (< 0: focus method better)")
    ax.legend(loc="lower right", fontsize=7)


def fig_forest(perf_effects):
    keys = ["CD-PFN vs LGBMGain", "GAMformer vs LGBMGain", "CD-PFN vs GAMformer"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 11))
    for ax, k in zip(axes, keys):
        _forest(ax, perf_effects[k], k)
    fig.suptitle("Per-dataset paired performance (mean over 15 split×model cells, 95% bootstrap CI)", color=INK)
    fig.savefig(FIG / "fig1_forest_performance.png")
    plt.close(fig)
    fig, axes = plt.subplots(1, 4, figsize=(19, 11))
    for ax, k in zip(axes, ["CD-PFN vs RFImportance", "CD-PFN vs MI", "GAMformer vs RFImportance", "GAMformer vs MI"]):
        _forest(ax, perf_effects[k], k)
    fig.savefig(FIG / "figA1_forest_simple_baselines.png")
    plt.close(fig)


def fig_breakdown(br):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    for ax, by in zip(axes, ["budget_index", "model", "problem_type"]):
        sub = br[br["by"] == by]
        values = list(dict.fromkeys(sub["value"]))
        x = np.arange(len(values))
        for i, (k, col, ls) in enumerate(
            [
                ("CD-PFN vs LGBMGain", COL["CD-PFN"], "-"),
                ("GAMformer vs LGBMGain", COL["GAMformer"], "-"),
                ("CD-PFN vs RFImportance", COL["CD-PFN"], "--"),
                ("GAMformer vs RFImportance", COL["GAMformer"], "--"),
            ]
        ):
            s = sub[sub["comparison"] == k].set_index("value").reindex(values)
            off = (i - 1.5) * 0.08
            ax.errorbar(
                x + off,
                s["mean"] * 100,
                yerr=[(s["mean"] - s["ci_low"]) * 100, (s["ci_high"] - s["mean"]) * 100],
                fmt="o",
                ls=ls,
                color=col,
                ms=5,
                lw=1.5,
                capsize=0,
                label=k,
                mfc=col if ls == "-" else SURFACE,
            )
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels([str(v) for v in values], rotation=0 if by != "model" else 20)
        ax.set_title(
            {
                "budget_index": "by budget (0 = smallest k)",
                "model": "by downstream model",
                "problem_type": "by task type",
            }[by]
        )
    axes[0].set_ylabel("mean relative error difference, %\n(> 0: focus method worse)")
    axes[0].legend(fontsize=7, loc="upper right")
    fig.savefig(FIG / "fig2_breakdown_budget_model_task.png")
    plt.close(fig)


def fig_regimes(reg, reg_small):
    fig, axes = plt.subplots(1, 2, figsize=(15, 7), sharey=True)
    for ax, table, title in [(axes[0], reg, "all budgets"), (axes[1], reg_small, "small k (budgets 0-1)")]:
        sub = table[table["comparison"].isin(["CD-PFN vs LGBMGain", "GAMformer vs LGBMGain"])].dropna(subset=["diff"])
        regs = list(dict.fromkeys(sub["regime"]))
        for i, k in enumerate(["CD-PFN vs LGBMGain", "GAMformer vs LGBMGain"]):
            s = sub[sub["comparison"] == k].set_index("regime").reindex(regs)
            y = np.arange(len(regs)) + (i - 0.5) * 0.25
            col = COL[k.split(" vs ")[0]]
            ax.hlines(y, s["diff_low"] * 100, s["diff_high"] * 100, color=col, lw=1.5)
            ax.plot(s["diff"] * 100, y, "o", color=col, ms=5, label=k)
        ax.axvline(0, color=INK2, lw=0.8)
        labels = []
        for r in regs:
            n = int(sub[sub["regime"] == r]["n_in"].iloc[0])
            labels.append(f"{r}  (n={n}{'' if n >= R.MIN_GROUP and 71 - n >= R.MIN_GROUP else ', too few'})")
        ax.set_yticks(np.arange(len(regs)))
        ax.set_yticklabels(labels, fontsize=7)
        ax.set_xlabel("effect inside − effect outside, % rel. error (> 0: weaker inside)")
        ax.set_title(title)
    axes[0].invert_yaxis()
    axes[0].legend(fontsize=7, loc="lower right")
    fig.suptitle("Known limits: is the gap to LGBMGain larger inside the regime? (95% bootstrap CI)", color=INK)
    fig.savefig(FIG / "fig3_regimes_performance.png")
    plt.close(fig)


def fig_spearman(sp, sp_small):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, df, title in [(axes[0], sp, "all budgets"), (axes[1], sp_small, "small k (budgets 0–1)")]:
        feats = C_FEATS = list(dict.fromkeys(df["metafeature"]))
        for i, k in enumerate(["CD-PFN vs LGBMGain", "GAMformer vs LGBMGain"]):
            s = df[df["comparison"] == k].set_index("metafeature").reindex(C_FEATS)
            y = np.arange(len(feats)) + (i - 0.5) * 0.25
            col = COL[k.split(" vs ")[0]]
            ax.hlines(y, s["ci_low"], s["ci_high"], color=col, lw=1.5)
            ax.plot(s["rho"], y, "o", color=col, ms=5, label=k)
        ax.axvline(0, color=INK2, lw=0.8)
        ax.set_yticks(np.arange(len(feats)))
        ax.set_yticklabels(feats)
        ax.invert_yaxis()
        ax.set_xlabel("Spearman ρ with per-dataset effect (> 0: worse as feature grows)")
        ax.set_title(title)
    axes[0].legend(fontsize=7)
    fig.savefig(FIG / "fig4_metafeature_spearman.png")
    plt.close(fig)


def fig_validity_highdim(val_effects, d_orig):
    fig, ax = plt.subplots(figsize=(7, 4))
    for k in ["CD-PFN vs MI", "GAMformer vs MI"]:
        e = val_effects[k]
        x = d_orig.reindex(e.index)
        col = COL[k.split(" vs ")[0]]
        ax.scatter(x, e * 100, s=18, color=col, alpha=0.8, label=k, edgecolor=SURFACE, linewidth=0.8)
    ax.set_xscale("log")
    ax.axvline(256, color=INK2, lw=0.8, ls="--")
    ax.text(270, ax.get_ylim()[1] * 0.9, "d = 256: with 100% noise CD-PFN sees 2d > 512", fontsize=7, color=INK2)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xlabel("original features d (log)")
    ax.set_ylabel("normalised validity difference vs MI, pp\n(100% Gaussian noise; < 0: more noise selected)")
    ax.set_title("Validity vs dimensionality (100% noise)")
    ax.legend(fontsize=7)
    fig.savefig(FIG / "fig5_validity_vs_dimension.png")
    plt.close(fig)


def fig_overlap(per_ds, ov):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    ax = axes[0]
    g = ov.groupby("budget_index")["jaccard"].mean()
    ax.plot(g.index, g.values, "o-", color=INK2, lw=2, ms=6)
    ax.set_xlabel("budget index (0 = smallest k)")
    ax.set_ylabel("mean Jaccard of top-k sets")
    ax.set_title("CD-PFN vs GAMformer top-k overlap")
    ax.set_ylim(0, 1)
    ax = axes[1]
    ax.scatter(per_ds["J"], per_ds["r"] * 100, s=18, color=COL["CD-PFN"], edgecolor=SURFACE, linewidth=0.8)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xlabel("mean Jaccard (dataset)")
    ax.set_ylabel("CD-PFN − GAMformer rel. error, %")
    rho_abs = stats.spearmanr(per_ds["J"], per_ds["r"].abs())[0]
    rho = stats.spearmanr(per_ds["J"], per_ds["r"])[0]
    ax.set_title(f"Disagreement predicts gap size (ρ|·|={rho_abs:.2f}), not its sign (ρ={rho:.2f})")
    fig.savefig(FIG / "fig6_overlap.png")
    plt.close(fig)


def fig_headroom(h, ho):
    fig, ax = plt.subplots(figsize=(7, 4))
    bud = sorted(h["budget_index"].unique())
    ax.plot(
        bud,
        [h[h.budget_index == b].groupby("dataset")["random_gap"].mean().mean() * 100 for b in bud],
        "o-",
        color=CLS["tie"],
        lw=2,
        label="Random vs in-split oracle",
    )
    for m in ["CD-PFN", "GAMformer"]:
        ax.plot(
            bud,
            [h[h.budget_index == b].groupby("dataset")[f"{m}_gap"].mean().mean() * 100 for b in bud],
            "o--",
            color=COL[m],
            lw=1.5,
            mfc=SURFACE,
            label=f"{m} vs in-split oracle (optimistic)",
        )
        ax.plot(
            bud,
            [ho[ho.budget_index == b].groupby("dataset")[f"{m}_gap"].mean().mean() * 100 for b in bud],
            "o-",
            color=COL[m],
            lw=2,
            label=f"{m} vs held-out oracle (realistic)",
        )
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xlabel("budget index (0 = smallest k)")
    ax.set_ylabel("mean rel. error gap, %")
    ax.set_xticks(bud)
    ax.set_title("Headroom: gap to the best selector")
    ax.legend(fontsize=7)
    fig.savefig(FIG / "fig7_headroom.png")
    plt.close(fig)


def fig_stability(stab_effects, pts):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    ax = axes[0]
    g = pts.groupby(["method", "budget_index"])["stability"].mean().unstack()
    other = {"LGBMGain": "#1baf7a", "RFImportance": "#eda100", "MI": "#2a78d6"}
    for m in g.index:
        col = COL.get(m, other.get(m, CLS["tie"]))
        ax.plot(g.columns, g.loc[m], "o-", color=col, lw=2.2 if m in COL else 1.4, ms=5, label=m)
    ax.set_xlabel("budget index (0 = smallest k)")
    ax.set_ylabel("Nogueira stability (mean over datasets)")
    ax.set_title("Stability over 25 bootstraps")
    ax.set_xticks(range(5))
    ax.legend(fontsize=7, loc="lower left")
    ax = axes[1]
    _forest(ax, stab_effects["CD-PFN vs LGBMGain"].assign(ci_low=lambda d: d.ci_low, ci_high=lambda d: d.ci_high), "")
    ax.set_title("CD-PFN − LGBMGain stability per dataset (> 0: CD-PFN more stable)")
    ax.set_xlabel("Nogueira difference ×100")
    ax.set_yticklabels([])
    fig.savefig(FIG / "fig8_stability.png")
    plt.close(fig)


def fig_meta_scatter(mf, perf_effects, small_effects):
    m = mf.set_index("dataset")
    feats = [
        ("redundancy_max_abs_rho", "mean max |Spearman| per feature"),
        ("log10_p", "log10 features"),
        ("log10_n", "log10 training rows"),
        ("interaction_gain", "interaction gain (stumps → full GBDT)"),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(17, 7))
    for row, k in enumerate(["CD-PFN vs LGBMGain", "GAMformer vs LGBMGain"]):
        e = small_effects[k]
        for ax, (f, lab) in zip(axes[row], feats):
            x = m[f].reindex(e.index)
            col = [CLS[c] for c in e["cls"]]
            ax.scatter(x, e["effect"] * 100, c=col, s=18, edgecolor=SURFACE, linewidth=0.8)
            rho = stats.spearmanr(x, e["effect"], nan_policy="omit")[0]
            ax.axhline(0, color=INK2, lw=0.8)
            ax.set_xlabel(lab)
            ax.set_title(f"{k}, small k: ρ = {rho:.2f}", fontsize=9)
        axes[row][0].set_ylabel("rel. error difference, %")
    fig.savefig(FIG / "fig9_metafeature_scatter_small_k.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
