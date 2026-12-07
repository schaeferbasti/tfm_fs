"""Part 0, step 3: robustness checks of the diagnosis. Tables and figures for part0_diagnosis/README.md.

    SELECTARENA_REPO=<SelectArena checkout> python part0_diagnosis/03_robustness.py      # 1b and 1c
    ... python part0_diagnosis/03_robustness.py --seed-runs results/selectarena_runs/seed_stability       # also 1a

Needs the tables of 01_weaknesses.py and 02_interaction_proxies.py (results/part0/tables). 1a's fits are the
``seed_stability`` cluster experiment (``python -m tfmfs.cluster``); 1d is code reading (see the README).
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from tfmfs.paths import RESULTS
from tfmfs.selectarena import results as load
from tfmfs.selectarena import robustness as RB

warnings.filterwarnings("ignore", category=FutureWarning)

PART0 = RESULTS / "part0"
FIG = PART0 / "figures" / "robustness"
TAB = PART0 / "tables" / "robustness"


def stability_effects() -> dict[tuple[str, str], pd.Series]:
    out = {}
    for a in ("CD-PFN", "GAMformer"):
        for b in [*RB.COMPARATORS, "F-Test"]:
            d = pd.read_csv(PART0 / "tables" / f"stab_per_dataset_{a}_vs_{b}.csv")
            out[(a, b)] = d.set_index("dataset")["effect"]
    return out


def validity_effects() -> dict[tuple[str, str, str], pd.Series]:
    val = load.validity_all()
    w = val.pivot_table(index=["dataset", "budget_index", "noise"], columns="method", values="validity_norm")
    out = {}
    for a in ("CD-PFN", "GAMformer"):
        for b in ("LGBMGain", "RFImportance", "MI", "F-Test"):
            for nz in (0.5, 1.0):
                out[(a, b, str(nz))] = (w[a] - w[b]).xs(nz, level="noise").groupby("dataset").mean().dropna()
    return out


def run_1b(mf: pd.DataFrame, interaction_cols: dict[str, str]) -> pd.DataFrame:
    perf = load.performance()
    pe = RB.perf_effects(perf)
    se = stability_effects()
    ve = validity_effects()

    def effect_of(c: RB.Cell, comp: str):
        if c.outcome == "performance":
            return pe[(c.model, comp, c.budgets)]
        if c.outcome == "stability":
            return se[(c.model, comp)]
        return ve[(c.model, comp, c.budgets)]

    df = RB.sensitivity_table(mf, RB.cells(mf, interaction_cols), effect_of)
    return df


def fig_sensitivity(df: pd.DataFrame, path: Path) -> None:
    """One panel per finding: DiD with CI per (cut-off × budgets), coloured by comparator; filled = global q < 0.05."""
    findings = list(dict.fromkeys(df["finding"]))
    ncol = 3
    nrow = int(np.ceil(len(findings) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(15, 3.6 * nrow), squeeze=False)
    colors = {"LGBMGain": "#2a78d6", "RFImportance": "#1f9e89", "MI": "#eb6834", "F-Test": "#7a5c3e"}
    for ax, f in zip(axes.flat, findings):
        g = df[df["finding"] == f].reset_index(drop=True)
        labels = (g["cutoff"] + " | " + g["budgets"]).tolist()
        uniq = list(dict.fromkeys(labels))
        comps = list(dict.fromkeys(g["comparator"]))
        for i, comp in enumerate(comps):
            h = g[g["comparator"] == comp]
            y = [uniq.index(lab) + (i - (len(comps) - 1) / 2) * 0.18 for lab in (h["cutoff"] + " | " + h["budgets"])]
            scale = 100 if f.split()[-1] not in ("n",) else 1
            sc = 100 if h["outcome"].iloc[0] in ("performance", "validity") else 1
            del scale
            ax.errorbar(
                h["diff"] * sc,
                y,
                xerr=[(h["diff"] - h["diff_low"]) * sc, (h["diff_high"] - h["diff"]) * sc],
                fmt="none",
                ecolor=colors[comp],
                elinewidth=1,
                alpha=0.7,
            )
            sig = h["significant_global"].to_numpy()
            ys = np.asarray(y)
            ax.scatter(h["diff"][sig] * sc, ys[sig], color=colors[comp], s=22, zorder=3, label=comp)
            ax.scatter(h["diff"][~sig] * sc, ys[~sig], facecolor="white", edgecolor=colors[comp], s=22, zorder=3)
            rep = h["reported_in_step1"].to_numpy()
            ax.scatter(h["diff"][rep] * sc, ys[rep], marker="s", facecolor="none", edgecolor="black", s=70, zorder=4)
        ax.axvline(0, color="#999", lw=0.8)
        ax.set_yticks(range(len(uniq)))
        ax.set_yticklabels(uniq, fontsize=7)
        ax.invert_yaxis()
        unit = "pp" if g["outcome"].iloc[0] in ("performance", "validity") else "Nogueira"
        ax.set_title(f, fontsize=10)
        ax.set_xlabel(f"inside − outside ({unit})", fontsize=8)
        ax.legend(fontsize=7, loc="best")
    for ax in axes.flat[len(findings) :]:
        ax.axis("off")
    fig.suptitle(
        "Cut-off sensitivity: filled = global BH q < 0.05 in the weakness direction; square = cell reported in Step 1",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _partial_spearman(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> float:
    from scipy import stats

    rx, ry, rz = (stats.rankdata(v) for v in (x, y, z))
    res = [a - np.polyval(np.polyfit(rz, a, 1), rz) for a in (rx, ry)]
    return float(np.corrcoef(*res)[0, 1])


def proxy_correlations(mf: pd.DataFrame, interaction_cols: dict[str, str], n_boot: int = 2000) -> pd.DataFrame:
    """Per proxy and comparison: Spearman and partial Spearman (log p) of the proxy with the per-dataset effect
    (all budgets and budgets {0,1}), on all datasets and on n >= 300, with bootstrap CIs over datasets."""
    from scipy import stats

    perf = load.performance()
    pe = RB.perf_effects(perf)
    rng = np.random.default_rng(0)
    rows = []
    for model in ("CD-PFN", "GAMformer"):
        for comp in RB.COMPARATORS:
            for budgets in ("all", "{0,1}"):
                eff = pe[(model, comp, budgets)]
                for lab, col in interaction_cols.items():
                    for subset in ("all", "n >= 300"):
                        m = mf.set_index("dataset")
                        if subset != "all":
                            m = m[m["n_train"] >= 300]
                        j = pd.concat([m[col], m["log10_p"], eff.rename("e")], axis=1, join="inner").dropna()
                        x, y, z = j[col].to_numpy(), j["e"].to_numpy(), j["log10_p"].to_numpy()
                        rho = stats.spearmanr(x, y).statistic
                        prho = _partial_spearman(x, y, z)
                        bs, bp = [], []
                        for _ in range(n_boot):
                            i = rng.integers(0, len(x), len(x))
                            bs.append(stats.spearmanr(x[i], y[i]).statistic)
                            bp.append(_partial_spearman(x[i], y[i], z[i]))
                        rows.append(
                            {
                                "model": model,
                                "comparator": comp,
                                "budgets": budgets,
                                "proxy": lab,
                                "datasets": subset,
                                "n": len(x),
                                "spearman": rho,
                                "spearman_low": np.nanquantile(bs, 0.025),
                                "spearman_high": np.nanquantile(bs, 0.975),
                                "partial_logp": prho,
                                "partial_low": np.nanquantile(bp, 0.025),
                                "partial_high": np.nanquantile(bp, 0.975),
                            }
                        )
    return pd.DataFrame(rows)


def interaction_regime_low_p(mf: pd.DataFrame, interaction_cols: dict[str, str], max_p: int = 100) -> pd.DataFrame:
    """Interaction regime (top third of each proxy) within p <= max_p only, so high p cannot drive it."""
    pe = RB.perf_effects(load.performance())
    rng = np.random.default_rng(0)
    low = mf[mf["p"] <= max_p].reset_index(drop=True)
    rows = []
    for model in ("CD-PFN", "GAMformer"):
        for comp in RB.COMPARATORS:
            eff = pe[(model, comp, "all")]
            eff = eff[eff.index.isin(low["dataset"])]
            for lab, col in interaction_cols.items():
                mask = low[col] >= low[col].quantile(2 / 3)
                r = RB.did(low, eff, mask, rng)
                rows.append({"model": model, "comparator": comp, "proxy": lab, **r})
    return pd.DataFrame(rows)


def fig_seed(st: pd.DataFrame, path: Path) -> None:
    """Per dataset: Nogueira stability across seeds, bootstraps (seed 0), bootstraps with 5-seed averaging and
    bootstraps with the deterministic variant."""
    methods = [m for m in ("CD-PFN", "GAMformer", "Kumo-CLS-Markus", "PACE-SIS", "PACE-DC", "PACE-HSIC") if m in set(st["method"])]
    ncol = min(3, len(methods))
    nrow = -(-len(methods) // ncol)
    fig, axes = plt.subplots(
        nrow, ncol, figsize=(6.5 * ncol, nrow * (0.32 * st["dataset"].nunique() + 2)), sharey=True, squeeze=False
    )
    axes = axes.ravel()
    marks = {
        "S_seed": ("seeds only", "#6250d6", "o"),
        "S_boot": ("bootstrap, seed 0", "#eb6834", "s"),
        "S_avg5": ("bootstrap, 5-seed mean", "#2a78d6", "^"),
        "S_det": ("bootstrap, deterministic", "#1f9e89", "D"),
    }
    order = st.groupby("dataset")["n"].max().sort_values().index.tolist()
    for ax, method in zip(axes, methods):
        g = st[st["method"] == method].set_index("dataset").reindex(order)
        for col, (lab, c, m) in marks.items():
            ax.scatter(g[col], range(len(order)), color=c, marker=m, s=30, label=lab, zorder=3)
        for i, (lo, hi) in enumerate(
            zip(g[["S_seed", "S_boot", "S_avg5", "S_det"]].min(1), g[["S_seed", "S_boot", "S_avg5", "S_det"]].max(1))
        ):
            ax.plot([lo, hi], [i, i], color="#ccc", lw=1, zorder=1)
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels([f"{d} (n={int(n)})" for d, n in zip(order, st.groupby("dataset")["n"].max().reindex(order))], fontsize=7)
        ax.set_xlabel("Nogueira stability (mean over budgets)")
        ax.set_title(method if method in ("CD-PFN", "GAMformer") else f"{method} (exploratory)")
        ax.set_xlim(0, 1.02)
    for ax in axes[len(methods):]:
        ax.set_visible(False)
    axes[0].legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed-runs", type=Path, default=None)
    args = parser.parse_args()
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    summary: dict = {}

    mf = pd.read_csv(PART0 / "tables" / "metafeatures.csv")
    interaction_cols = {"GBDT stumps→full": "interaction_gain"}
    proxies_path = TAB / "interaction_proxies.csv"
    if proxies_path.exists():
        prox = pd.read_csv(proxies_path)
        mf = mf.merge(prox.drop(columns=["problem_type"], errors="ignore"), on="dataset", how="left")
        for col, lab in [
            ("gap_gam_pairs", "GAM→GAM+pairs"),
            ("gap_gam_mlp", "GAM→MLP"),
            ("gap_gam_tabicl", "GAM→TabICLv2"),
        ]:
            if col in mf:
                interaction_cols[lab] = col

    sens = run_1b(mf, interaction_cols)
    sens.to_csv(TAB / "cutoff_sensitivity.csv", index=False)
    fs = RB.finding_summary(sens)
    fs.to_csv(TAB / "cutoff_sensitivity_summary.csv", index=False)
    summary["n_cells_global_family"] = len(sens)
    fig_sensitivity(sens[~sens["finding"].str.contains("interactions")], FIG / "fig_r1_cutoff_sensitivity.png")
    fig_sensitivity(sens[sens["finding"].str.contains("interactions")], FIG / "fig_r2_interaction_proxies.png")

    # 1c: Spearman / partial Spearman (controlling log p) of each proxy with the per-dataset effects
    if len(interaction_cols) > 1:
        pc = proxy_correlations(mf, interaction_cols)
        pc.to_csv(TAB / "interaction_proxy_correlations.csv", index=False)
        interaction_regime_low_p(mf, interaction_cols).to_csv(TAB / "interaction_regime_p_le_100.csv", index=False)

    if args.seed_runs is not None:
        from tfmfs.selectarena import seed_stability as SS

        st = SS.stability_table(SS.read_runs(args.seed_runs))
        st.to_csv(TAB / "seed_stability.csv", index=False)
        fig_seed(st, FIG / "fig_r3_seed_vs_bootstrap.png")
        summary["seed_stability_datasets"] = len(st)

    (TAB / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(fs.to_string())


if __name__ == "__main__":
    main()
