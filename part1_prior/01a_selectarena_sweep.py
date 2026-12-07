"""Part 1, step 1: the pre-registered SelectArena sweep. Tables, figures and tests H1-H4.

Protocol: part1_prior/step1_preregistration.md (experiments 2a = p x n sweep, 2b = noise-shape validity).
Results: part1_prior/README.md. The runs come from the cluster (`python -m tfmfs.cluster`, src/tfmfs/cluster/README.md):
data from `tfmfs.synthetic.copula` / `tfmfs.synthetic.noise`, selectors called through SelectArena.

    SELECTARENA_REPO=<SelectArena checkout> python part1_prior/01a_selectarena_sweep.py [--runs results/selectarena_runs]

Reads ``<runs>/{width_sweep,width_downstream,noise_validity,noise_validity_real}/*.json`` (2a, 2a downstream, 2b
synthetic, 2b real) and writes ``results/part1/selectarena_sweep/tables/*.csv``
(``tests.csv``: H1-H4 with BH over the confirmatory family) and ``.../figures/*.png``. The decision rules are
coded as written in the protocol, before any result was seen; do not change them.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from tfmfs.metrics.stats import bh, boot_stat, bootstrap_mean_ci
from tfmfs.paths import RESULTS, RUNS
from tfmfs.selectarena import selectors as fs

from selectarena.benchmark.fs_config import _get_budget_feature_count  # noqa: E402

OUT = RESULTS / "part1" / "selectarena_sweep"
TAB = OUT / "tables"
FIG = OUT / "figures"
S = 8
ROPE = 0.05
METHODS = ["CD-PFN", "CD-PFN-full", "GAMformer", "LGBMGain", "RFImportance", "Lasso", "ElasticNet", "MI", "F-Test"]
COLORS = {
    "CD-PFN": "#6250d6",
    "CD-PFN-full": "#a99cf0",
    "GAMformer": "#e87ba4",
    "LGBMGain": "#2a78d6",
    "RFImportance": "#1f9e89",
    "Lasso": "#7a5c3e",
    "ElasticNet": "#c4a484",
    "MI": "#eb6834",
    "F-Test": "#888888",
}


def _read(runs: Path, exp: str) -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted((runs / exp).glob("*.json"))]


# ----------------------------------------------------------------------------------------------- 2a metrics


def selection_metrics(scores: dict, truth: list[str], decoys: list[str]) -> dict:
    from sklearn.metrics import average_precision_score

    t = set(truth)
    out = {}
    for k in (S, 2 * S):
        hits = len(t & set(fs.topk(scores, k)))
        out[f"recall@{k}"] = hits / len(t)
        out[f"precision@{k}"] = hits / k
    names = list(scores)
    v = np.array([scores[n] for n in names], dtype=float)
    v = np.nan_to_num(v, nan=-np.inf)
    v[np.isinf(v)] = np.nanmin(v[np.isfinite(v)]) - 1 if np.isfinite(v).any() else 0
    out["auprc"] = float(average_precision_score([n in t for n in names], v))
    order = fs.topk(scores, len(scores))
    rank = {n: i for i, n in enumerate(order)}
    med_true = float(np.median([rank[n] for n in truth]))
    out["decoy_share"] = float(np.mean([rank[d] < med_true for d in decoys])) if decoys else np.nan
    return out


def table_2a(runs: Path) -> pd.DataFrame:
    rows = []
    for r in _read(runs, "width_sweep"):
        j = r["job"]
        row = {k: j[k] for k in ("p", "n", "task", "rep", "method")}
        row.update(status=r.get("status"), seconds=r.get("seconds", r.get("wall_seconds")))
        if r.get("status") == "ok":
            row.update(selection_metrics(r["scores"], r["truth"], r["decoys"]))
        rows.append(row)
    return pd.DataFrame(rows)


def table_width_downstream(runs: Path) -> pd.DataFrame:
    rows = []
    for r in _read(runs, "width_downstream"):
        if r.get("status") != "ok":
            continue
        for x in r["rows"]:
            rows.append({**{k: r["job"][k] for k in ("p", "n", "task", "rep")}, **x})
    return pd.DataFrame(rows)


def cell_means(df: pd.DataFrame, value: str, keys: list[str], seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    out = []
    for key, g in df.dropna(subset=[value]).groupby(keys):
        x = g[value].to_numpy()
        lo, hi = bootstrap_mean_ci(x, rng, 2000)
        out.append(
            {
                **dict(zip(keys, key if isinstance(key, tuple) else (key,))),
                "mean": x.mean(),
                "low": lo,
                "high": hi,
                "n_datasets": len(x),
            }
        )
    return pd.DataFrame(out)


# ----------------------------------------------------------------------------------------------- bootstrap helpers


def _wide(df: pd.DataFrame, value: str, unit: list[str]) -> pd.DataFrame:
    return df.pivot_table(index=unit, columns="method", values=value)


# ----------------------------------------------------------------------------------------------- H1-H3


def tests_2a(t: pd.DataFrame) -> list[dict]:
    """H1, H2, H3 on recall@s, averaged over the two tasks (each dataset = one (p, n, task, rep))."""
    rows: list[dict] = []
    unit = ["p", "n", "task", "rep"]
    w = _wide(t[t["status"] == "ok"], "recall@8", unit).reset_index()
    # CD-PFN-full equals CD-PFN wherever it was not run (n <= row_budget(p): no subsampling, no case-control)
    if "CD-PFN-full" in w:
        w["CD-PFN-full"] = w["CD-PFN-full"].fillna(w["CD-PFN"])

    # H1: n = 5000, DiD of (CD-PFN - B) between p > 512 and p <= 512
    h = w[w["n"] == 5000].copy()
    h["wide"] = h["p"] > 512
    for cd in ("CD-PFN", "CD-PFN-full"):
        if cd not in h:
            continue
        for b in ("LGBMGain", "RFImportance", "Lasso"):
            u = h.dropna(subset=[cd, b]).assign(d=lambda x, cd=cd, b=b: x[cd] - x[b])

            def stat(x):
                return x.loc[x["wide"], "d"].mean() - x.loc[~x["wide"], "d"].mean()

            est, lo, hi, p = boot_stat(u, ["p", "task"], stat)
            rows.append(
                {
                    "hypothesis": "H1",
                    "test": f"{cd} vs {b}: DiD recall@s, p>512 minus p<=512, n=5000",
                    "confirmatory": cd == "CD-PFN",
                    "estimate": est,
                    "ci_low": lo,
                    "ci_high": hi,
                    "p": p,
                    "criterion": f"< -{ROPE} and CI < 0",
                    "met": bool(est < -ROPE and hi < 0),
                }
            )

    # H2: L_m = recall(n/p >= 5) - recall(n/p <= 0.3)
    w["ratio"] = w["n"] / w["p"]
    g2 = w[(w["ratio"] >= 5) | (w["ratio"] <= 0.3)].copy()
    g2["easy"] = g2["ratio"] >= 5
    multi = ["LGBMGain", "RFImportance", "Lasso", "ElasticNet"]

    def L(x, m):
        return x.loc[x["easy"], m].mean() - x.loc[~x["easy"], m].mean()

    for m in multi:
        est, lo, hi, p = boot_stat(g2.dropna(subset=[m]), ["p", "n", "task"], lambda x, m=m: L(x, m))
        rows.append(
            {
                "hypothesis": "H2",
                "test": f"L_{m}: recall(n/p>=5) - recall(n/p<=0.3)",
                "confirmatory": True,
                "estimate": est,
                "ci_low": lo,
                "ci_high": hi,
                "p": p,
                "criterion": f"> {ROPE} and CI > 0",
                "met": bool(est > ROPE and lo > 0),
            }
        )
    cols = ["CD-PFN", *multi]
    g2c = g2.dropna(subset=cols)
    est, lo, hi, p = boot_stat(
        g2c, ["p", "n", "task"], lambda x: L(x, "CD-PFN") - float(np.median([L(x, m) for m in multi]))
    )
    rows.append(
        {
            "hypothesis": "H2",
            "test": "L_CD-PFN - median_m L_m",
            "confirmatory": False,
            "estimate": est,
            "ci_low": lo,
            "ci_high": hi,
            "p": p,
            "criterion": f"<= {ROPE} and CI upper <= {2 * ROPE}",
            "met": bool(est <= ROPE and hi <= 2 * ROPE),
        }
    )
    est, lo, hi, p = boot_stat(g2.dropna(subset=["CD-PFN"]), ["p", "n", "task"], lambda x: L(x, "CD-PFN"))
    rows.append(
        {
            "hypothesis": "H2",
            "test": "L_CD-PFN (descriptive)",
            "confirmatory": False,
            "estimate": est,
            "ci_low": lo,
            "ci_high": hi,
            "p": p,
            "criterion": "",
            "met": None,
        }
    )

    # H3: GAMformer vs LGBMGain
    g3 = w.dropna(subset=["GAMformer", "LGBMGain"]).assign(d=lambda x: x["GAMformer"] - x["LGBMGain"])

    def did(x, p_from, p_to):
        return x.loc[x["p"] == p_to, "d"].mean() - x.loc[x["p"] == p_from, "d"].mean()

    a_units = g3[(g3["n"] == 5000) & g3["p"].isin([512, 2048])]
    b_units = g3[(g3["n"] <= 300) & g3["p"].isin([512, 2048])]
    est_a = boot_stat(a_units, ["p", "task"], lambda x: did(x, 512, 2048))
    rows.append(
        {
            "hypothesis": "H3",
            "test": "(a) GAMformer vs LGBMGain: DiD recall@s p 512->2048 at n=5000",
            "confirmatory": True,
            "estimate": est_a[0],
            "ci_low": est_a[1],
            "ci_high": est_a[2],
            "p": est_a[3],
            "criterion": f"< -{ROPE} and CI < 0",
            "met": bool(est_a[0] < -ROPE and est_a[2] < 0),
        }
    )
    ab = pd.concat([a_units.assign(grp="a"), b_units.assign(grp="b")])
    est_b = boot_stat(
        ab,
        ["grp", "p", "n", "task"],
        lambda x: did(x[x["grp"] == "a"], 512, 2048) - did(x[x["grp"] == "b"], 512, 2048),
    )
    rows.append(
        {
            "hypothesis": "H3",
            "test": "(b) DiD(a) - DiD at n<=300 (no row cap)",
            "confirmatory": True,
            "estimate": est_b[0],
            "ci_low": est_b[1],
            "ci_high": est_b[2],
            "p": est_b[3],
            "criterion": f"< -{ROPE} and CI < 0",
            "met": bool(est_b[0] < -ROPE and est_b[2] < 0),
        }
    )
    c_units = g3[g3["p"].isin([2048, 4096])]
    est_c = boot_stat(c_units, ["p", "n", "task"], lambda x: did(x, 2048, 4096))
    rows.append(
        {
            "hypothesis": "H3",
            "test": "(c) GAMformer vs LGBMGain: DiD recall@s p 2048->4096, pooled over n",
            "confirmatory": False,
            "estimate": est_c[0],
            "ci_low": est_c[1],
            "ci_high": est_c[2],
            "p": est_c[3],
            "criterion": f"< -{ROPE} and CI < 0",
            "met": bool(est_c[0] < -ROPE and est_c[2] < 0),
        }
    )
    return rows


# ----------------------------------------------------------------------------------------------- 2b


def _validity_rows(results: list[dict], real: bool) -> pd.DataFrame:
    rows = []
    for r in results:
        if r.get("status") != "ok":
            continue
        j = r["job"]
        orig = set(r["original_features"])
        p_orig = len(orig)
        src = r.get("sources") or {}
        for b in range(5):
            k = _get_budget_feature_count(len(r["scores"]), b=5, idx=b)
            sel = fs.topk(r["scores"], k)
            raw = list(dict.fromkeys(s for x in sel for s in src.get(x, [x]))) if real else sel
            v = sum(f in orig for f in raw) / k
            rows.append(
                {
                    "unit": j["dataset"] if real else f"{j['p_orig']}|{j['task']}|{j['rep']}",
                    "method": j["method"],
                    "noise": j["noise"],
                    "shape": j["shape"],
                    "draw": j["draw"],
                    "budget_index": b,
                    "validity_norm": v / min(1.0, p_orig / k),
                }
            )
    return pd.DataFrame(rows)


def tests_2b(v: pd.DataFrame, label: str, confirmatory: bool) -> list[dict]:
    """H4: D_m = V(permuted) - V(gaussian) per unit (draws, noise levels and budgets averaged);
    D_CD-PFN - D_B > ROPE with CI > 0 for >= 2 of F-Test, MI, LGBMGain."""
    per = v.groupby(["unit", "method", "shape"])["validity_norm"].mean().unstack("shape")
    D = (per["permuted"] - per["gaussian"]).unstack("method")
    rows = []
    for b in ("F-Test", "MI", "LGBMGain"):
        u = D[["CD-PFN", b]].dropna().assign(d=lambda x, b=b: x["CD-PFN"] - x[b], s="all").reset_index()
        est, lo, hi, p = boot_stat(u, ["s"], lambda x: x["d"].mean())
        rows.append(
            {
                "hypothesis": "H4",
                "test": f"{label}: D_CD-PFN - D_{b} (D = V(permuted) - V(gaussian))",
                "confirmatory": confirmatory,
                "estimate": est,
                "ci_low": lo,
                "ci_high": hi,
                "p": p,
                "criterion": f"> {ROPE} and CI > 0",
                "met": bool(est > ROPE and lo > 0),
                "n_units": len(u),
            }
        )
    return rows


# ----------------------------------------------------------------------------------------------- figures


def fig_recall_grid(cm: pd.DataFrame, path: Path, value_label: str) -> None:
    methods = [m for m in METHODS if m in set(cm["method"])]
    ns = sorted(cm["n"].unique())
    fig, axes = plt.subplots(1, len(ns), figsize=(4 * len(ns), 3.6), sharey=True, squeeze=False)
    for ax, n in zip(axes[0], ns):
        for m in methods:
            g = cm[(cm["n"] == n) & (cm["method"] == m)].sort_values("p")
            if g.empty:
                continue
            ax.plot(g["p"], g["mean"], marker="o", ms=3, lw=1.5, color=COLORS[m], label=m)
            ax.fill_between(g["p"], g["low"], g["high"], color=COLORS[m], alpha=0.12, lw=0)
        ax.axvline(512, color="#999", ls=":", lw=1)
        ax.set_xscale("log", base=2)
        ax.set_title(f"n = {n}")
        ax.set_xlabel("p")
    axes[0][0].set_ylabel(value_label)
    axes[0][-1].legend(fontsize=7, loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_validity_shapes(v: pd.DataFrame, path: Path, title: str) -> None:
    per = v.groupby(["unit", "method", "shape"])["validity_norm"].mean().reset_index()
    cm = cell_means(per, "validity_norm", ["method", "shape"])
    methods = [m for m in METHODS if m in set(cm["method"])]
    shapes = ["gaussian", "permuted", "binary", "heavy"]
    fig, ax = plt.subplots(figsize=(10, 3.8))
    width = 0.8 / len(shapes)
    shade = {"gaussian": "#444", "permuted": "#888", "binary": "#bbb", "heavy": "#ddd"}
    for i, sh in enumerate(shapes):
        g = cm[cm["shape"] == sh].set_index("method").reindex(methods)
        x = np.arange(len(methods)) + (i - 1.5) * width
        ax.bar(x, g["mean"], width * 0.9, color=shade[sh], label=sh, edgecolor="white")
        ax.errorbar(
            x, g["mean"], yerr=[g["mean"] - g["low"], g["high"] - g["mean"]], fmt="none", ecolor="black", lw=0.8
        )
    ax.set_xticks(np.arange(len(methods)))
    ax.set_xticklabels(methods, rotation=20, fontsize=8)
    ax.set_ylabel("normalised validity")
    ax.set_title(title)
    ax.legend(title="noise shape", fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------------------------- main


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, default=RUNS)
    args = parser.parse_args()
    TAB.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    tests: list[dict] = []

    if (args.runs / "width_sweep").exists():
        t = table_2a(args.runs)
        t.to_csv(TAB / "width_sweep_per_dataset.csv", index=False)
        t[t["status"] != "ok"].to_csv(TAB / "width_sweep_not_ok.csv", index=False)
        for metric in ("recall@8", "recall@16", "precision@16", "auprc", "decoy_share"):
            cm = cell_means(t, metric, ["method", "p", "n"])
            cm.to_csv(TAB / f"width_sweep_cells_{metric.replace('@', '_at_')}.csv", index=False)
            fig_recall_grid(cm, FIG / f"fig_width_sweep_{metric.replace('@', '_at_')}.png", metric)
        tests += tests_2a(t)
    if (args.runs / "width_downstream").exists():
        d = table_width_downstream(args.runs)
        d.to_csv(TAB / "width_downstream.csv", index=False)
        for (model, k), g in d.groupby(["model", "k"]):
            cm = cell_means(g, "error", ["method", "p", "n"])
            cm.to_csv(TAB / f"width_downstream_cells_{model}_k{k}.csv", index=False)
            fig_recall_grid(
                cm[cm["method"] != "oracle"],
                FIG / f"fig_width_downstream_{model}_k{k}.png",
                f"test error ({model}, k={k})",
            )
    for exp, real, label, conf in (
        ("noise_validity_real", True, "real", True),
        ("noise_validity", False, "synthetic", True),
    ):
        if (args.runs / exp).exists():
            v = _validity_rows(_read(args.runs, exp), real)
            v.to_csv(TAB / f"{exp}_validity.csv", index=False)
            fig_validity_shapes(v, FIG / f"fig_{exp}_validity_by_shape.png", f"Validity by noise shape ({label})")
            tests += tests_2b(v, label, conf)
    if tests:
        tt = pd.DataFrame(tests)
        tt.loc[tt["estimate"].isna(), "met"] = None  # not evaluated (no data), not "not met"
        conf = tt["confirmatory"].astype(bool)
        tt["q_bh_confirmatory"] = np.nan
        tt.loc[conf, "q_bh_confirmatory"] = bh(tt.loc[conf, "p"].to_numpy())
        tt.to_csv(TAB / "tests.csv", index=False)
        pd.set_option("display.width", 220)
        print(
            tt[["hypothesis", "test", "estimate", "ci_low", "ci_high", "q_bh_confirmatory", "met"]].round(3).to_string()
        )


if __name__ == "__main__":
    main()
