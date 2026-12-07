"""1a: seed-only vs bootstrap stability of CD-PFN and GAMformer (and, as an exploratory extension, PACE-SIS / -DC /
-HSIC and Kumo CLS), from the ``seed_stability`` cluster runs.

Per dataset, method and budget (Nogueira stability of the raw-column top-k sets):

* ``S_seed``: 25 random seeds on the original data (method randomness only);
* ``S_boot``: 10 bootstraps, seed 0 (as the published stability benchmark; repeat 0 reproduces it);
* ``S_boot_avg5``: the same 10 bootstraps, scores averaged over seeds 0..4 before the top-k;
* ``S_det``: the same 10 bootstraps with the deterministic variant (CD-PFN-full, GAMformer-allrows): data
  sensitivity only, where the variant is deterministic on that dataset.

Budgets are averaged per dataset. The method share of the bootstrap instability is (1 - S_seed) / (1 - S_boot)
(capped at 1); the paired bootstrap over the 10 bootstrap samples gives CIs for S_boot_avg5 - S_boot and
S_det - S_boot.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from tfmfs.selectarena import compare as C
from tfmfs.selectarena import selectors as fs
import numpy as np
import pandas as pd

from selectarena.benchmark.fs_config import _get_budget_feature_count

BASE = {
    "CD-PFN": "CD-PFN",
    "CD-PFN-full": "CD-PFN",
    "GAMformer": "GAMformer",
    "GAMformer-allrows": "GAMformer",
    # exploratory extension (2026-12-06): no deterministic variant, so no S_det
    "PACE-SIS": "PACE-SIS",
    "PACE-DC": "PACE-DC",
    "PACE-HSIC": "PACE-HSIC",
    "Kumo-CLS-Markus": "Kumo-CLS-Markus",
}


def _raw(scores: dict, sources: dict | None, b: int) -> list[str]:
    k = _get_budget_feature_count(len(scores), b=5, idx=b)
    sel = fs.topk(scores, k)
    src = sources or {}
    return list(dict.fromkeys(s for x in sel for s in src.get(x, [x])))


def read_runs(seed_dir: Path) -> pd.DataFrame:
    rows = []
    for path in sorted(Path(seed_dir).glob("*.json")):
        r = json.loads(path.read_text())
        j = r["job"]
        rows.append(
            {
                "dataset": j["dataset"],
                "method": j["method"],
                "base": BASE[j["method"]],
                "condition": j["condition"],
                "r": j["r"],
                "seed": j["seed"],
                "status": r.get("status"),
                "seconds": r.get("seconds", np.nan),
                "scores": r.get("scores"),
                "sources": r.get("sources"),
                "features": sorted(set(r.get("original_features") or [])),
                "num_samples": r.get("num_samples"),
                "settings": r.get("settings"),
                "data_source": r.get("data_source"),
            }
        )
    return pd.DataFrame(rows)


def _z(sel_lists: list[list[str]], features: list[str]) -> np.ndarray:
    return C._z_matrix(sel_lists, features)


def _avg_scores(score_dicts: list[dict]) -> dict:
    keys = list(score_dicts[0])
    return {k: float(np.mean([d[k] for d in score_dicts])) for k in keys}


def stability_table(runs: pd.DataFrame, n_boot: int = 1000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ok = runs[runs["status"] == "ok"]
    out = []
    for (dataset, base), g in ok.groupby(["dataset", "base"]):
        feats = g["features"].iloc[0]
        seed_runs = g[(g["condition"] == "seed") & (g["method"] == base)].sort_values("seed")
        boot = g[(g["condition"] == "boot") & (g["method"] == base)]
        det = g[g["condition"] == "det"].sort_values("r")
        rs = sorted(boot["r"].dropna().unique())
        b0 = {int(x["r"]): x for _, x in boot[boot["seed"] == 0].iterrows()}
        avg = {}
        for r in rs:
            grp = boot[boot["r"] == r]
            if len(grp) == 5:
                avg[int(r)] = {"scores": _avg_scores(list(grp["scores"])), "sources": grp["sources"].iloc[0]}
        dets = {int(x["r"]): x for _, x in det.iterrows()}
        row = {"dataset": dataset, "method": base, "n": g["num_samples"].max(), "p_raw": len(feats)}
        mats = defaultdict(list)  # condition -> per budget Z matrix (rows aligned by r for the boot variants)
        common = sorted(set(b0) & set(avg) & (set(dets) if dets else set(b0)))
        for b in range(5):
            if len(seed_runs) >= 2:
                mats["seed"].append(_z([_raw(x["scores"], x["sources"], b) for _, x in seed_runs.iterrows()], feats))
            mats["boot"].append(_z([_raw(b0[r]["scores"], b0[r]["sources"], b) for r in sorted(b0)], feats))
            if avg:
                mats["avg5"].append(_z([_raw(avg[r]["scores"], avg[r]["sources"], b) for r in sorted(avg)], feats))
            if dets:
                mats["det"].append(_z([_raw(dets[r]["scores"], dets[r]["sources"], b) for r in sorted(dets)], feats))
            # aligned matrices on the common bootstrap samples for the paired CIs
            mats["boot_c"].append(_z([_raw(b0[r]["scores"], b0[r]["sources"], b) for r in common], feats))
            if avg:
                mats["avg5_c"].append(_z([_raw(avg[r]["scores"], avg[r]["sources"], b) for r in common], feats))
            if dets:
                mats["det_c"].append(_z([_raw(dets[r]["scores"], dets[r]["sources"], b) for r in common], feats))
        for cond in ("seed", "boot", "avg5", "det"):
            row[f"S_{cond}"] = float(np.nanmean([C.nogueira_matrix(z) for z in mats[cond]])) if mats[cond] else np.nan
        row["n_seed"], row["n_boot"], row["n_det"] = len(seed_runs), len(b0), len(dets)
        for cond in ("avg5", "det"):
            if mats[f"{cond}_c"] and len(common) >= 3:
                diffs = []
                for _ in range(n_boot):
                    idx = rng.integers(0, len(common), len(common))
                    d = [C.nogueira_matrix(a[idx]) - C.nogueira_matrix(bm[idx]) for a, bm in zip(mats[f"{cond}_c"], mats["boot_c"])]
                    diffs.append(np.nanmean(d))
                row[f"{cond}_minus_boot_low"] = float(np.nanquantile(diffs, 0.025))
                row[f"{cond}_minus_boot_high"] = float(np.nanquantile(diffs, 0.975))
        inst_boot = 1 - row["S_boot"]
        row["method_share"] = float(min(1.0, (1 - row["S_seed"]) / inst_boot)) if inst_boot > 1e-9 else np.nan
        row["sec_per_fit"] = float(g[(g["method"] == base)]["seconds"].median())
        row["sec_per_fit_det"] = float(det["seconds"].median()) if len(det) else np.nan
        row["deterministic_variant"] = det["method"].iloc[0] if len(det) else None
        row["data_source"] = ",".join(sorted(set(g["data_source"].dropna())))
        out.append(row)
    return pd.DataFrame(out)
