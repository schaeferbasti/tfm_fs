"""Part 2, Kumo CLS study, first experiments: analysis of the cluster experiment ``cls_probe``.

    PYTHONPATH=src python part2_symmetry/03_cls_probe.py [--runs results/selectarena_runs/cls_probe]

Synthetic and semi-synthetic probe tables: n labelled context rows (what Kumo CLS sees) plus extra unlabelled query
rows. Also sets the difficulty steps for a later pre-registration. It reports, per setting (kind, p, n, task,
signal, pair) and scoring condition:

* conditions: ``b0`` (published Kumo CLS, on the context rows), ``plain_ctx`` / ``plain_qry`` (plain shuffle with
  paired randomness, scored on context or query rows; plain_ctx is b0 without its randomness), ``cond_ctx`` /
  ``cond_qry`` (conditional shuffle), ``qonly_qry`` (query-only shuffle, label-free);
* recall@8, AUPRC of the relevant set, the mean rank of the product pair, the decoy share of the top 8, and
  whether a metric is stuck at its floor or ceiling (`difficulty.csv`, the main output);
* A1 (`a1_target_swap.csv`): recall of the *other* target's relevant set, and the share of a relevant feature's
  score that disappears when the target is swapped (paired: same X, same shuffles);
* A3 (`a3_feature_types.csv`): mean percentile rank per feature type (roles, decoys, distinctive noise);
* A4 (`a4_probes.csv`): probes of y and x_j on query rows: CLS vs raw X vs random ReLU features, and per layer;
* A5 (`a5_tokens_layers.csv`): AUPRC from each readout token and from each layer's readout tokens.
* E1 atlas (`e1_atlas.csv`, 2026-12-07): probe quality on query rows of y, f, the other target's y and f, and each
  component of f (incl. the product x6 * x7), from the CLS under each context labelling (own, other target,
  permuted labels) next to raw X and random ReLU features; per layer for y and f (`e1_layers.csv`); linear CKA
  between the labellings' embeddings per layer (`e1_cka.csv`); retention of x_j by feature type and labelling
  (`e1_retention.csv`): does the CLS keep the relevant features of the target it was given?
* E2 free scores (rows ``probe``, ``retain``, ``steer``, ``steer_other`` in `difficulty.csv`): the probe score
  (B2), retention of x_j under the own labelling, and retention own minus permuted (other) labelling.

Exploratory: nothing here is a test; the pre-registration fixes the hypotheses afterwards.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from tfmfs.paths import RESULTS, RUNS

OUT = RESULTS / "part2" / "cls_probe"
SETTING = ["kind", "dataset", "p", "n", "task", "signal", "pair"]
CONDITIONS = {
    "b0": ("b0", None),
    "plain_ctx": ("plain", "ctx"),
    "plain_qry": ("plain", "qry"),
    "cond_ctx": ("cond", "ctx"),
    "cond_qry": ("cond", "qry"),
    "qonly_qry": ("qonly", "qry"),
}


def read(runs: Path) -> list[dict]:
    out = []
    for path in sorted(runs.glob("*.json")):
        r = json.loads(path.read_text())
        if r.get("status") == "ok":
            out.append(r)
    return out


FREE = ("probe", "retain", "steer", "steer_other")  # E2: scores from the atlas, no extra passes


def free_scores(r: dict, cond: str) -> dict[str, float] | None:
    pr = r.get("probes", {})
    ret = pr.get("retention", {})
    feats = r["features"]
    if cond == "probe":
        return r.get("scores", {}).get("qonly", {}).get("probe") or None
    if "own" not in ret:
        return None
    own = ret["own"]
    if cond == "retain":
        return {f: own.get(f, 0.0) for f in feats}
    alt = ret.get("perm" if cond == "steer" else "other")
    return None if alt is None else {f: own.get(f, 0.0) - alt.get(f, 0.0) for f in feats}


def scores_of(r: dict, cond: str) -> dict[str, float] | None:
    if cond in FREE:
        return free_scores(r, cond)
    mode, rows = CONDITIONS[cond]
    if mode == "b0":
        return r["b0"]["scores"]
    s = r.get("scores", {}).get(mode)
    return s[rows] if s else None


def ranks(scores: dict[str, float]) -> dict[str, int]:
    order = sorted(scores, key=lambda k: (-scores[k], k))
    return {f: i + 1 for i, f in enumerate(order)}


def metrics(scores: dict[str, float], truth: list[str], decoys: list[str], k: int = 8) -> dict:
    feats = list(scores)
    rk = ranks(scores)
    top = {f for f in feats if rk[f] <= k}
    lab = np.array([f in set(truth) for f in feats])
    pair = [t for t, role in zip(truth, ["l", "l", "l", "s", "q", "t", "i", "i"]) if role == "i"]
    return {
        "recall8": len(top & set(truth)) / k,
        "auprc": float(average_precision_score(lab, [scores[f] for f in feats])),
        "pair_rank": float(np.mean([rk[f] for f in pair])),
        "decoy_share8": len(top & set(decoys)) / k,
    }


def job_key(j: dict) -> dict:
    return {**{k: j.get(k) for k in SETTING}, "rep": j["rep"], "target": j["target"]}


def per_job(runs: list[dict]) -> pd.DataFrame:
    rows = []
    for r in runs:
        for cond in [*CONDITIONS, *FREE]:
            s = scores_of(r, cond)
            if s is None:
                continue
            m = metrics(s, r["truth"], r["decoys"])
            other = metrics(s, r["truth_other"], [])
            rows.append({**job_key(r["job"]), "condition": cond, **m, "recall8_other": other["recall8"],
                         "chance_recall8": 8 / len(s)})
    return pd.DataFrame(rows)


def difficulty(pj: pd.DataFrame) -> pd.DataFrame:
    g = pj.groupby(SETTING + ["condition"], dropna=False)
    d = g.agg(tables=("recall8", "size"), recall8=("recall8", "mean"), recall8_sd=("recall8", "std"),
              auprc=("auprc", "mean"), pair_rank=("pair_rank", "mean"), decoy_share8=("decoy_share8", "mean"),
              chance=("chance_recall8", "mean")).reset_index()
    d["stuck"] = np.where(d["recall8"] >= 0.95, "ceiling", np.where(d["recall8"] <= d["chance"] + 0.05, "floor", ""))
    return d


def a1(runs: list[dict]) -> pd.DataFrame:
    """Paired a/b tables: the share of the score of target a's relevant features lost when y follows target b."""
    by = defaultdict(dict)
    for r in runs:
        key = tuple(job_key(r["job"])[k] for k in SETTING + ["rep"])
        by[key][r["job"]["target"]] = r
    rows = []
    for key, pair in by.items():
        if set(pair) != {"a", "b"}:
            continue
        ra, rb = pair["a"], pair["b"]
        for cond in CONDITIONS:
            sa, sb = scores_of(ra, cond), scores_of(rb, cond)
            if sa is None or sb is None:
                continue
            for name, r_own, s_own, s_swap in (("a", ra, sa, sb), ("b", rb, sb, sa)):
                rel = [f for f in r_own["truth"] if f in s_own]
                loss = np.mean([(s_own[f] - s_swap[f]) / s_own[f] for f in rel if s_own[f] > 0])
                rows.append({**dict(zip(SETTING + ["rep"], key)), "target": name, "condition": cond,
                             "label_share": float(loss)})
    return pd.DataFrame(rows)


def a3(runs: list[dict]) -> pd.DataFrame:
    rows = []
    for r in runs:
        roles = r["meta"].get("roles", {})
        kinds = r.get("kinds", {})
        for cond in CONDITIONS:
            s = scores_of(r, cond)
            if s is None:
                continue
            rk = ranks(s)
            p = len(s)
            for f in s:
                if f in roles:
                    t = roles[f]
                elif f in set(r["decoys"]):
                    t = "decoy"
                elif kinds.get(f) in ("highcard50", "highcard200", "heavy_tail", "bimodal", "missing40", "copy"):
                    t = kinds[f]
                else:
                    t = "noise"
                rows.append({**job_key(r["job"]), "condition": cond, "type": t, "pct_rank": 1 - (rk[f] - 1) / (p - 1)})
    df = pd.DataFrame(rows)
    g = df.groupby(["kind", "task", "signal", "condition", "type"], dropna=False)["pct_rank"].mean()
    return g.unstack("type").reset_index()


def a4(runs: list[dict]) -> pd.DataFrame:
    rows = []
    for r in runs:
        pr = r["probes"]
        truth, other = set(r["truth"]), set(r["truth_other"])
        xc, xr = pr["x_cls"], pr["x_rest"]
        rel = [f for f in xc if f in truth]
        noise = [f for f in xc if f not in truth and f not in set(r["decoys"]) and f not in other]
        row = {**job_key(r["job"]), "y_cls": pr["y_cls"], "y_raw": pr["y_raw"], "y_rp": pr["y_rp"],
               "y_cls_context_leaky": pr["y_cls_context_leaky"],
               "x_cls_relevant": np.mean([xc[f] for f in rel]), "x_rest_relevant": np.mean([xr[f] for f in rel]),
               "x_cls_noise": np.mean([xc[f] for f in noise]), "x_rest_noise": np.mean([xr[f] for f in noise])}
        for i, v in enumerate(pr["y_layer"]):
            row[f"y_layer{i}"] = v
        rows.append(row)
    df = pd.DataFrame(rows)
    return df.groupby(SETTING, dropna=False).mean(numeric_only=True).reset_index()


def a5(runs: list[dict]) -> pd.DataFrame:
    rows = []
    for r in runs:
        res = r["scores"]["plain"]
        feats = list(res["ctx"])
        lab = np.array([f in set(r["truth"]) for f in feats])
        row = job_key(r["job"])
        for rows_ in ("ctx", "qry"):
            for t in range(4):
                row[f"{rows_}_token{t}"] = average_precision_score(lab, [res[f"{rows_}_tok"][f][t] for f in feats])
            for layer in range(len(res[f"{rows_}_layer"][feats[0]])):
                vals = [res[f"{rows_}_layer"][f][layer] for f in feats]
                row[f"{rows_}_layer{layer}"] = average_precision_score(lab, vals)
        rows.append(row)
    df = pd.DataFrame(rows)
    return df.groupby(["kind", "task", "signal"], dropna=False).mean(numeric_only=True).reset_index()


def feature_type(r: dict, f: str) -> str:
    roles, kinds = r["meta"].get("roles", {}), r.get("kinds", {})
    if f in roles:
        return roles[f]
    if f in set(r["truth_other"]):
        return "relevant_other"
    if f in set(r["decoys"]):
        return "decoy"
    if kinds.get(f) in ("highcard50", "highcard200", "heavy_tail", "bimodal", "missing40", "copy"):
        return kinds[f]
    return "noise"


def e1(runs: list[dict]) -> dict[str, pd.DataFrame]:
    """The CLS atlas: probe targets, layers, CKA and retention per labelling."""
    tg, lay, cka, ret = [], [], [], []
    for r in runs:
        pr = r["probes"]
        if "targets" not in pr:
            continue
        key = job_key(r["job"])
        for lab, d in pr["targets"].items():
            tg += [{**key, "source": f"cls_{lab}", "target_var": t, "quality": v} for t, v in d.items()]
        for src in ("raw", "rp"):
            tg += [{**key, "source": src, "target_var": t, "quality": v} for t, v in pr[src].items()]
        for lab, d in pr["layers"].items():
            for t, vals in d.items():
                lay += [{**key, "labelling": lab, "target_var": t, "layer": i, "quality": v}
                        for i, v in enumerate(vals)]
        for lab, vals in pr["cka"].items():
            cka += [{**key, "labelling": lab, "layer": i if i < len(vals) - 1 else "cls", "cka": v}
                    for i, v in enumerate(vals)]
        for lab, d in pr["retention"].items():
            ret += [{**key, "labelling": lab, "type": feature_type(r, f), "r2": v} for f, v in d.items()]
    by = ["kind", "task", "signal", "n"]
    tg = pd.DataFrame(tg).groupby(by + ["target_var", "source"], dropna=False)["quality"].mean().unstack("source")
    lay = pd.DataFrame(lay).groupby(by + ["labelling", "target_var", "layer"], dropna=False)["quality"].mean()
    lay = lay.unstack("layer")
    cka = pd.DataFrame(cka).groupby(by + ["labelling", "layer"], dropna=False)["cka"].mean().unstack("layer")
    ret = pd.DataFrame(ret).groupby(by + ["labelling", "type"], dropna=False)["r2"].mean().unstack("type")
    return {"e1_atlas": tg.reset_index(), "e1_layers": lay.reset_index(), "e1_cka": cka.reset_index(),
            "e1_retention": ret.reset_index()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, default=RUNS / "cls_probe")
    args = parser.parse_args()
    runs = read(args.runs)
    if not runs:
        raise SystemExit(f"no ok results in {args.runs}")
    OUT.mkdir(parents=True, exist_ok=True)
    pj = per_job(runs)
    pj.to_csv(OUT / "per_table.csv", index=False)
    d = difficulty(pj)
    d.to_csv(OUT / "difficulty.csv", index=False)
    a1(runs).to_csv(OUT / "a1_target_swap.csv", index=False)
    a3(runs).to_csv(OUT / "a3_feature_types.csv", index=False)
    a4(runs).to_csv(OUT / "a4_probes.csv", index=False)
    a5(runs).to_csv(OUT / "a5_tokens_layers.csv", index=False)
    for name, df in e1(runs).items():
        df.to_csv(OUT / f"{name}.csv", index=False)
    sec = pd.DataFrame([{"seconds_per_pass": r["seconds_per_pass"], "wall": r["wall_seconds"], **job_key(r["job"])}
                        for r in runs])
    sec.to_csv(OUT / "timing.csv", index=False)
    pd.set_option("display.width", 200)
    print(f"{len(runs)} tables")
    piv = d.pivot_table(index=["kind", "p", "n", "task", "signal", "pair"], columns="condition", values="recall8")
    print(piv.round(2).to_string())
    print("stuck cells:", d["stuck"].value_counts().to_dict())


if __name__ == "__main__":
    main()
