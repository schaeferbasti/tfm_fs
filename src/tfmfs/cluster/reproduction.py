"""Check that the cluster jobs reproduce the published SelectArena runs (run before any large submission).

* stability: ``seed_stability`` jobs with ``condition=boot, r=0, seed=0`` must give exactly the published stability
  selections of repeat 0 at every budget (CD-PFN, GAMformer);
* validity: ``noise_validity_real`` jobs with ``shape=gaussian, draw=0`` give the published validity at every budget
  (CD-PFN, LGBMGain, F-Test), reported as the number of budgets that match.

    python -m tfmfs.cluster check-reproduction --out $OUT \
        [--stability-csv <stability_cd_pfn.csv> <stability_gamformer.csv>] \
        [--validity-csv <validity_cd_pfn.csv> <validity_lgbm_gain.csv> <validity_F-Test.csv>]

Without CSV arguments, the result files of ``tfmfs.selectarena.results`` (under SELECTARENA_REPO) are used.
"""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path

import pandas as pd

from tfmfs.cluster import experiments as E
from tfmfs.cluster import runner as RJ
from tfmfs.paths import RUNS
from tfmfs.selectarena import results as load
from tfmfs.selectarena import selectors as fs

from selectarena.benchmark.fs_config import _get_budget_feature_count  # noqa: E402
from selectarena.evaluation.leaderboard import feature_names, method_label, task_dataset  # noqa: E402

STAB_DATASETS = ["credit_approval", "polish_companies_bankruptcy"]
VAL_DATASET = "qsar_biodeg"


def _raw_topk(result: dict, b: int) -> list[str]:
    k = _get_budget_feature_count(len(result["scores"]), b=5, idx=b)
    sel = fs.topk(result["scores"], k)
    src = result.get("sources") or {}
    return list(dict.fromkeys(s for x in sel for s in src.get(x, [x]))), k


def _published(paths: list[Path]) -> pd.DataFrame:
    frames = []
    for p in paths:
        cols = ["method", "data_foundry_task_id", "repeat", "mode_kwargs", "selected_features"]
        head = pd.read_csv(p, nrows=0).columns
        frames.append(pd.read_csv(p, usecols=[c for c in cols if c in head]))
    df = pd.concat(frames, ignore_index=True)
    df["label"] = df["method"].map(method_label)
    df["budget_index"] = df["method"].str.split("__").str[3].astype(int)
    df["dataset"] = df["data_foundry_task_id"].map(task_dataset)
    return df


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m tfmfs.cluster check-reproduction")
    parser.add_argument("--out", type=Path, default=RUNS)
    parser.add_argument("--stability-csv", nargs="*", type=Path)
    parser.add_argument("--validity-csv", nargs="*", type=Path)
    args = parser.parse_args(argv)
    RJ._apply_caches()
    stab_csv = args.stability_csv or [load.RAW_FILES[m]["stability"] for m in ("CD-PFN", "GAMformer")]
    val_csv = args.validity_csv or [load.RAW_FILES[m]["validity"] for m in ("CD-PFN", "LGBMGain", "F-Test")]
    ok = True

    pub = _published(stab_csv)
    pub = pub[pub["repeat"] == 0]
    for job in RJ.read_jobs("seed_stability"):
        if job["dataset"] in STAB_DATASETS and job["condition"] == "boot" and job["r"] == 0 and job["seed"] == 0:
            RJ.run_one(job, args.out)
            r = json.loads((args.out / "seed_stability" / f"{E.job_id(job)}.json").read_text())
            for b in range(5):
                ours, _ = _raw_topk(r, b)
                row = pub[
                    (pub["label"] == job["method"]) & (pub["dataset"] == job["dataset"]) & (pub["budget_index"] == b)
                ]
                theirs = feature_names(row["selected_features"].iloc[-1]) if len(row) else None
                same = theirs is not None and sorted(ours) == sorted(theirs)
                ok &= same
                print(
                    f"stability {job['method']:10s} {job['dataset']:30s} b={b} {'MATCH' if same else 'DIFF'}"
                    f"  source={r.get('data_source')}"
                )

    pub = _published(val_csv)
    pub["noise"] = pub["mode_kwargs"].map(lambda v: ast.literal_eval(v).get("noise"))
    for job in RJ.read_jobs("noise_validity_real"):
        if (
            job["dataset"] == VAL_DATASET
            and job["shape"] == "gaussian"
            and job["draw"] == 0
            and job["method"] in ("CD-PFN", "LGBMGain", "F-Test")
        ):
            RJ.run_one(job, args.out)
            r = json.loads((args.out / "noise_validity_real" / f"{E.job_id(job)}.json").read_text())
            orig = set(r["original_features"])
            n_match = 0
            for b in range(5):
                ours, k = _raw_topk(r, b)
                row = pub[
                    (pub["label"] == job["method"])
                    & (pub["dataset"] == VAL_DATASET)
                    & (pub["budget_index"] == b)
                    & (pub["noise"] == job["noise"])
                ]
                if not len(row):
                    continue
                theirs = feature_names(row["selected_features"].iloc[-1])
                n_match += sorted(ours) == sorted(theirs)
                v_ours = sum(f in orig for f in ours) / k
                v_theirs = sum(f in orig for f in theirs) / k
                print(
                    f"validity  {job['method']:10s} noise={job['noise']} b={b} ours={v_ours:.3f} published={v_theirs:.3f}"
                )
            print(
                f"validity  {job['method']:10s} noise={job['noise']}: {n_match}/5 budgets identical"
                f"  source={r.get('data_source')}"
            )
    print("STABILITY REPRODUCED" if ok else "STABILITY NOT REPRODUCED: report to the maintainer before running")

