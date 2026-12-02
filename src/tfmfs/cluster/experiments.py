"""Job definitions and executors of the cluster experiments.

* ``s2a``, ``d2a``, ``s2b``, ``r2b``: part 1, step 1 (p x n sweep with downstream errors, noise-shape validity);
  protocol in ``part1_prior/step1_preregistration.md``, where they are called 2a and 2b.
* ``seed``: robustness check 1a of the real-data diagnosis (seed-only vs bootstrap stability), which is also
  part 2, step 2 on real data (``part0_diagnosis/README.md``).

A job is a flat dict (one line of a ``jobs_<exp>.jsonl``). ``execute(job)`` returns a JSON-serialisable result
that ``tfmfs.cluster.runner`` writes to ``<out>/<exp>/<job id>.json``. Results hold the full score vector, so the
top-k for every budget is derived later (``fs.topk``), exactly as the selector would have chosen it.

Experiments:

* ``seed`` (1a): CD-PFN / GAMformer on real datasets. Conditions: ``seed`` (original data, column order of
  rng(42), random_state 0..24), ``boot`` (stability benchmark bootstrap r with rng(42 + r), random_state 0..4;
  random_state 0 reproduces the published stability run), ``det`` (bootstrap r with the deterministic variant).
* ``s2a``: synthetic p x n sweep, scores per (p, n, task, replicate, method).
* ``d2a``: downstream errors of the 2a selections, per (p, n, task, replicate); needs the ``s2a`` results.
* ``s2b``: synthetic noise shapes, per (p_orig, task, replicate, noise, shape, draw, method).
* ``r2b``: real-data noise shapes, per (dataset, noise, shape, draw, method), data path as the validity benchmark.
"""

from __future__ import annotations

import functools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from tfmfs.paths import RESULTS
from tfmfs.selectarena import selectors as fs
from tfmfs.selectarena.data import load_task, prepare_real
from tfmfs.synthetic.copula import S, dataset_seed, generate
from tfmfs.synthetic.noise import SHAPES, add_shaped_noise

#: dataset sizes of the real-data jobs come from the diagnosis' meta-features (only needed to rebuild the job lists)
METAFEATURES = RESULTS / "part0" / "tables" / "metafeatures.csv"

BASE_METHODS = ["CD-PFN", "GAMformer", "LGBMGain", "RFImportance", "MI", "F-Test", "Lasso", "ElasticNet"]
P_GRID = [64, 128, 256, 512, 768, 1024, 2048, 4096]
N_GRID = [60, 150, 300, 1000, 5000]
TASKS = ["binary", "regression"]
REPS = 10

SEED_DATASETS = [
    # n > 1,024, case-control
    "give_me_some_credit",
    "bank_marketing",
    "online_shoppers_purchasing_intention_dataset",
    "coil_2000_insurance_policies",
    "taiwanese_bankruptcy_prediction",
    "polish_companies_bankruptcy",
    "churn",
    # n > 1,024, no case-control (customer_satisfaction: rows subsampled)
    "heloc",
    "hr_analytics",
    "customer_satisfaction_in_airline",
    # n <= 1,024
    "credit_approval",
    "ionosphere",
    "qsar_biodeg",
    "anneal",
    "heart_disease_switzerland",
]
REAL_2B_DATASETS = [
    "naticusdroid_android_permissions_dataset",
    "coil_2000_insurance_policies",
    "audiology_diagnosis",
    "drug_induced_autoimmunity_prediction",
    "qsar_biodeg",
    "polish_companies_bankruptcy",
    "taiwanese_bankruptcy_prediction",
    "mic",
    "ancestry_study",
    "superconductivity",
]


# ----------------------------------------------------------------------------------------------- cost model


def _cdpfn_cost(n: int, p: int, full: bool = False) -> float:
    """Seconds per CD-PFN fit on an 8-CPU node (calibrated on the published fs times)."""
    from varselpfn.api import row_budget

    m = n if full else min(n, row_budget(p))
    return 5 + 1.6e-8 * (m * p * p + p * m * m)


def estimate(job: dict) -> float:
    exp, method = job["exp"], job.get("method", "")
    n, p = job.get("n", 1000), job.get("p", 100)
    if method.startswith("CD-PFN"):
        return _cdpfn_cost(n, p, full=method == "CD-PFN-full")
    if method in ("Lasso", "ElasticNet"):
        return 5 + 7e-5 * n * p  # published fit times: qsar_oral_toxicity, homesite, aps_failure
    if exp == "d2a":
        return 60
    return 5 + 2e-7 * n * p


# ----------------------------------------------------------------------------------------------- job lists


def task_ids(datasets: list[str]) -> dict[str, str]:
    """Data Foundry task ids of the datasets, read from the local stability results."""
    ids = {}
    from tfmfs.selectarena import results as load

    for path in [load.RAW_FILES["CD-PFN"]["stability"], load.RAW_FILES["LGBMGain"]["stability"]]:
        for chunk in pd.read_csv(path, usecols=["data_foundry_task_id"], chunksize=50_000):
            for t in chunk["data_foundry_task_id"].unique():
                ids.setdefault(t.split("|")[2].split("/")[0], t)
    missing = set(datasets) - set(ids)
    if missing:
        raise KeyError(f"no task id for {sorted(missing)}")
    return {d: ids[d] for d in datasets}


def jobs_seed() -> list[dict]:
    mf = pd.read_csv(METAFEATURES).set_index("dataset")
    ids = task_ids(SEED_DATASETS)
    jobs = []
    for d in SEED_DATASETS:
        n, p = int(mf.loc[d, "n_train"] * 1.5), int(mf.loc[d, "p"])  # full data ~ 1.5 x the training split
        base = {"exp": "seed", "dataset": d, "task_id": ids[d], "n": n, "p": p}
        for m in ("CD-PFN", "GAMformer"):
            for s in range(25):
                jobs.append({**base, "method": m, "condition": "seed", "r": None, "seed": s})
            for r in range(10):
                for s in range(5):
                    jobs.append({**base, "method": m, "condition": "boot", "r": r, "seed": s})
            det = "CD-PFN-full" if m == "CD-PFN" else "GAMformer-allrows"
            if (m == "CD-PFN" and n <= 10_000) or (m == "GAMformer" and n <= 8192):
                for r in range(10):
                    jobs.append({**base, "method": det, "condition": "det", "r": r, "seed": 0})
    return jobs


def jobs_s2a() -> list[dict]:
    from varselpfn.api import row_budget

    jobs = []
    for p in P_GRID:
        for n in N_GRID:
            methods = list(BASE_METHODS)
            if n > row_budget(p):
                methods.append("CD-PFN-full")
            for task in TASKS:
                for rep in range(REPS):
                    for m in methods:
                        jobs.append({"exp": "s2a", "p": p, "n": n, "task": task, "rep": rep, "method": m})
    return jobs


def jobs_d2a() -> list[dict]:
    return [
        {"exp": "d2a", "p": p, "n": n, "task": t, "rep": r}
        for p in P_GRID
        for n in N_GRID
        for t in TASKS
        for r in range(REPS)
    ]


def jobs_s2b() -> list[dict]:
    return [
        {
            "exp": "s2b",
            "p_orig": po,
            "p": int(po * (1 + nz)),
            "n": 1000,
            "task": t,
            "rep": r,
            "noise": nz,
            "shape": sh,
            "draw": dr,
            "method": m,
        }
        for po in (128, 256)
        for t in TASKS
        for r in range(REPS)
        for nz in (0.5, 1.0)
        for sh in SHAPES
        for dr in range(3)
        for m in BASE_METHODS
    ]


def jobs_r2b() -> list[dict]:
    mf = pd.read_csv(METAFEATURES).set_index("dataset")
    ids = task_ids(REAL_2B_DATASETS)
    jobs = []
    for d in REAL_2B_DATASETS:
        n, p = int(mf.loc[d, "n_train"] * 1.5), int(mf.loc[d, "p"])
        assert p <= 256, d
        for nz in (0.5, 1.0):
            for sh in SHAPES:
                for dr in range(2):
                    for m in BASE_METHODS:
                        jobs.append(
                            {
                                "exp": "r2b",
                                "dataset": d,
                                "task_id": ids[d],
                                "n": n,
                                "p": int(p * (1 + nz)),
                                "noise": nz,
                                "shape": sh,
                                "draw": dr,
                                "method": m,
                            }
                        )
    return jobs


BUILDERS = {"seed": jobs_seed, "s2a": jobs_s2a, "d2a": jobs_d2a, "s2b": jobs_s2b, "r2b": jobs_r2b}


def job_id(job: dict) -> str:
    """File name of a job's result: its identifying fields in sorted order (for real data, n and p are only cost
    estimates and are left out)."""
    skip = {"exp", "task_id"} | ({"n", "p"} if job["exp"] in ("seed", "r2b") else set())
    return "__".join(f"{k}={job[k]}" for k in sorted(job) if k not in skip).replace("/", "_").replace(" ", "")


# ----------------------------------------------------------------------------------------------- data


@functools.lru_cache(maxsize=8)
def synthetic(p: int, n: int, task: str, rep: int, exp: str):
    return generate(p, n, task, dataset_seed(exp, p, n, task, rep))


# ----------------------------------------------------------------------------------------------- executors


def _run_seed(job: dict) -> dict:
    from selectarena.extra_benchmark.runner import _augment_dataset

    X, y, problem, source = load_task(job["task_id"], job["dataset"])
    if job["condition"] == "seed":
        rng = np.random.default_rng(42)
        Xa, ya = X[rng.permutation(X.columns)], y
    else:
        Xa, ya, _ = _augment_dataset(mode="stability", X=X, y=y, rng=np.random.default_rng(42 + job["r"]))
    Xp, yp, sources = prepare_real(Xa, ya, job["method"])
    res = fs.score(job["method"], Xp, yp, problem, random_state=job["seed"])
    return {
        **res,
        "problem_type": problem,
        "data_source": source,
        "num_samples": len(Xp),
        "original_features": list(Xa.columns),
        "sources": sources,
        "settings": fs.settings(job["method"], len(Xp)),
    }


def _run_s2a(job: dict) -> dict:
    data = synthetic(job["p"], job["n"], job["task"], job["rep"], "2a")
    res = fs.score(job["method"], data.X, data.y, data.problem_type, random_state=0)
    return {**res, "truth": data.truth, "decoys": data.decoys, "settings": fs.settings(job["method"], job["n"])}


def _run_d2a(job: dict, out_dir: Path) -> dict:
    """Downstream test errors of every method's top-k (k = s, 2s) on one 2a dataset; identical subsets are fitted
    once. LightGBM (default hyperparameters) at both k, TabICLv2 at k = s."""
    import lightgbm as lgb
    from sklearn.metrics import mean_squared_error, roc_auc_score

    data = synthetic(job["p"], job["n"], job["task"], job["rep"], "2a")
    sel_dir = out_dir / "s2a"
    sets: dict[str, dict[int, tuple[str, ...]]] = {}
    for m in [*BASE_METHODS, "CD-PFN-full"]:
        sj = {**{k: job[k] for k in ("p", "n", "task", "rep")}, "exp": "s2a", "method": m}
        path = sel_dir / f"{job_id(sj)}.json"
        if not path.exists():
            continue
        r = json.loads(path.read_text())
        if r.get("status") != "ok":
            continue
        sets[m] = {k: tuple(sorted(fs.topk(r["scores"], k))) for k in (S, 2 * S)}
    sets["oracle"] = {S: tuple(sorted(data.truth))}

    def err(pred) -> float:
        if data.problem_type == "binary":
            return float(1 - roc_auc_score(data.y_test, pred))
        return float(np.sqrt(mean_squared_error(data.y_test, pred)))

    cache: dict[tuple, float] = {}

    def fit(model: str, cols: tuple[str, ...]) -> float:
        key = (model, cols)
        if key in cache:
            return cache[key]
        Xtr, Xte = data.X[list(cols)], data.X_test[list(cols)]
        if model == "lightgbm":
            kw = {"verbose": -1, "n_jobs": 8, "random_state": 0}
            if data.problem_type == "binary":
                pred = lgb.LGBMClassifier(**kw).fit(Xtr, data.y).predict_proba(Xte)[:, 1]
            else:
                pred = lgb.LGBMRegressor(**kw).fit(Xtr, data.y).predict(Xte)
        else:
            from tabicl import TabICLClassifier, TabICLRegressor

            kw = {"n_estimators": 4, "random_state": 0, "device": "cpu"}
            if data.problem_type == "binary":
                pred = TabICLClassifier(**kw).fit(Xtr, data.y).predict_proba(Xte)[:, 1]
            else:
                pred = TabICLRegressor(**kw).fit(Xtr, data.y).predict(Xte)
        cache[key] = err(pred)
        return cache[key]

    rows = []
    for m, by_k in sets.items():
        for k, cols in by_k.items():
            rows.append({"method": m, "k": k, "model": "lightgbm", "error": fit("lightgbm", cols)})
            if k == S:
                rows.append({"method": m, "k": k, "model": "tabicl_v2", "error": fit("tabicl", cols)})
    return {"status": "ok", "rows": rows, "n_fits": len(cache)}


def _run_s2b(job: dict) -> dict:
    data = synthetic(job["p_orig"], job["n"], job["task"], job["rep"], "2b")
    rng = np.random.default_rng(
        dataset_seed("2b-noise", job["p_orig"], job["task"], job["rep"], job["noise"], job["shape"], job["draw"])
    )
    Xa = add_shaped_noise(data.X, noise=job["noise"], shape=job["shape"], rng=rng)
    Xa = Xa[rng.permutation(Xa.columns)]
    res = fs.score(job["method"], Xa, data.y, data.problem_type, random_state=0)
    return {**res, "original_features": list(data.X.columns), "truth": data.truth}


def _run_r2b(job: dict) -> dict:
    X, y, problem, source = load_task(job["task_id"], job["dataset"])
    rng = np.random.default_rng(42 + job["draw"])  # draw 0, gaussian = the published validity run
    Xa = add_shaped_noise(X, noise=job["noise"], shape=job["shape"], rng=rng)
    Xa = Xa[rng.permutation(Xa.columns)]
    Xp, yp, sources = prepare_real(Xa, y, job["method"])
    res = fs.score(job["method"], Xp, yp, problem, random_state=0)
    return {
        **res,
        "problem_type": problem,
        "data_source": source,
        "original_features": list(X.columns),
        "augmented_features": list(Xa.columns),
        "sources": sources,
    }


def execute(job: dict, out_dir: Path) -> dict:
    if job["exp"] == "seed":
        return _run_seed(job)
    if job["exp"] == "s2a":
        return _run_s2a(job)
    if job["exp"] == "d2a":
        return _run_d2a(job, out_dir)
    if job["exp"] == "s2b":
        return _run_s2b(job)
    if job["exp"] == "r2b":
        return _run_r2b(job)
    raise ValueError(job["exp"])
