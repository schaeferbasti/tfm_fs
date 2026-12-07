"""Job definitions and executors of the cluster experiments.

| Experiment | What it is | Pre-registration | Name before 2026-12-07 |
|---|---|---|---|
| ``seed_stability`` | part 0, check 1a: seed-only vs bootstrap stability, 15 real datasets | — | ``seed`` |
| ``width_sweep`` | part 1, step 1: synthetic p x n sweep | 2a | ``s2a`` |
| ``width_downstream`` | test errors of models trained on the ``width_sweep`` selections | 2a | ``d2a`` |
| ``noise_validity`` | part 1, step 1: added noise columns of several shapes, synthetic | 2b | ``s2b`` |
| ``noise_validity_real`` | the same on real datasets | 2b | ``r2b`` |
| ``cls_probe`` | part 2, Kumo CLS study: what the CLS encodes, and scores read from it | — | ``kp`` (never run) |

The protocol of 2a and 2b is ``part1_prior/step1_preregistration.md``. Renaming changed no data: the synthetic
tables are seeded by the literal strings "2a" / "2b", and result file names (``job_id``) leave out the experiment.

A job is a flat dict (one line of a ``jobs_<exp>.jsonl``). ``execute(job)`` returns a JSON-serialisable result
that ``tfmfs.cluster.runner`` writes to ``<out>/<exp>/<job id>.json``. Results hold the full score vector, so the
top-k for every budget is derived later (``fs.topk``), exactly as the selector would have chosen it.

Experiments:

* ``seed_stability`` (1a): CD-PFN / GAMformer on real datasets. Conditions: ``seed`` (original data, column order of
  rng(42), random_state 0..24), ``boot`` (stability benchmark bootstrap r with rng(42 + r), random_state 0..4;
  random_state 0 reproduces the published stability run), ``det`` (bootstrap r with the deterministic variant).
* ``width_sweep``: scores per (p, n, task, replicate, method).
* ``width_downstream``: downstream errors of the 2a selections, per (p, n, task, replicate); needs the
  ``width_sweep`` results.
* ``noise_validity``: per (p_orig, task, replicate, noise, shape, draw, method).
* ``noise_validity_real``: per (dataset, noise, shape, draw, method), data path as the validity benchmark.

Extension (``EXT_METHODS``: PACE-SIS / -DC / -HSIC, Kumo-CLS-Markus; added after the pre-registration, run
2026-12-03 to 12-06, see deviation 8 in ``part1_prior/README.md``): the same designs for the new methods only, in
separate frozen job lists ``jobs_<exp>_ext.jsonl`` (the pre-registered lists are unchanged). Results go to the same
``<out>/<exp>/`` directories; the file names include the method, so nothing collides. ``seed_stability`` has no
``det`` condition for them; ``width_downstream`` jobs with ``methods = "ext"`` evaluate only the new methods'
selections (the oracle and base methods are in the original ``width_downstream`` results).

Not pre-registered, built after the frozen lists (``NEW_BUILDERS``):

* ``cls_probe``: first experiments of the Kumo CLS study (part 2; ``part2_symmetry/README.md``). Per probe table
  (``tfmfs.synthetic.probe``: synthetic or semi-synthetic, target a or b, signal level, pair weight; n labelled
  context rows plus 2,000 extra query rows): the published Kumo CLS (B0, on the context rows), the controlled
  scores of ``tfmfs.selectors.kumo_cls`` (context vs query rows; plain, conditional and query-only shuffles; per
  token and layer), the CLS atlas (context labelled with the true, the other target's and permuted labels; probes
  of y, f, its components and every x_j) and the free scores (probe score, retention, steering). Needs a GPU.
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
EXT_METHODS = ["PACE-SIS", "PACE-DC", "PACE-HSIC", "Kumo-CLS-Markus"]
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
    if method.startswith("PACE"):
        return 10 + 2e-6 * min(n, 2000) * p  # one TabICL-encoder pass per feature on <= 2000 rows (uncalibrated)
    if exp == "cls_probe":  # B0: p + 1 passes on the n context rows; 3p + 3 passes on n + n_query rows; probes
        p_, rows = job.get("p", 100), min(n, 4000) + job.get("n_query", 0)  # (uncalibrated)
        return 30 + (p_ + 1) * (0.05 + 3e-5 * min(n, 4000)) + (3 * p_ + 3) * (0.05 + 3e-5 * rows) + 0.5 * p_
    if method == "Kumo-CLS-Markus":
        return 30 + 1e-7 * min(n, 4096) * (p + 1) * min(p, 240)  # one encoder pass per feature (uncalibrated)
    if method in ("Lasso", "ElasticNet"):
        return 5 + 7e-5 * n * p  # published fit times: qsar_oral_toxicity, homesite, aps_failure
    if exp == "width_downstream":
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


def task_ids_from_lists(exp: str) -> dict[str, str]:
    """Task ids of the datasets, read from a frozen job list (on the cluster the local stability CSVs are missing)."""
    from tfmfs.cluster.runner import read_jobs

    return {j["dataset"]: j["task_id"] for j in read_jobs(exp)}


def jobs_seed_stability() -> list[dict]:
    mf = pd.read_csv(METAFEATURES).set_index("dataset")
    ids = task_ids(SEED_DATASETS)
    jobs = []
    for d in SEED_DATASETS:
        n, p = int(mf.loc[d, "n_train"] * 1.5), int(mf.loc[d, "p"])  # full data ~ 1.5 x the training split
        base = {"exp": "seed_stability", "dataset": d, "task_id": ids[d], "n": n, "p": p}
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


def jobs_width_sweep() -> list[dict]:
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
                        jobs.append({"exp": "width_sweep", "p": p, "n": n, "task": task, "rep": rep, "method": m})
    return jobs


def jobs_width_downstream() -> list[dict]:
    return [
        {"exp": "width_downstream", "p": p, "n": n, "task": t, "rep": r}
        for p in P_GRID
        for n in N_GRID
        for t in TASKS
        for r in range(REPS)
    ]


def jobs_noise_validity() -> list[dict]:
    return [
        {
            "exp": "noise_validity",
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


def jobs_noise_validity_real() -> list[dict]:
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
                                "exp": "noise_validity_real",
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


BUILDERS = {
    "seed_stability": jobs_seed_stability,
    "width_sweep": jobs_width_sweep,
    "width_downstream": jobs_width_downstream,
    "noise_validity": jobs_noise_validity,
    "noise_validity_real": jobs_noise_validity_real,
}


def _swap_methods(base_jobs: list[dict], methods: list[str], anchor: str) -> list[dict]:
    """The jobs of ``anchor`` with the method replaced by each of ``methods`` (same design, new methods)."""
    return [{**j, "method": m} for j in base_jobs if j["method"] == anchor for m in methods]


def jobs_seed_stability_ext() -> list[dict]:
    mf = pd.read_csv(METAFEATURES).set_index("dataset")
    ids = task_ids_from_lists("seed_stability")
    jobs = []
    for d in SEED_DATASETS:
        n, p = int(mf.loc[d, "n_train"] * 1.5), int(mf.loc[d, "p"])
        base = {"exp": "seed_stability", "dataset": d, "task_id": ids[d], "n": n, "p": p}
        for m in EXT_METHODS:
            for s in range(25):
                jobs.append({**base, "method": m, "condition": "seed", "r": None, "seed": s})
            for r in range(10):
                for s in range(5):
                    jobs.append({**base, "method": m, "condition": "boot", "r": r, "seed": s})
    return jobs


def jobs_width_sweep_ext() -> list[dict]:
    return _swap_methods(jobs_width_sweep(), EXT_METHODS, "LGBMGain")


def jobs_width_downstream_ext() -> list[dict]:
    return [{**j, "methods": "ext"} for j in jobs_width_downstream()]


def jobs_noise_validity_ext() -> list[dict]:
    return _swap_methods(jobs_noise_validity(), EXT_METHODS, "LGBMGain")


def jobs_noise_validity_real_ext() -> list[dict]:
    ids = task_ids_from_lists("noise_validity_real")
    mf = pd.read_csv(METAFEATURES).set_index("dataset")
    jobs = []
    for d in REAL_2B_DATASETS:
        n, p = int(mf.loc[d, "n_train"] * 1.5), int(mf.loc[d, "p"])
        for nz in (0.5, 1.0):
            for sh in SHAPES:
                for dr in range(2):
                    for m in EXT_METHODS:
                        jobs.append(
                            {
                                "exp": "noise_validity_real",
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


#: cls_probe: the Kumo CLS study's first experiments. Synthetic grid (p, n, task, signal, rep, target) plus a
#: stronger product pair; and semi-synthetic tables on 3 real datasets of the noise_validity_real list (task ids
#: from the frozen list). n = context rows; every table also gets CLS_PROBE_QUERY extra query rows.
CLS_PROBE_P = [80, 200]  # 80: inside Kumo's pretraining range (<= 100 columns) with room for the 9 distinctive columns
CLS_PROBE_N = [200, 1000, 4000]
CLS_PROBE_SIGNALS = ["strong", "medium", "weak", "very_weak"]
CLS_PROBE_SEMI = {"qsar_biodeg": 41, "polish_companies_bankruptcy": 64, "superconductivity": 82}  # dataset: p
CLS_PROBE_QUERY = 2000  # semi-synthetic: at most half the dataset's rows (qsar_biodeg: 527 query, 527 context)


def jobs_cls_probe() -> list[dict]:
    jobs = []
    for p in CLS_PROBE_P:
        for n in CLS_PROBE_N:
            for task in TASKS:
                for sig in CLS_PROBE_SIGNALS:
                    for rep in range(2):
                        for tgt in ("a", "b"):
                            jobs.append({"exp": "cls_probe", "kind": "synthetic", "p": p, "n": n,
                                         "n_query": CLS_PROBE_QUERY, "task": task, "signal": sig, "pair": 1.0,
                                         "rep": rep, "target": tgt})
    for n in (1000, 4000):
        for task in TASKS:
            for rep in range(2):
                for tgt in ("a", "b"):
                    jobs.append({"exp": "cls_probe", "kind": "synthetic", "p": 80, "n": n,
                                 "n_query": CLS_PROBE_QUERY, "task": task, "signal": "medium", "pair": 2.0,
                                 "rep": rep, "target": tgt})
    ids = task_ids_from_lists("noise_validity_real")
    for d, p in CLS_PROBE_SEMI.items():
        for task in TASKS:
            for sig in ("strong", "medium", "weak"):
                for rep in range(2):
                    for tgt in ("a", "b"):
                        jobs.append({"exp": "cls_probe", "kind": "semi", "dataset": d, "task_id": ids[d], "p": p,
                                     "n": 4000, "n_query": CLS_PROBE_QUERY, "task": task, "signal": sig,
                                     "pair": 1.0, "rep": rep, "target": tgt})
    return jobs


NEW_BUILDERS = {"cls_probe": jobs_cls_probe}


EXT_BUILDERS = {
    "seed_stability": jobs_seed_stability_ext,
    "width_sweep": jobs_width_sweep_ext,
    "width_downstream": jobs_width_downstream_ext,
    "noise_validity": jobs_noise_validity_ext,
    "noise_validity_real": jobs_noise_validity_real_ext,
}


def job_id(job: dict) -> str:
    """File name of a job's result: its identifying fields in sorted order (for real data, n and p are only cost
    estimates and are left out)."""
    skip = {"exp", "task_id"} | ({"n", "p"} if job["exp"] in ("seed_stability", "noise_validity_real") else set())
    return "__".join(f"{k}={job[k]}" for k in sorted(job) if k not in skip).replace("/", "_").replace(" ", "")


# ----------------------------------------------------------------------------------------------- data


@functools.lru_cache(maxsize=8)
def synthetic(p: int, n: int, task: str, rep: int, exp: str):
    return generate(p, n, task, dataset_seed(exp, p, n, task, rep))


# ----------------------------------------------------------------------------------------------- executors


def _run_seed_stability(job: dict) -> dict:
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
        "settings": fs.settings(job["method"], len(Xp), random_state=job["seed"]),
    }


def _run_width_sweep(job: dict) -> dict:
    data = synthetic(job["p"], job["n"], job["task"], job["rep"], "2a")
    res = fs.score(job["method"], data.X, data.y, data.problem_type, random_state=0)
    return {**res, "truth": data.truth, "decoys": data.decoys, "settings": fs.settings(job["method"], job["n"])}


def _run_width_downstream(job: dict, out_dir: Path) -> dict:
    """Downstream test errors of every method's top-k (k = s, 2s) on one 2a dataset; identical subsets are fitted
    once. LightGBM (default hyperparameters) at both k, TabICLv2 at k = s."""
    import lightgbm as lgb
    from sklearn.metrics import mean_squared_error, roc_auc_score

    data = synthetic(job["p"], job["n"], job["task"], job["rep"], "2a")
    sel_dir = out_dir / "width_sweep"
    sets: dict[str, dict[int, tuple[str, ...]]] = {}
    ext = job.get("methods") == "ext"
    for m in EXT_METHODS if ext else [*BASE_METHODS, "CD-PFN-full"]:
        sj = {**{k: job[k] for k in ("p", "n", "task", "rep")}, "exp": "width_sweep", "method": m}
        path = sel_dir / f"{job_id(sj)}.json"
        if not path.exists():
            continue
        r = json.loads(path.read_text())
        if r.get("status") != "ok":
            continue
        sets[m] = {k: tuple(sorted(fs.topk(r["scores"], k))) for k in (S, 2 * S)}
    if not ext:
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


def _run_noise_validity(job: dict) -> dict:
    data = synthetic(job["p_orig"], job["n"], job["task"], job["rep"], "2b")
    rng = np.random.default_rng(
        dataset_seed("2b-noise", job["p_orig"], job["task"], job["rep"], job["noise"], job["shape"], job["draw"])
    )
    Xa = add_shaped_noise(data.X, noise=job["noise"], shape=job["shape"], rng=rng)
    Xa = Xa[rng.permutation(Xa.columns)]
    res = fs.score(job["method"], Xa, data.y, data.problem_type, random_state=0)
    return {**res, "original_features": list(data.X.columns), "truth": data.truth}


def _run_noise_validity_real(job: dict) -> dict:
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


def _run_cls_probe(job: dict) -> dict:
    """One probe table: B0 (the published Kumo CLS, random_state 0) on the context rows, and the controlled scores
    and the atlas (context rows labelled, the extra query rows not)."""
    from tfmfs.selectors import kumo_cls as K
    from tfmfs.synthetic.probe import generate_probe, semi_synthetic

    knobs = {"signal": job["signal"], "pair": job["pair"], "n_query": job["n_query"]}
    other_target = "b" if job["target"] == "a" else "a"
    if job["kind"] == "synthetic":
        data, other = (generate_probe(job["p"], job["n"], job["task"], job["rep"], target=t, **knobs)
                       for t in (job["target"], other_target))
        source = "synthetic"
    else:
        X, y_real, _, source = load_task(job["task_id"], job["dataset"])
        X, _, _ = prepare_real(X, y_real, "Kumo-CLS-Markus")  # as the benchmark feeds Kumo CLS (AutoGluon)
        data, other = (semi_synthetic(X, job["dataset"], job["task"], job["rep"], max_rows=job["n"], target=t,
                                      **knobs) for t in (job["target"], other_target))
    n_c = data.meta["n_context"]
    b0 = fs.score("Kumo-CLS-Markus", data.X.iloc[:n_c], data.y.iloc[:n_c], data.problem_type, random_state=0)
    # atlas (2026-12-07): context labelled with the other target's y on the same X; probe targets: the noiseless
    # signal f of both targets, the other target's y, and the components of f
    targets = {"f": data.parts["f"], "f_other": other.parts["f"], "y_other": other.y.to_numpy(),
               **{f"part_{k}": v for k, v in data.parts.items() if k != "f"}}
    ctrl = K.shuffle_scores(data.X, data.y, data.problem_type, n_context=n_c, split_seed=job["rep"],
                            labellings={"other": other.y}, targets=targets)
    return {
        "status": b0["status"],
        "b0": b0,
        **ctrl,
        "truth": data.truth,
        "truth_other": data.truth_other,
        "decoys": data.decoys,
        "kinds": data.kinds,
        "meta": data.meta,
        "num_samples": n_c,  # context rows (what Kumo CLS sees); the query rows are ctrl["n_query"]
        "features": list(data.X.columns),
        "data_source": source,
    }


def execute(job: dict, out_dir: Path) -> dict:
    if job["exp"] == "seed_stability":
        return _run_seed_stability(job)
    if job["exp"] == "width_sweep":
        return _run_width_sweep(job)
    if job["exp"] == "width_downstream":
        return _run_width_downstream(job, out_dir)
    if job["exp"] == "noise_validity":
        return _run_noise_validity(job)
    if job["exp"] == "noise_validity_real":
        return _run_noise_validity_real(job)
    if job["exp"] == "cls_probe":
        return _run_cls_probe(job)
    raise ValueError(job["exp"])
