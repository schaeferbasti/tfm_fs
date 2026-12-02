"""Dataset meta-features for the 71 SelectArena datasets, from the local Data Foundry containers.

Computed on the training rows of split 0 (repeat 0, fold 0), the data a selector sees on that split.
The interaction proxy is the only part that fits models: a 3-fold CV of LightGBM with stumps (an additive
model, like a GAM) against default LightGBM, on at most 5,000 training rows. It is a meta-feature, not a
benchmark run: no feature selector is involved.
"""

from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd
from tfmfs.selectarena.results import CACHE, DATA_CACHE, _cached

#: CD-PFN's training range and wrapper constants (varselpfn 0.2.0 ``api.py``).
CDPFN_MAX_P = 512
CDPFN_TRAIN_ROWS = 1024
CDPFN_MINORITY = 0.2
#: GAMformer's context constants (``methods/gamformer.py``) and checkpoint prior (``config["prior"]``).
GAM_MAX_CONTEXT, GAM_MIN_CONTEXT, GAM_MAX_CELLS = 2048, 512, 2**20
GAM_PRIOR_FEATURES, GAM_PRIOR_ROWS, GAM_MAX_CLASSES = 10, 500, 10


def _container(dataset: str):
    """The dataset's container folder in the local Data Foundry cache; a container missing there (or
    incomplete) is downloaded from the suite's Hugging Face repo at the pinned revision into ``results/cache/selectarena/hf``."""
    for base in (DATA_CACHE, CACHE / "hf"):
        folders = [p for p in (base / dataset).glob("*") if (p / "dataset.parquet").exists()]
        if folders and (folders[0] / "task_metadata.predictive-ml-task-mold-v1.json").exists():
            return folders[0]
    from huggingface_hub import snapshot_download

    from selectarena.datasets import HF_REPO_ID, HF_REVISION

    snapshot_download(
        HF_REPO_ID,
        repo_type="dataset",
        revision=HF_REVISION,
        allow_patterns=[f"{dataset}/*"],
        local_dir=CACHE / "hf",
    )
    (folder,) = [p for p in (CACHE / "hf" / dataset).glob("*") if (p / "dataset.parquet").exists()]
    return folder


def _load(dataset: str) -> tuple[pd.DataFrame, pd.Series, str]:
    folder = _container(dataset)
    task = json.loads((folder / "task_metadata.predictive-ml-task-mold-v1.json").read_text())
    splits = json.loads((folder / "experiment_metadata.predictive-ml-splits-mold-v1.json").read_text())["splits"]
    df = pd.read_parquet(folder / "dataset.parquet")
    train_idx = splits["0"]["0"][0]
    df = df.iloc[train_idx].reset_index(drop=True)
    target = task["target_column_name"]
    return df.drop(columns=[target]), df[target], task["problem_type"]


def _encode(X: pd.DataFrame) -> pd.DataFrame:
    out = X.copy()
    for c in out.columns:
        if not pd.api.types.is_numeric_dtype(out[c]) or pd.api.types.is_bool_dtype(out[c]):
            out[c] = out[c].astype("category").cat.codes.replace(-1, np.nan).astype(float)
    return out.astype(float)


def _interaction_proxy(X: pd.DataFrame, y: pd.Series, problem: str, rng: np.random.Generator) -> dict:
    """CV error of additive (stumps) vs. default LightGBM and of a linear model; relative error reductions."""
    import lightgbm as lgb
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.metrics import log_loss, mean_squared_error, roc_auc_score
    from sklearn.model_selection import KFold, StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    n = len(X)
    if n > 5000:
        idx = rng.choice(n, 5000, replace=False)
        X, y = X.iloc[idx].reset_index(drop=True), y.iloc[idx].reset_index(drop=True)
    Xe = _encode(X)
    if problem == "regression":
        yv = y.to_numpy(dtype=float)
        yv = (yv - yv.mean()) / (yv.std() or 1.0)
        folds = KFold(3, shuffle=True, random_state=0).split(Xe)
    else:
        yv = pd.Series(y).astype("category").cat.codes.to_numpy()
        folds = StratifiedKFold(3, shuffle=True, random_state=0).split(Xe, yv)
    errs = {"additive": [], "full": [], "linear": []}
    for tr, te in folds:
        for name in errs:
            if name == "linear":
                Xt = Xe.fillna(Xe.iloc[tr].median()).fillna(0.0)
                model = make_pipeline(
                    StandardScaler(),
                    Ridge(1.0) if problem == "regression" else LogisticRegression(C=1.0, max_iter=500),
                )
                data_tr, data_te = Xt.iloc[tr], Xt.iloc[te]
            else:
                params = {"n_estimators": 300, "learning_rate": 0.05, "verbose": -1, "n_jobs": 8}
                params["num_leaves"] = 2 if name == "additive" else 31
                model = lgb.LGBMRegressor(**params) if problem == "regression" else lgb.LGBMClassifier(**params)
                data_tr, data_te = Xe.iloc[tr], Xe.iloc[te]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model.fit(data_tr, yv[tr])
                if problem == "regression":
                    err = np.sqrt(mean_squared_error(yv[te], model.predict(data_te)))
                else:
                    proba = model.predict_proba(data_te)
                    if problem == "binary":
                        err = 1 - roc_auc_score(yv[te], proba[:, 1])
                    else:
                        err = log_loss(yv[te], proba, labels=model.classes_)
            errs[name].append(err)
    e = {k: float(np.mean(v)) for k, v in errs.items()}
    return {
        "err_additive_gbdt": e["additive"],
        "err_full_gbdt": e["full"],
        "err_linear": e["linear"],
        # share of the additive model's error removed by allowing interactions (> 0: interactions help)
        "interaction_gain": (e["additive"] - e["full"]) / e["additive"] if e["additive"] > 0 else 0.0,
        # share of the linear model's error removed by the default GBDT (nonlinearity + interactions)
        "nonlinearity_gain": (e["linear"] - e["full"]) / e["linear"] if e["linear"] > 0 else 0.0,
    }


def _redundancy(Xe: pd.DataFrame, rng: np.random.Generator) -> tuple[float, float]:
    """Mean |Spearman| over feature pairs and mean of each feature's max |Spearman| (<= 200 columns, 5k rows)."""
    Xs = Xe.loc[:, Xe.nunique() > 1]
    if Xs.shape[1] < 2:
        return np.nan, np.nan
    if Xs.shape[1] > 200:
        Xs = Xs.iloc[:, rng.choice(Xs.shape[1], 200, replace=False)]
    if len(Xs) > 5000:
        Xs = Xs.iloc[rng.choice(len(Xs), 5000, replace=False)]
    c = Xs.rank().corr().abs().to_numpy()
    np.fill_diagonal(c, np.nan)
    return float(np.nanmean(c)), float(np.nanmean(np.nanmax(c, axis=1)))


def dataset_metafeatures(dataset: str) -> dict:
    from varselpfn.api import row_budget

    rng = np.random.default_rng(0)
    X, y, problem = _load(dataset)
    problem = {"binary_classification": "binary", "multiclass_classification": "multiclass"}.get(problem, problem)
    n, p = X.shape
    cat = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c]) or pd.api.types.is_bool_dtype(X[c])]
    Xe = _encode(X)
    p_varying = int((Xe.nunique() > 1).sum())
    out = {
        "dataset": dataset,
        "problem_type": problem,
        "n_train": n,
        "p": p,
        "log10_n": np.log10(n),
        "log10_p": np.log10(p),
        "n_per_p": n / p,
        "cat_share": len(cat) / p,
        "missing_cell_share": float(X.isna().to_numpy().mean()),
        "missing_feature_share": float(X.isna().any().mean()),
    }
    if problem != "regression":
        counts = y.value_counts()
        out["n_classes"] = len(counts)
        out["minority_share"] = float(counts.min() / counts.sum())
    else:
        out["n_classes"] = np.nan
        out["minority_share"] = np.nan
    out["redundancy_mean_abs_rho"], out["redundancy_max_abs_rho"] = _redundancy(Xe, rng)
    out.update(_interaction_proxy(X, y, problem, rng))
    # What the wrappers do on this dataset
    budget = row_budget(p_varying)
    out["cdpfn_rows_used"] = min(n, budget)
    out["cdpfn_subsampled"] = n > budget
    out["cdpfn_case_control"] = problem == "binary" and out["minority_share"] < CDPFN_MINORITY
    n_context = min(GAM_MAX_CONTEXT, max(GAM_MIN_CONTEXT, GAM_MAX_CELLS // p))
    out["gam_context_rows"] = min(n, n_context)
    out["gam_chunks"] = int(np.ceil(p * out["gam_context_rows"] / GAM_MAX_CELLS))
    out["gam_class_merge"] = problem == "multiclass" and out["n_classes"] > GAM_MAX_CLASSES
    return out


def metafeatures(datasets: list[str]) -> pd.DataFrame:
    def build():
        rows = []
        for d in sorted(datasets):
            print(f"meta-features: {d}", flush=True)
            rows.append(dataset_metafeatures(d))
        return pd.DataFrame(rows)

    return _cached("metafeatures", build)
