"""Part 0, step 2: interaction proxies that use no trees (robustness check 1c, part0_diagnosis/README.md).

The Step 1 proxy (GBDT with stumps vs full GBDT) shares LightGBM with the LGBMGain comparator. These proxies
measure how much of an additive (main-effects) model's error a model with interactions removes, without trees:

* ``gap_gam_pairs``: spline GAM -> the same GAM plus all pairwise products of its 20 most important features
  (a linear model on a fixed basis: no trees, no neural network);
* ``gap_gam_mlp``: spline GAM -> an sklearn MLP;
* ``gap_gam_tabicl``: spline GAM -> TabICLv2 (a tabular foundation model; on the 500 GAM-most-important
  features when p > 500).

Gap = (error_GAM - error_model) / error_GAM, on the same rows and folds as Step 1's proxy (split-0 training
rows, at most 5,000 of them with ``rng(0)``, 3-fold CV with seed 0), same error per task type (1 - AUC, log
loss, RMSE of the standardised target). The GAM's regularisation is chosen by inner CV.

    SELECTARENA_REPO=<SelectArena checkout> python part0_diagnosis/02_interaction_proxies.py [--jobs 4] [--no-tabicl]

Needs results/part0/tables/metafeatures.csv (from 01_weaknesses.py). Fits are cached per dataset.
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from tfmfs.paths import CACHE as _CACHE
from tfmfs.paths import RESULTS
from tfmfs.selectarena import metafeatures as M

TAB = RESULTS / "part0" / "tables"
CACHE = _CACHE / "selectarena" / "proxies"
OUT = TAB / "robustness" / "interaction_proxies.csv"
N_TOP_PAIRS = 20
MAX_TABICL_FEATURES = 500


def _rows(dataset: str):
    rng = np.random.default_rng(0)
    X, y, problem = M._load(dataset)
    problem = {"binary_classification": "binary", "multiclass_classification": "multiclass"}.get(problem, problem)
    if len(X) > 5000:  # the same subsample as Step 1's proxy (first draw of rng(0))
        idx = rng.choice(len(X), 5000, replace=False)
        X, y = X.iloc[idx].reset_index(drop=True), y.iloc[idx].reset_index(drop=True)
    Xe = M._encode(X)
    Xe = Xe.loc[:, Xe.nunique() > 1]
    if problem == "regression":
        yv = y.to_numpy(dtype=float)
        yv = (yv - yv.mean()) / (yv.std() or 1.0)
    else:
        yv = pd.Series(y).astype("category").cat.codes.to_numpy()
    return Xe, yv, problem


def _folds(Xe, yv, problem):
    from sklearn.model_selection import KFold, StratifiedKFold

    if problem == "regression":
        return list(KFold(3, shuffle=True, random_state=0).split(Xe))
    return list(StratifiedKFold(3, shuffle=True, random_state=0).split(Xe, yv))


def _error(problem, y_true, pred, classes=None) -> float:
    from sklearn.metrics import log_loss, mean_squared_error, roc_auc_score

    if problem == "regression":
        return float(np.sqrt(mean_squared_error(y_true, pred)))
    if problem == "binary":
        return float(1 - roc_auc_score(y_true, pred[:, 1]))
    return float(log_loss(y_true, pred, labels=classes))


def _prep(Xtr: pd.DataFrame, Xte: pd.DataFrame):
    med = Xtr.median()
    Xtr, Xte = Xtr.fillna(med).fillna(0.0), Xte.fillna(med).fillna(0.0)
    mu, sd = Xtr.mean(), Xtr.std().replace(0, 1.0)
    return ((Xtr - mu) / sd).to_numpy(), ((Xte - mu) / sd).to_numpy()


def _spline_basis(Atr: np.ndarray, Ate: np.ndarray):
    from sklearn.preprocessing import SplineTransformer

    st = SplineTransformer(n_knots=4, degree=3, knots="uniform", extrapolation="constant", include_bias=False)
    # clip test values into the training range so the spline basis stays bounded
    Ate = np.clip(Ate, Atr.min(axis=0), Atr.max(axis=0))
    Btr, Bte = st.fit_transform(Atr), st.transform(Ate)
    mu, sd = Btr.mean(0), Btr.std(0)
    sd[sd == 0] = 1.0
    return (Btr - mu) / sd, (Bte - mu) / sd, Btr.shape[1] // Atr.shape[1]


def _linear_fit_predict(problem, Btr, ytr, Bte):
    from sklearn.linear_model import LogisticRegressionCV, RidgeCV

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if problem == "regression":
            m = RidgeCV(alphas=np.logspace(-2, 4, 13)).fit(Btr, ytr)
            return m, m.predict(Bte)
        m = LogisticRegressionCV(Cs=np.logspace(-3, 1, 5), cv=3, max_iter=300, n_jobs=1).fit(Btr, ytr)
        return m, m.predict_proba(Bte)


def _feature_importance(model, n_feat: int, per: int) -> np.ndarray:
    coef = np.atleast_2d(model.coef_)
    return np.linalg.norm(coef.reshape(coef.shape[0], n_feat, per), axis=(0, 2))


def _mlp(problem, Atr, ytr, Ate):
    from sklearn.neural_network import MLPClassifier, MLPRegressor

    kw = dict(hidden_layer_sizes=(128, 64), alpha=1e-3, early_stopping=True, max_iter=300, random_state=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if problem == "regression":
            return MLPRegressor(**kw).fit(Atr, ytr).predict(Ate)
        m = MLPClassifier(**kw).fit(Atr, ytr)
        return m.predict_proba(Ate)


def _tabicl(problem, Atr, ytr, Ate, device):
    from tabicl import TabICLClassifier, TabICLRegressor

    kw = dict(n_estimators=4, random_state=0, device=device, allow_auto_download=True)
    if problem == "regression":
        return TabICLRegressor(**kw).fit(Atr, ytr).predict(Ate)
    return TabICLClassifier(**kw).fit(Atr, ytr).predict_proba(Ate)


def dataset_proxies(dataset: str, *, tabicl: bool = True, device: str = "cpu") -> dict:
    path = CACHE / f"{dataset}.json"
    cached = json.loads(path.read_text()) if path.exists() else {}
    if cached and (not tabicl or "err_tabicl" in cached):
        return cached
    t0 = time.monotonic()
    Xe, yv, problem = _rows(dataset)
    classes = np.unique(yv) if problem != "regression" else None
    errs: dict[str, list[float]] = {k: [] for k in ("gam", "gam_pairs", "mlp", *(["tabicl"] if tabicl else []))}
    if cached:  # only TabICL missing
        errs = {"tabicl": []}
    for tr, te in _folds(Xe, yv, problem):
        Atr, Ate = _prep(Xe.iloc[tr], Xe.iloc[te])
        Btr, Bte, per = _spline_basis(Atr, Ate)
        gam, pred = _linear_fit_predict(problem, Btr, yv[tr], Bte)
        imp = _feature_importance(gam, Atr.shape[1], per)
        order = np.argsort(-imp)
        if "gam" in errs:
            errs["gam"].append(_error(problem, yv[te], pred, classes))
            top = order[: min(N_TOP_PAIRS, Atr.shape[1])]
            i, j = np.triu_indices(len(top), 1)
            Ptr, Pte = Atr[:, top[i]] * Atr[:, top[j]], Ate[:, top[i]] * Ate[:, top[j]]
            mu, sd = Ptr.mean(0), Ptr.std(0)
            sd[sd == 0] = 1.0
            _, pred = _linear_fit_predict(
                problem, np.hstack([Btr, (Ptr - mu) / sd]), yv[tr], np.hstack([Bte, (Pte - mu) / sd])
            )
            errs["gam_pairs"].append(_error(problem, yv[te], pred, classes))
            errs["mlp"].append(_error(problem, yv[te], _mlp(problem, Atr, yv[tr], Ate), classes))
        if "tabicl" in errs:
            keep = order[: min(MAX_TABICL_FEATURES, Atr.shape[1])]
            try:
                pred = _tabicl(problem, Atr[:, keep], yv[tr], Ate[:, keep], device)
            except RuntimeError as e:  # out of GPU memory: the same fit on the CPU
                if "out of memory" not in str(e) or device == "cpu":
                    raise
                import torch

                torch.mps.empty_cache() if device == "mps" else None
                pred = _tabicl(problem, Atr[:, keep], yv[tr], Ate[:, keep], "cpu")
            errs["tabicl"].append(_error(problem, yv[te], pred, classes))
    out = dict(cached) or {"dataset": dataset, "problem_type": problem, "n_rows": len(Xe), "p_used": Xe.shape[1]}
    for k, v in errs.items():
        out[f"err_{k}"] = float(np.mean(v))
    for k in ("gam_pairs", "mlp", "tabicl"):
        if f"err_{k}" in out:
            g = out["err_gam"]
            out[f"gap_gam_{k.replace('gam_', '')}"] = (g - out[f"err_{k}"]) / g if g > 0 else 0.0
    out["tabicl_truncated"] = bool(out["p_used"] > MAX_TABICL_FEATURES)
    out[f"seconds{'_tabicl' if cached else ''}"] = time.monotonic() - t0
    CACHE.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out))
    return out


def main() -> None:
    from joblib import Parallel, delayed

    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--no-tabicl", action="store_true")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--datasets", nargs="*")
    args = parser.parse_args()
    mf = pd.read_csv(TAB / "metafeatures.csv")
    datasets = args.datasets or mf.sort_values("n_train")["dataset"].tolist()
    # GAM, GAM+pairs and MLP in parallel; TabICL afterwards one dataset at a time (it uses all cores / the GPU)
    Parallel(n_jobs=args.jobs, verbose=5)(delayed(dataset_proxies)(d, tabicl=False) for d in datasets)
    if not args.no_tabicl:
        for d in datasets:
            r = dataset_proxies(d, tabicl=True, device=args.device)
            print(d, {k: round(v, 3) for k, v in r.items() if k.startswith("gap")}, flush=True)
    rows = [json.loads((CACHE / f"{d}.json").read_text()) for d in datasets if (CACHE / f"{d}.json").exists()]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT, index=False)


if __name__ == "__main__":
    main()
