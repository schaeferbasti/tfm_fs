"""Calling SelectArena's selectors: scores, top-k, and the documented variants.

Every method compared here is a scoring method, so one fit gives the scores, and the top-k for any k is what
``AbstractFeatureSelector.selected_features_from_feature_scores`` would return: ``sorted(scores,
key=scores.get, reverse=True)[:k]`` (stable: ties keep the column order of the input). ``topk`` repeats that
expression on the stored score dict, whose key order is the input's column order.

Variants (documented arguments only; the repository's selector code is not changed):

* ``CD-PFN-full``: ``varselpfn.CDPFN(max_rows=None, balance='off')``: no row subsampling and no case-control
  chunks, so the fit is deterministic. Otherwise identical to ``CDPFNFeatureSelector._fit_feature_scoring``.
* ``GAMformer-allrows``: the wrapper's ``max_context_samples`` raised to the number of rows (``max_context_cells``
  unchanged), so the GAM sees every row when rows x features <= 2^20; deterministic then.

Extension methods (PACE-SIS / PACE-DC / PACE-HSIC, Kumo-CLS-Markus; added after the pre-registration):

* PACE ignores ``random_state``; its only randomness is the row subsample for n > 2000, seeded by
  ``_outer_random_state`` (default 42, as in the published extra-benchmark runs). ``random_state = 0`` keeps that
  default; ``random_state >= 1`` is passed as ``_outer_random_state``, so the ``seed_stability`` experiment varies it.
* PACE and Kumo stop at the time limit themselves and fill the unscored features with the random fallback. A fit
  that reaches ``TIME_LIMIT`` is stored as ``status: timeout`` (partial scores kept as ``partial_scores``).
"""

from __future__ import annotations

import signal
import time
from contextlib import contextmanager, nullcontext

import numpy as np
import pandas as pd

import tfmfs.selectarena  # noqa: F401  (SELECTARENA_REPO on sys.path)
from selectarena.methods.registry import get_feature_selector_from_name

CLASS = {
    "CD-PFN": "CDPFNFeatureSelector",
    "CD-PFN-full": "CDPFNFeatureSelector",
    "GAMformer": "GAMformerFeatureSelector",
    "GAMformer-allrows": "GAMformerFeatureSelector",
    "LGBMGain": "LGBMGainFeatureSelector",
    "RFImportance": "RFImportanceFeatureSelector",
    "MI": "MIFeatureSelector",
    "F-Test": "FTestFeatureSelector",
    "Lasso": "LassoFeatureSelector",
    "ElasticNet": "ElasticNetFeatureSelector",
    "PACE-SIS": "PACESISFeatureSelector",
    "PACE-DC": "PACEDCFeatureSelector",
    "PACE-HSIC": "PACEHSICFeatureSelector",
    "Kumo-CLS-Markus": "KumoCLSMarkusFeatureSelector",
}
#: Methods that enforce the time limit themselves (SIGALRM inside the wrapper, or deadline checks), so no outer
#: alarm is set, and a fit that reaches the limit returns partial scores instead of raising.
SELF_LIMITED = ("GAMformer", "GAMformer-allrows", "PACE-SIS", "PACE-DC", "PACE-HSIC", "Kumo-CLS-Markus")
EVAL_METRIC = {"binary": "roc_auc", "multiclass": "log_loss", "regression": "rmse"}
TIME_LIMIT = 3600  # SelectArena's selector time limit (fs_time of the FSBench strings)


class Timeout(Exception):
    pass


@contextmanager
def wall_limit(seconds: int):
    def handler(signum, frame):
        raise Timeout(f"over {seconds} s")

    old = signal.signal(signal.SIGALRM, handler)
    signal.alarm(int(seconds))
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)


def _cdpfn_full_class():
    base = get_feature_selector_from_name(name="CDPFNFeatureSelector")

    class CDPFNFull(base):  # type: ignore[misc, valid-type]
        name = "CDPFNFullFeatureSelector"

        def _fit_feature_scoring(self, *, X: pd.DataFrame, y: pd.Series, time_limit: int | None = None):
            from varselpfn import CDPFN

            X_pre, _ = self._preprocess(X, encode_ordinal=True)
            model = CDPFN(response=self.problem_type, seed=int(self.random_state or 0), max_rows=None, balance="off")
            pips = model.predict(X_pre.reset_index(drop=True), pd.Series(np.asarray(y)))
            return dict(zip(X_pre.columns, np.nan_to_num(pips.to_numpy(dtype=float), nan=0.0).tolist()))

    return CDPFNFull


def make_selector(method: str, *, random_state: int = 0, n_rows: int | None = None):
    cls = _cdpfn_full_class() if method == "CD-PFN-full" else get_feature_selector_from_name(name=CLASS[method])
    sel = cls(max_features=1, random_state=random_state, verbosity=0)
    if method == "GAMformer-allrows":
        assert n_rows is not None
        sel.max_context_samples = max(sel.max_context_samples, int(n_rows))
    if method.startswith("PACE") and random_state:
        sel._outer_random_state = int(random_state)
    return sel


def settings(method: str, n_rows: int | None = None, random_state: int = 0) -> dict:
    """The non-default settings of a method variant (recorded with every result)."""
    if method == "CD-PFN-full":
        return {"max_rows": None, "balance": "off"}
    if method == "GAMformer-allrows":
        return {"max_context_samples": int(n_rows) if n_rows else None}
    if method.startswith("PACE"):
        return {"row_subsample_seed": int(random_state) if random_state else 42}
    return {}


def score(method: str, X: pd.DataFrame, y: pd.Series, problem_type: str, *, random_state: int = 0) -> dict:
    """Fit once; return the score dict (input column order), the fit time and a status."""
    sel = make_selector(method, random_state=random_state, n_rows=len(X))
    t0 = time.monotonic()
    try:
        # GAMformer's and Kumo's wrappers enforce the time limit with SIGALRM, which an outer alarm would clash with
        limit = nullcontext() if method in SELF_LIMITED else wall_limit(TIME_LIMIT)
        with limit:
            sel.fit_transform(
                X=X,
                y=y,
                time_limit=TIME_LIMIT,
                eval_metric=EVAL_METRIC[problem_type],
                problem_type=problem_type,
            )
    except Timeout:
        return {"status": "timeout", "seconds": time.monotonic() - t0, "scores": None}
    scores = {str(k): float(v) for k, v in sel._feature_scores.items()}
    seconds = time.monotonic() - t0
    if method in SELF_LIMITED and not method.startswith("GAMformer") and seconds >= TIME_LIMIT:
        return {"status": "timeout", "seconds": seconds, "scores": None, "partial_scores": scores}
    return {
        "status": "ok",
        "seconds": seconds,
        "scores": scores,
        "random_fallback": bool(sel._feature_selection_random_features),
    }


def topk(scores: dict[str, float], k: int) -> list[str]:
    return sorted(scores, key=scores.get, reverse=True)[:k]
