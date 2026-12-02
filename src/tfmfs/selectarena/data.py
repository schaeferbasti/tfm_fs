"""Real SelectArena tasks, loaded and preprocessed exactly as SelectArena's extra benchmark does."""

from __future__ import annotations

import functools
import json

import pandas as pd

import tfmfs.selectarena  # noqa: F401  (SELECTARENA_REPO on sys.path)
from tfmfs.selectarena import selectors as fs


@functools.lru_cache(maxsize=4)
def load_task(task_id: str, dataset: str) -> tuple[pd.DataFrame, pd.Series, str, str]:
    """X, y of the whole task as the extra benchmark loads it (``UserTask(...).load().get_X_y()``); falls back to
    the Data Foundry container when the TabArena task cache is not available (recorded as ``data_source``)."""
    try:
        from tabarena.benchmark.task import UserTask

        task = UserTask.from_task_id_str(task_id).load()
        X, y = task.get_X_y()
        return X, y, task.problem_type, "tabarena_task"
    except FileNotFoundError:
        from tfmfs.selectarena import metafeatures as M

        folder = M._container(dataset)
        meta = json.loads((folder / "task_metadata.predictive-ml-task-mold-v1.json").read_text())
        df = pd.read_parquet(folder / "dataset.parquet")
        target = meta["target_column_name"]
        problem = {"binary_classification": "binary", "multiclass_classification": "multiclass"}.get(
            meta["problem_type"], meta["problem_type"]
        )
        return df.drop(columns=[target]), df[target], problem, "data_foundry_container"


def prepare_real(X: pd.DataFrame, y: pd.Series, method: str):
    """Raw data for methods that take it; otherwise AutoGluon preprocessing, with ``sources`` mapping each
    preprocessed column back to its raw column(s)."""
    from selectarena.extra_benchmark.runner import autogluon_preprocess
    from selectarena.methods.registry import EXTRA_BENCHMARK_RAW_DATA_METHODS

    cls = fs.CLASS[method]
    if cls in EXTRA_BENCHMARK_RAW_DATA_METHODS:
        return X, y, None
    Xp, sources = autogluon_preprocess(X=X, y=y)
    return Xp, y, sources
