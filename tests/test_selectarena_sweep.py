"""The part 1, step 1 pieces: copula generator, noise shapes, statistics, and the frozen cluster job lists."""

import json

import numpy as np
import pandas as pd
import pytest

from tfmfs.metrics import bh, boot_stat, nogueira, nogueira_matrix
from tfmfs.synthetic import ROLES, SHAPES, add_shaped_noise, dataset_seed, generate


def test_copula_structure_and_determinism():
    seed = dataset_seed("2a", 64, 100, "regression", 0)
    a, b = generate(64, 100, "regression", seed), generate(64, 100, "regression", seed)
    assert a.X.equals(b.X) and a.truth == b.truth
    assert a.X.shape == (100, 64) and a.X_test.shape == (2000, 64)
    assert len(a.truth) == len(ROLES) == 8 and len(a.decoys) == 56 and not set(a.truth) & set(a.decoys)
    assert set(np.unique(generate(64, 100, "binary", seed).y)) <= {0, 1}
    with pytest.raises(ValueError):
        generate(32, 100, "regression", seed)  # every true feature needs its own block of 8


def test_copula_to_task_groups_decoys_with_their_true_feature():
    d = generate(128, 80, "binary", 3)
    t = d.to_task(3)
    cols = list(d.X.columns)
    assert t.X.shape == (80, 128) and t.relevant.sum() == 8
    assert {cols[i] for i in np.flatnonzero(t.relevant)} == set(d.truth)
    group = dict(zip(cols, t.groups))
    for i, decoy in enumerate(d.decoys):
        assert group[decoy] == group[d.truth[i // 7]]


@pytest.mark.parametrize("shape", [s for s in SHAPES if s != "gaussian"])  # gaussian is SelectArena's add_noise
def test_noise_shapes_add_independent_columns(shape):
    X = generate(64, 200, "regression", 1).X
    out = add_shaped_noise(X, noise=0.5, shape=shape, rng=np.random.default_rng(0))
    added = [c for c in out.columns if c.startswith("__noise_feature_")]
    assert len(added) == 32 and out[X.columns].equals(X)


def test_stats():
    p = np.array([0.01, 0.04, 0.03, np.nan])
    q = bh(p)
    assert np.isnan(q[3]) and np.allclose(q[:3], [0.03, 0.04, 0.04])
    units = pd.DataFrame({"cell": [0] * 20 + [1] * 20, "x": np.r_[np.ones(20), np.ones(20) * 3]})
    est, lo, hi, pval = boot_stat(units, ["cell"], lambda u: u["x"].mean(), n_boot=200)
    assert est == lo == hi == 2.0 and pval == 1 / 200


def test_nogueira_matrix_matches_index_version():
    rng = np.random.default_rng(0)
    sets = [rng.choice(30, 5, replace=False) for _ in range(6)]
    Z = np.zeros((6, 30))
    for r, s in enumerate(sets):
        Z[r, s] = 1
    assert nogueira_matrix(Z) == pytest.approx(nogueira(sets, 30))


def test_frozen_job_lists():
    from tfmfs.cluster.runner import EXPERIMENTS, read_jobs

    sizes = {exp: len(read_jobs(exp)) for exp in EXPERIMENTS}
    assert sizes == {"seed": 2420, "s2a": 6500, "d2a": 800, "s2b": 7680, "r2b": 1280}


def test_job_ids_match_result_file_names():
    pytest.importorskip("selectarena")  # experiments calls SelectArena's selectors
    from tfmfs.cluster import experiments as E
    from tfmfs.cluster.runner import read_jobs

    for exp in ("s2a", "r2b"):
        ids = [E.job_id(j) for j in read_jobs(exp)]
        assert len(set(ids)) == len(ids)
    job = json.loads('{"exp": "s2a", "p": 4096, "n": 60, "task": "regression", "rep": 4, "method": "CD-PFN"}')
    assert E.job_id(job) == "method=CD-PFN__n=60__p=4096__rep=4__task=regression"
