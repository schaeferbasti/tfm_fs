import numpy as np

from tfmfs.metrics import mean_jaccard, nogueira, score_auc, selection_errors
from tfmfs.selectors import AbsSpearman, PermutationEnsemble, permuted_scores, top_k
from tfmfs.synthetic import add_duplicates, add_irrelevant, sample_task


def test_permuted_scores_map_back_to_original_columns():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((100, 6))
    y = X[:, 2] + 0.1 * rng.standard_normal(100)
    S = permuted_scores(AbsSpearman(), X, y, n_permutations=5)
    # |Spearman| is exactly column-order invariant, so every permutation gives the same scores
    assert np.allclose(S, S[0])
    assert S[0].argmax() == 2
    assert np.allclose(PermutationEnsemble(AbsSpearman(), 5).scores(X, y), S[0])


def test_stability_metrics():
    same = [np.array([0, 1, 2])] * 4
    assert nogueira(same, 10) == 1.0 and mean_jaccard(same, 10) == 1.0
    assert mean_jaccard([np.array([0, 1]), np.array([2, 3])], 10) == 0.0
    assert nogueira([np.array([0, 1]), np.array([2, 3])], 10) < 0


def test_selection_metrics():
    rel = np.array([1, 1, 0, 0], bool)
    assert selection_errors(np.array([0, 2]), rel) == {"n_selected": 2, "recall": 0.5, "fdr": 0.5}
    assert score_auc(np.array([4, 3, 2, 1.0]), rel) == 1.0
    assert np.array_equal(top_k(np.array([1, 3, 3, 0.0]), 2), [1, 2])


def test_tasks_and_transforms():
    task = sample_task(n=80, p=20, seed=1)
    assert task.X.shape == (80, 20) and 0 < task.relevant.sum() < 20
    wide = add_irrelevant(task, 30, seed=2)
    assert wide.p == 50 and wide.relevant.sum() == task.relevant.sum()
    dup = add_duplicates(task, 3, seed=3, noise=0.1)
    assert dup.p == 23 and len(np.unique(dup.groups)) == 20
