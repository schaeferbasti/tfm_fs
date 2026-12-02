"""Known-limit regimes of CD-PFN and GAMformer, and how per-dataset effects relate to meta-features.

Every effect here is already *paired* against a comparator (method A minus method B on the same group), so a
regime that is hard for every selector does not show up as a weakness of A: the regime contrast is a
difference-in-differences (effect inside minus effect outside the regime).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from tfmfs.metrics.stats import bh
from scipy import stats

MIN_GROUP = 8  # fewer datasets than this on either side: "not enough datasets"


def regimes(mf: pd.DataFrame) -> dict[str, tuple[str, pd.Series]]:
    """Regime name -> (which model's limit it is, boolean mask over ``mf`` rows)."""
    hi_red = mf["redundancy_max_abs_rho"] >= mf["redundancy_max_abs_rho"].quantile(2 / 3)
    hi_int = mf["interaction_gain"] >= mf["interaction_gain"].quantile(2 / 3)
    return {
        "p > 512 (CD-PFN prior)": ("CD-PFN", mf["p"] > 512),
        "p < 8 (CD-PFN prior)": ("CD-PFN", mf["p"] < 8),
        "n_train > 1,024 (CD-PFN prior)": ("CD-PFN", mf["n_train"] > 1024),
        "rows subsampled (CD-PFN row_budget)": ("CD-PFN", mf["cdpfn_subsampled"].astype(bool)),
        "binary minority < 20% (case-control)": ("CD-PFN", mf["cdpfn_case_control"].astype(bool)),
        "multiclass (one-vs-rest mean)": ("both", mf["problem_type"] == "multiclass"),
        "regression (GAMformer: 10 bins)": ("GAMformer", mf["problem_type"] == "regression"),
        "> 10 classes (GAMformer merge)": ("GAMformer", mf["gam_class_merge"].astype(bool)),
        "p > 100 (GAMformer prior <= 10)": ("GAMformer", mf["p"] > 100),
        "n_train > 2,048 (GAMformer context cap)": ("GAMformer", mf["n_train"] > 2048),
        "categorical share > 50%": ("both", mf["cat_share"] > 0.5),
        "any missing values": ("both", mf["missing_cell_share"] > 0),
        "high redundancy (top third)": ("both", hi_red),
        "strong interactions (top third)": ("GAMformer", hi_int),
    }


def _bootstrap_diff(a: np.ndarray, b: np.ndarray, rng: np.random.Generator, n_boot: int = 5000):
    da = rng.choice(a, (n_boot, len(a))).mean(1)
    db = rng.choice(b, (n_boot, len(b))).mean(1)
    d = da - db
    return float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))


def _perm_p(a: np.ndarray, b: np.ndarray, rng: np.random.Generator, n_perm: int = 5000) -> float:
    obs = a.mean() - b.mean()
    pooled = np.concatenate([a, b])
    count = 0
    for _ in range(n_perm):
        rng.shuffle(pooled)
        count += abs(pooled[: len(a)].mean() - pooled[len(a) :].mean()) >= abs(obs) - 1e-12
    return (count + 1) / (n_perm + 1)


def n_needed(delta: float, sd: float, power: float = 0.8, alpha: float = 0.05) -> float:
    """Datasets needed per group for a two-sample comparison to detect ``delta`` (normal approximation)."""
    if not np.isfinite(delta) or delta == 0 or not np.isfinite(sd):
        return np.inf
    z = stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)
    return float(2 * (z * sd / delta) ** 2)


def regime_table(mf: pd.DataFrame, effects: dict[str, pd.Series], seed: int = 0) -> pd.DataFrame:
    """For each regime and comparison: datasets inside, mean effect inside / outside, the difference with a
    bootstrap CI, a permutation p (BH over all rows), share of clear losses inside / outside, and the datasets
    needed per group for 80% power at the observed difference."""
    rng = np.random.default_rng(seed)
    rows = []
    for name, (owner, mask) in regimes(mf).items():
        inside_sets = set(mf.loc[mask, "dataset"])
        for comp, eff in effects.items():
            if owner != "both" and not comp.startswith(owner):
                continue
            e = eff["effect"]
            cls = eff["cls"]
            ins = e[e.index.isin(inside_sets)].to_numpy()
            out = e[~e.index.isin(inside_sets)].to_numpy()
            row = {"regime": name, "comparison": comp, "n_in": len(ins), "n_out": len(out)}
            if len(ins) >= 2 and len(out) >= 2:
                lo, hi = _bootstrap_diff(ins, out, rng)
                diff = ins.mean() - out.mean()
                sd = np.sqrt((ins.var(ddof=1) + out.var(ddof=1)) / 2)
                row.update(
                    mean_in=ins.mean(),
                    mean_out=out.mean(),
                    diff=diff,
                    diff_low=lo,
                    diff_high=hi,
                    p=_perm_p(ins, out, rng),
                    loss_share_in=float((cls[cls.index.isin(inside_sets)] == "loss").mean()),
                    loss_share_out=float((cls[~cls.index.isin(inside_sets)] == "loss").mean()),
                    n_needed_per_group=n_needed(diff, sd),
                )
            row["enough"] = min(len(ins), len(out)) >= MIN_GROUP
            rows.append(row)
    df = pd.DataFrame(rows)
    df["q"] = bh(df["p"].to_numpy()) if "p" in df else np.nan
    return df


CONTINUOUS = [
    "log10_n",
    "log10_p",
    "n_per_p",
    "minority_share",
    "n_classes",
    "cat_share",
    "missing_cell_share",
    "redundancy_mean_abs_rho",
    "redundancy_max_abs_rho",
    "interaction_gain",
    "nonlinearity_gain",
]


def spearman_table(mf: pd.DataFrame, effects: dict[str, pd.Series], seed: int = 0, n_boot: int = 2000):
    """Spearman correlation of each comparison's per-dataset effect with each meta-feature, bootstrap CI over
    datasets, BH over all (comparison, meta-feature) pairs."""
    rng = np.random.default_rng(seed)
    rows = []
    m = mf.set_index("dataset")
    for comp, eff in effects.items():
        for feat in CONTINUOUS:
            j = pd.concat([eff["effect"], m[feat]], axis=1, join="inner").dropna()
            if len(j) < 8:
                continue
            x, y = j.iloc[:, 0].to_numpy(), j.iloc[:, 1].to_numpy()
            rho, p = stats.spearmanr(x, y)
            boots = []
            for _ in range(n_boot):
                idx = rng.integers(0, len(x), len(x))
                if np.ptp(x[idx]) > 0 and np.ptp(y[idx]) > 0:
                    boots.append(stats.spearmanr(x[idx], y[idx])[0])
            rows.append(
                {
                    "comparison": comp,
                    "metafeature": feat,
                    "n": len(j),
                    "rho": rho,
                    "ci_low": np.nanquantile(boots, 0.025),
                    "ci_high": np.nanquantile(boots, 0.975),
                    "p": p,
                }
            )
    df = pd.DataFrame(rows)
    df["q"] = bh(df["p"].to_numpy())
    return df


def shallow_tree(mf: pd.DataFrame, effect: pd.Series, depth: int = 2) -> dict:
    """Depth-limited regression tree of the per-dataset effect on the meta-features, with leave-one-out
    stability of its root split (share of LOO refits that split on the same feature)."""
    from sklearn.tree import DecisionTreeRegressor, export_text

    m = mf.set_index("dataset")
    cols = [c for c in CONTINUOUS if c != "n_classes"]
    j = pd.concat([effect.rename("y"), m[cols]], axis=1, join="inner").fillna(-1)
    X, y = j[cols], j["y"]
    tree = DecisionTreeRegressor(max_depth=depth, min_samples_leaf=MIN_GROUP, random_state=0).fit(X, y)
    root = cols[tree.tree_.feature[0]] if tree.tree_.feature[0] >= 0 else None
    same = 0
    for i in range(len(X)):
        keep = np.arange(len(X)) != i
        t = DecisionTreeRegressor(max_depth=depth, min_samples_leaf=MIN_GROUP, random_state=0).fit(X[keep], y[keep])
        same += (cols[t.tree_.feature[0]] if t.tree_.feature[0] >= 0 else None) == root
    r2 = tree.score(X, y)
    from sklearn.model_selection import cross_val_score

    cv_r2 = cross_val_score(
        DecisionTreeRegressor(max_depth=depth, min_samples_leaf=MIN_GROUP, random_state=0), X, y, cv=5, scoring="r2"
    ).mean()
    return {
        "text": export_text(tree, feature_names=cols),
        "root": root,
        "root_loo_share": same / len(X),
        "r2_in_sample": r2,
        "r2_cv5": cv_r2,
    }
