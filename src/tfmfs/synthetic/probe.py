"""Tables for probing a TFM selector (part 2, Kumo CLS study): known truth, difficulty knobs and a target swap.

Two kinds, both with two alternative targets on the same X (``target = "a"`` or ``"b"``, experiment A1). Both
return ``n_context`` labelled context rows followed by ``n_query`` extra query rows from the same distribution
(``meta["n_context"]``): the context is what Kumo CLS sees, the query rows are for label-free scores and probes
(added 2026-12-07, so that probes are equally reliable at every n).

* **synthetic** (`generate_probe`): the copula design of `tfmfs.synthetic.copula` (blocks of 8 at rho = 0.6, mixed
  marginals, the same 8 signal roles: 3 linear, sin, quadratic, threshold, a product pair), with
  - target ``a``: the first member of each of the first 8 blocks is relevant (as in the copula sweep);
  - target ``b``: the fifth member of the same 8 blocks. So the relevant set changes while the block structure,
    the marginals and the decoy blocks stay the same: a score that follows *structure* cannot tell a from b.
  - **distinctive irrelevant columns** in the noise blocks (`DISTINCTIVE`): high-cardinality categoricals,
    heavy-tailed and bimodal noise, a column with 40 % missing values, and an exact copy of target a's first
    linear feature (relevant information under a, a copy of a decoy under b).
* **semi-synthetic** (`semi_synthetic`): real X (as the benchmark feeds Kumo CLS: AutoGluon-preprocessed) of a
  SelectArena dataset; y from 8 numeric columns drawn with a
  seed (target b: another 8, disjoint), with the same roles and knobs. Decoys = columns with |Spearman| >= 0.5 to
  a relevant column.

Difficulty knobs (the pilot sets their steps): ``signal`` (regression noise sd, or the logit slope for binary)
and ``pair`` (weight of the product component; the copula sweep has 1). Numerics of `copula.generate` are not
touched; this is a separate generator, seeded by `copula.dataset_seed`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import special, stats

from tfmfs.synthetic.copula import BLOCK, MARGINAL_P, MARGINALS, RHO, ROLES, S, dataset_seed

#: signal level -> (regression noise sd, binary logit slope); "medium" is the copula sweep's setting
SIGNAL = {"strong": (0.25, 4.0), "medium": (0.5, 2.0), "weak": (1.0, 1.0), "very_weak": (2.0, 0.5)}
#: member of each signal block that is relevant under each target
TARGET_MEMBER = {"a": 0, "b": 4}
#: distinctive irrelevant columns: kind -> count (placed in the noise blocks, so p must be >= 64 + their number)
DISTINCTIVE = {"highcard50": 1, "highcard200": 1, "heavy_tail": 2, "bimodal": 2, "missing40": 1, "copy": 1}


@dataclass
class ProbeData:
    X: pd.DataFrame
    y: pd.Series
    problem_type: str
    truth: list[str]  # ordered as copula.ROLES
    decoys: list[str]
    kinds: dict[str, str] = field(default_factory=dict)  # column -> marginal or distinctive kind
    truth_other: list[str] = field(default_factory=list)  # the relevant set of the other target (A1)
    meta: dict = field(default_factory=dict)
    #: noiseless signal ``f`` and its components (``PARTS``), row-aligned with X: probe targets, not saved
    parts: dict = field(default_factory=dict)


def _std(v: np.ndarray) -> np.ndarray:
    sd = np.nanstd(v)
    return (v - np.nanmean(v)) / (sd if sd > 0 else 1.0)


#: names of the signal components (probe targets of the CLS atlas), in the order of copula.ROLES
PARTS = ("linear0", "linear1", "linear2", "sin", "quadratic", "threshold", "product")


def _signal(xt: list[np.ndarray], rng: np.random.Generator, pair: float) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """The copula sweep's signal: 3 linear, sin, quadratic, threshold, product; each standardised.
    Returns f (standardised) and its unweighted, standardised components (``PARTS``)."""
    comps = [rng.uniform(0.5, 1.0) * rng.choice([-1, 1]) * xt[i] for i in range(3)]
    comps += [np.sin(2 * xt[3]), xt[4] ** 2 - 1, (xt[5] > 0).astype(float)]
    comps.append(pair * _std(xt[6] * xt[7]))
    f = sum(_std(c) if i < 6 else c for i, c in enumerate(comps))
    parts = {name: _std(c) for name, c in zip(PARTS, comps)}
    return _std(f), parts


def _response(f: np.ndarray, problem_type: str, signal: str, rng: np.random.Generator) -> np.ndarray:
    sd, slope = SIGNAL[signal]
    if problem_type == "regression":
        return f + rng.normal(0, sd, len(f))
    if problem_type == "binary":
        return (rng.random(len(f)) < special.expit(slope * f)).astype(int)
    raise ValueError(problem_type)


def generate_probe(
    p: int, n: int, problem_type: str, rep: int, *, target: str = "a", signal: str = "medium", pair: float = 1.0,
    n_query: int = 0,
) -> ProbeData:
    """One synthetic probe table: n context rows, then n_query query rows. X depends only on (p, n, n_query, rep),
    y also on (task, target, signal, pair)."""
    n_dist = sum(DISTINCTIVE.values())
    if p < BLOCK * S + n_dist:
        raise ValueError(f"p must be at least {BLOCK * S + n_dist}")
    n_ctx, n = n, n + n_query  # from here on n counts all rows
    rng = np.random.default_rng(dataset_seed("probe-X", p, n_ctx, n_query, rep))
    n_blocks = int(np.ceil(p / BLOCK))
    factor = rng.standard_normal((n, n_blocks))
    Z = np.sqrt(RHO) * factor[:, np.arange(p) // BLOCK] + np.sqrt(1 - RHO) * rng.standard_normal((n, p))
    U = stats.norm.cdf(Z)
    kinds = list(rng.choice(MARGINALS, size=p, p=MARGINAL_P))
    X = np.empty_like(Z)
    for j, kind in enumerate(kinds):
        if kind == "gaussian":
            X[:, j] = Z[:, j]
        elif kind == "uniform":
            X[:, j] = U[:, j]
        elif kind == "exponential":
            X[:, j] = -np.log1p(-np.clip(U[:, j], 0, 1 - 1e-12))
        else:
            X[:, j] = (U[:, j] > rng.uniform(0.3, 0.7)).astype(float)
    df = pd.DataFrame(X, columns=[f"c{j}" for j in range(p)])

    # distinctive irrelevant columns: the last columns (noise blocks), independent of everything else
    j = p - n_dist
    copy_of = TARGET_MEMBER["a"] * 1  # first member of block 0 = target a's first linear feature
    for kind, count in DISTINCTIVE.items():
        for _ in range(count):
            col = f"c{j}"
            if kind.startswith("highcard"):
                levels = int(kind[len("highcard"):])
                df[col] = pd.Categorical([f"L{v}" for v in rng.integers(0, levels, n)])
            elif kind == "heavy_tail":
                df[col] = stats.t.rvs(df=1.5, size=n, random_state=rng)
            elif kind == "bimodal":
                df[col] = rng.normal(0, 0.3, n) + rng.choice([-2.0, 2.0], n)
            elif kind == "missing40":
                v = rng.standard_normal(n)
                v[rng.random(n) < 0.4] = np.nan
                df[col] = v
            elif kind == "copy":
                df[col] = df[f"c{copy_of}"].to_numpy().copy()
            kinds[j] = kind
            j += 1

    # targets: own generator per (task, target, signal, pair), so y_a and y_b share X exactly
    def relevant(t: str) -> list[int]:
        return [b * BLOCK + TARGET_MEMBER[t] for b in range(S)]

    true_idx = relevant(target)
    # the signal f depends on (X, target, pair) only; the noise also on (task, signal): difficulty steps and the
    # two tasks share f exactly
    f, parts = _signal([_std(X[:, i]) for i in true_idx],
                       np.random.default_rng(dataset_seed("probe-f", p, n_ctx, n_query, rep, target, pair)), pair)
    y = _response(f, problem_type, signal, np.random.default_rng(
        dataset_seed("probe-noise", p, n_ctx, n_query, rep, problem_type, target, signal, pair)))

    # shuffle columns once (names follow the shuffled order), as the copula sweep does
    order = np.random.default_rng(dataset_seed("probe-order", p, n_ctx, n_query, rep)).permutation(p)
    names = [f"f{i}" for i in range(p)]
    name_of = {int(src): names[dst] for dst, src in enumerate(order)}
    df = df.iloc[:, order]
    df.columns = names
    truth = [name_of[i] for i in true_idx]
    decoys = [name_of[b * BLOCK + m] for b in range(S) for m in range(BLOCK) if b * BLOCK + m not in set(true_idx)]
    other = "b" if target == "a" else "a"
    return ProbeData(
        X=df.reset_index(drop=True),
        y=pd.Series(y, name="target"),
        problem_type=problem_type,
        truth=truth,
        decoys=decoys,
        kinds={name_of[i]: str(kinds[i]) for i in range(p)},
        truth_other=[name_of[i] for i in relevant(other)],
        meta={"kind": "synthetic", "target": target, "signal": signal, "pair": pair, "n_context": n_ctx,
              "copy_of": name_of[copy_of], "roles": dict(zip(truth, ROLES))},
        parts={"f": f, **parts},
    )


def _eligible(X: pd.DataFrame) -> list[str]:
    """Numeric columns usable as a signal source: <= 20 % missing and at least 10 distinct values."""
    out = []
    for c in X.columns:
        v = X[c]
        if pd.api.types.is_numeric_dtype(v) and not pd.api.types.is_bool_dtype(v):
            if v.isna().mean() <= 0.2 and v.nunique() >= 10:
                out.append(c)
    return out


def semi_synthetic(
    X: pd.DataFrame, dataset: str, problem_type: str, rep: int, *, target: str = "a", signal: str = "medium",
    pair: float = 1.0, max_rows: int = 4000, n_query: int = 0,
) -> ProbeData:
    """Real X, y from 8 of its numeric columns with the probe roles. Rows drawn with a seed: first the query rows
    (``min(n_query, N // 2)``), then the context (``min(max_rows, N - query rows)``); returned context first."""
    rng = np.random.default_rng(dataset_seed("semi-X", dataset, rep))
    N = len(X)
    n_q = min(n_query, N // 2)
    n_ctx = min(max_rows, N - n_q)
    rows = rng.permutation(N)
    X = X.iloc[np.concatenate([np.sort(rows[n_q:n_q + n_ctx]), np.sort(rows[:n_q])])].reset_index(drop=True)
    elig = _eligible(X)
    if len(elig) < 2 * S:
        raise ValueError(f"{dataset}: only {len(elig)} eligible numeric columns, need {2 * S}")
    picked = list(rng.choice(elig, size=2 * S, replace=False))
    sets = {"a": picked[:S], "b": picked[S:]}
    truth = sets[target]
    # rank-Gaussian of each source column (robust to skew / outliers), missing -> 0
    def src(c: str) -> np.ndarray:
        r = X[c].rank(pct=True).to_numpy()
        z = stats.norm.ppf(np.clip(r, 0.5 / len(r), 1 - 0.5 / len(r)))
        return np.nan_to_num(_std(z))

    f, parts = _signal([src(c) for c in truth],
                       np.random.default_rng(dataset_seed("semi-f", dataset, rep, target, pair)), pair)
    y = _response(f, problem_type, signal,
                  np.random.default_rng(dataset_seed("semi-noise", dataset, rep, problem_type, target, signal, pair)))
    num = X[_eligible(X)]
    rho = num.rank().corr().abs()
    decoys = sorted({c for t in truth for c in rho.index[rho[t] >= 0.5] if c not in truth})
    kinds = {c: ("numeric" if c in num.columns else "other") for c in X.columns}
    other = "b" if target == "a" else "a"
    return ProbeData(
        X=X, y=pd.Series(y, name="target"), problem_type=problem_type, truth=truth, decoys=decoys, kinds=kinds,
        truth_other=sets[other],
        meta={"kind": "semi", "dataset": dataset, "target": target, "signal": signal, "pair": pair, "n_context": n_ctx,
              "roles": dict(zip(truth, ROLES))},
        parts={"f": f, **parts},
    )
