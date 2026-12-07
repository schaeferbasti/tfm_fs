"""Kumo CLS with the controls of the part 2 study: context vs query rows, seeded shuffles, per token and per layer.

Kumo CLS (SelectArena-dev ``KumoCLSMarkusFeatureSelector``) scores feature j by how much Kumo-Tabular's CLS row
embedding (4 readout tokens x 256 after the 6-layer encoder; the ICL stage never runs) changes when column j is
shuffled. This module recomputes that score with the knobs the study needs (part2_symmetry/README.md, "Kumo CLS
study"):

* **context vs query rows (A2):** the first ``n_context`` rows are the labelled context, the rest are unlabelled
  query rows (2026-12-07: extra rows from the same distribution, so the context is the whole table Kumo CLS would
  see, and probes get the same number of query rows at every n). The label is added to every cell of a context row,
  never to a query row; the column-wise attention takes keys and values from context rows only, and query rows do
  not see each other. Scores are reported on both row sets.
* **shuffle modes:** ``plain`` (column j permuted within the context rows and within the query rows, as Kumo CLS
  does on its rows), ``cond`` (the same, but only within deciles of x_j's prediction from its 5 most correlated
  columns: A3's conditional shuffle), ``qonly`` (permuted within the query rows only, the context untouched: a
  label-free score, B3).
* **paired randomness:** each feature's permutation is seeded by its name (and the mode), Kumo's recipe seed
  (column order, sign flips, transform, class shift) is fixed, so two conditions or two targets on the same X
  differ only in what is compared.
* **per token and per layer (A5):** the relative change of each of the 4 readout tokens, and of the readout
  tokens after each of the 6 row blocks (before the final RMS norm).
* **probes (A4):** cross-validated ridge on the unshuffled query-row embeddings: CLS -> y and CLS -> x_j, next to
  raw X and random ReLU features of the same width (1,024) as baselines; plus CLS -> y on the context rows, which
  leaks the label (a check of A2's mechanism, not a probe result).
* **the CLS atlas (E1/E2, added 2026-12-07):** the same X embedded with other *context labellings*: ``perm`` (the
  labels permuted: what the CLS holds without label information) and any given (e.g. ``other``: the target-b label
  on the same X). Per labelling, probes on the query rows of y, of extra targets (the noiseless signal f, its
  components, the other target's f) and of every x_j (retention), per layer for y and f, and the linear CKA between
  the labellings' embeddings per layer. Costs one encoder pass per labelling.
* **probe score (B2, free):** in ``qonly`` mode the cross-fitted CLS -> y probe of the query rows is applied to the
  shuffled query embeddings; score = increase of its squared error (only CLS directions that predict y count).

Score of feature j on a row set R: mean_{r in R} ||E_r(shuffled) - E_r|| / mean_{r in R} ||E_r||, as Kumo CLS.
"""

from __future__ import annotations

import hashlib
import time

import numpy as np
import pandas as pd

K_TOKENS = 4
_ENCODERS: dict = {}


def _seed(*parts) -> int:
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


class _Abort(Exception):
    pass


class KumoEncoder:
    """Kumo-Tabular's recipe and encoder; returns the readout tokens of context + query rows (and per layer)."""

    def __init__(self, task: str, size: str = "large", device: str | None = None):
        import sdm
        import torch

        self.task = task
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.estimator = sdm.models.KumoTabular(task=task, size=size, pretrained=True, device=self.device).eval()
        model = self.estimator.models[task]
        self._layers: list = []
        model.row_embedding.register_forward_hook(self._abort)
        for blk in model.row_embedding.row_blocks:
            blk.register_forward_hook(self._layer)

    def _layer(self, module, inputs, output):
        self._layers.append(output[..., :K_TOKENS, :].detach().float().clone())

    @staticmethod
    def _abort(module, inputs, output):
        raise _Abort(output.detach().float().clone())

    def embed(self, X_ctx: pd.DataFrame, y_ctx: pd.Series, X_q: pd.DataFrame, seed: int):
        """(E, layers): E is (R, 4, 256) for the context rows then the query rows; layers is (6, R, 4, 256)."""
        import sdm
        import torch

        X_all = pd.concat([X_ctx, X_q], ignore_index=True)
        stypes = sdm.infer_stypes(X_all, _low_cardinality="infer")
        x_c = sdm.TableTensor.from_pandas(df=X_ctx, stypes=stypes).to(self.device)
        x_q = sdm.TableTensor.from_pandas(df=X_q, stypes=stypes).to(self.device)
        y_t = sdm.TableTensor.from_pandas(
            df=y_ctx.rename("y").to_frame(),
            stypes={"y": "categorical" if self.task == "classification" else "numerical"},
        ).to(self.device)
        self._layers = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=self.device == "cuda"):
            try:
                self.estimator(x_context=x_c, y_context=y_t, x_query=x_q, num_estimators=1,
                               generator=torch.Generator(self.device).manual_seed(seed))
            except _Abort as abort:
                E = abort.args[0]
                R = len(X_ctx) + len(X_q)
                E = E.reshape(-1, R, E.shape[-1])[0].reshape(R, K_TOKENS, -1)
                layers = torch.stack([L.reshape(-1, R, K_TOKENS, L.shape[-1])[0] for L in self._layers])
                return E, layers
        raise RuntimeError("Kumo encoder hook did not fire")


def get_encoder(task: str, size: str = "large", device: str | None = None) -> KumoEncoder:
    key = (task, size, device)
    if key not in _ENCODERS:
        _ENCODERS[key] = KumoEncoder(task, size, device)
    return _ENCODERS[key]


def kumo_table(X: pd.DataFrame, y: pd.Series, classification: bool) -> tuple[pd.DataFrame, pd.Series]:
    """As Kumo CLS: bool columns as categories, labels as category codes."""
    X = X.reset_index(drop=True).copy()
    for c in X.columns:
        if str(X[c].dtype) in ("bool", "boolean") or X[c].dtype == object or pd.api.types.is_string_dtype(X[c]):
            X[c] = X[c].astype("category")  # bool as Kumo CLS does; text columns too (sdm takes categories)
    y = y.reset_index(drop=True)
    y = pd.Series(pd.Categorical(y.astype(str)).codes, name="y") if classification else y.astype(float).rename("y")
    return X, y


def _numeric(X: pd.DataFrame) -> np.ndarray:
    """Numeric view for conditioning and probes: category codes, median-imputed, standardised."""
    cols = []
    for c in X.columns:
        v = X[c]
        v = pd.Series(v.cat.codes, dtype=float).replace(-1, np.nan) if isinstance(v.dtype, pd.CategoricalDtype) \
            else pd.to_numeric(v, errors="coerce").astype(float)
        v = v.fillna(v.median() if v.notna().any() else 0.0).to_numpy()
        sd = v.std()
        cols.append((v - v.mean()) / (sd if sd > 0 else 1.0))
    return np.column_stack(cols)


def permutation(name: str, mode: str, n: int, blocks: list[np.ndarray], groups: np.ndarray | None = None):
    """Row permutation for one feature, seeded by its name and the mode (paired across targets and variants).
    Rows are permuted only within each block of ``blocks`` (rows outside every block stay), and with ``groups``
    only within each group of a block."""
    rng = np.random.default_rng(_seed("kumo-shuffle", name, mode, n))
    perm = np.arange(n)
    for rows in blocks:
        rows = np.asarray(rows)
        if groups is None:
            perm[rows] = rows[rng.permutation(len(rows))]
            continue
        for g in np.unique(groups[rows]):
            r = rows[groups[rows] == g]
            perm[r] = r[rng.permutation(len(r))]
    return perm


def conditional_groups(Xn: np.ndarray, j: int, n_mates: int = 5, n_bins: int = 10) -> np.ndarray:
    """Decile of x_j's linear prediction from its ``n_mates`` most correlated columns (|Pearson| on the numeric
    view); values swapped only within a decile keep x_j's relation to its correlated block approximately."""
    r = np.abs(np.nan_to_num(np.corrcoef(Xn, rowvar=False)[j]))
    r[j] = -1
    mates = np.argsort(-r)[:n_mates]
    A = np.column_stack([Xn[:, mates], np.ones(len(Xn))])
    coef, *_ = np.linalg.lstsq(A, Xn[:, j], rcond=None)
    pred = A @ coef
    q = np.quantile(pred, np.linspace(0, 1, n_bins + 1)[1:-1])
    return np.searchsorted(q, pred)


def _rel_change(E0, E, rows) -> float:
    d = (E[rows] - E0[rows]).flatten(1).norm(dim=-1).mean()
    base = E0[rows].flatten(1).norm(dim=-1).mean()
    return float(d / base) if float(base) > 0 else 0.0


def _per_token(E0, E, rows) -> list[float]:
    d = (E[rows] - E0[rows]).norm(dim=-1).mean(0)  # (4,)
    base = E0[rows].norm(dim=-1).mean(0)
    return [float(a / b) if float(b) > 0 else 0.0 for a, b in zip(d, base)]


def shuffle_scores(
    X: pd.DataFrame, y: pd.Series, problem_type: str, *, n_context: int, modes=("plain", "cond", "qonly"),
    split_seed: int = 0, recipe_seed: int = 0, size: str = "large", device: str | None = None,
    features: list[str] | None = None, labellings: dict[str, pd.Series] | None = None,
    targets: dict[str, np.ndarray] | None = None,
) -> dict:
    """Rows ``[:n_context]`` are the labelled context, the rest the query rows. Per mode and feature: score on context
    rows and on query rows, per token and per layer; in ``qonly`` mode also the probe score. Plus the atlas of the
    unshuffled embeddings (`probes`, with labellings ``own``, ``perm`` and ``labellings``; extra probe ``targets``
    row-aligned with X; names starting with ``y`` are scored like y) and timings. ``split_seed`` seeds the label
    permutation and the probe folds."""
    import torch

    task = "regression" if problem_type == "regression" else "classification"
    Xo, yo = kumo_table(X, y, task == "classification")
    n, n_c = len(Xo), n_context
    if not 0 < n_c < n:
        raise ValueError("need context and query rows")
    ctx_idx, q_idx = np.arange(n_c), np.arange(n_c, n)
    ctx_rows, q_rows = slice(0, n_c), slice(n_c, n)
    enc = get_encoder(task, size, device)

    def run(Xs: pd.DataFrame, ys: pd.Series = yo):
        return enc.embed(Xs.iloc[:n_c], ys.iloc[:n_c], Xs.iloc[n_c:], seed=recipe_seed)

    t0 = time.monotonic()
    E0, L0 = run(Xo)
    t_pass = time.monotonic() - t0
    Xn = _numeric(Xo)
    kind = "regression" if task == "regression" else ("binary" if yo.nunique() <= 2 else "multiclass")
    yv = np.asarray(yo, float)

    # atlas: the same X with other context labellings (query rows never carry a label, so only the context differs)
    perm_y = yo.iloc[np.random.default_rng(_seed("kumo-yperm", split_seed, n)).permutation(n)].reset_index(drop=True)
    lab = {"own": (E0, L0), "perm": run(Xo, perm_y)}
    for name, y_alt in (labellings or {}).items():
        _, y_alt = kumo_table(X.iloc[:1], y_alt, task == "classification")
        lab[name] = run(Xo, y_alt.reset_index(drop=True))
    tg = {k: np.asarray(v, float) for k, v in (targets or {}).items()}
    probe = _CrossFitProbe(E0[q_rows].flatten(1).cpu().numpy(), yv[n_c:], kind, seed=split_seed)

    feats = list(Xo.columns) if features is None else features
    out: dict = {"n_context": n_c, "n_query": n - n_c, "seconds_per_pass": t_pass, "y_kind": kind, "scores": {}}
    for mode in modes:
        res = {k: {} for k in ("ctx", "qry", "ctx_tok", "qry_tok", "ctx_layer", "qry_layer")}
        if mode == "qonly":
            res["probe"] = {}
        t1 = time.monotonic()
        for name in feats:
            j = list(Xo.columns).index(name)
            if mode == "plain":
                perm = permutation(name, mode, n, [ctx_idx, q_idx])
            elif mode == "qonly":
                perm = permutation(name, mode, n, [q_idx])
            elif mode == "cond":
                perm = permutation(name, mode, n, [ctx_idx, q_idx], groups=conditional_groups(Xn, j))
            else:
                raise ValueError(mode)
            Xs = Xo.copy()
            Xs[name] = Xo[name].to_numpy()[perm]
            E, L = run(Xs)
            res["ctx"][name] = _rel_change(E0, E, ctx_rows)
            res["qry"][name] = _rel_change(E0, E, q_rows)
            res["ctx_tok"][name] = _per_token(E0, E, ctx_rows)
            res["qry_tok"][name] = _per_token(E0, E, q_rows)
            res["ctx_layer"][name] = [_rel_change(L0[i], L[i], ctx_rows) for i in range(len(L0))]
            res["qry_layer"][name] = [_rel_change(L0[i], L[i], q_rows) for i in range(len(L0))]
            if mode == "qonly":
                res["probe"][name] = probe.loss_increase(E[q_rows].flatten(1).cpu().numpy())
        res["seconds"] = time.monotonic() - t1
        out["scores"][mode] = res
    out["probes"] = atlas(
        {k: (E.flatten(1).cpu().numpy(), L.flatten(2).cpu().numpy()) for k, (E, L) in lab.items()},
        Xn, yv, tg, n_c, list(Xo.columns), kind, seed=split_seed,
    )
    if torch.cuda.is_available():
        out["gpu_peak_gb"] = torch.cuda.max_memory_allocated() / 2**30
    return out


def _onehot(y: np.ndarray) -> np.ndarray:
    return (y[:, None] == np.unique(y)[None, :]).astype(float)


def _ridge():
    from sklearn.linear_model import RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    # alpha_per_target: one fit (one SVD) for many targets at once, each with its own penalty
    return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 13), alpha_per_target=True))


def _folds(n: int, seed: int, folds: int = 5):
    from sklearn.model_selection import KFold

    return list(KFold(folds, shuffle=True, random_state=seed).split(np.arange(n)))


def _cv_pred(Z: np.ndarray, T: np.ndarray, seed: int, folds: int = 5) -> np.ndarray:
    """Out-of-fold ridge predictions of T (n,) or (n, k) from Z."""
    T2 = T.reshape(len(T), -1)
    pred = np.zeros_like(T2, dtype=float)
    for tr, te in _folds(len(T2), seed, folds):
        pred[te] = _ridge().fit(Z[tr], T2[tr]).predict(Z[te]).reshape(len(te), -1)
    return pred.reshape(T.shape)


def _quality(t: np.ndarray, pred: np.ndarray, kind: str) -> float:
    """R^2 (continuous), AUC (binary) or accuracy (multiclass: ``pred`` is the one-hot prediction)."""
    from sklearn.metrics import r2_score, roc_auc_score

    if kind == "binary":
        return float(roc_auc_score(t, pred)) if len(np.unique(t)) == 2 else float("nan")
    if kind == "multiclass":
        return float(np.mean(np.unique(t)[pred.argmax(1)] == t))
    return float(r2_score(t, pred)) if np.std(t) > 0 else float("nan")


def _probe_y(Z: np.ndarray, y: np.ndarray, kind: str, seed: int) -> float:
    T = _onehot(y) if kind == "multiclass" else y
    return _quality(y, _cv_pred(Z, T, seed), kind)


class _CrossFitProbe:
    """CLS -> y ridge probe on the query rows, cross-fitted; `loss_increase` scores shuffled query embeddings."""

    def __init__(self, Z: np.ndarray, y: np.ndarray, kind: str, seed: int):
        self.T = _onehot(y) if kind == "multiclass" else y.reshape(-1, 1)
        self.folds = _folds(len(y), seed)
        self.models = [_ridge().fit(Z[tr], self.T[tr]) for tr, _ in self.folds]
        self.base = self._loss(Z)

    def _loss(self, Z: np.ndarray) -> float:
        err = 0.0
        for (_, te), m in zip(self.folds, self.models):
            err += float(((m.predict(Z[te]).reshape(len(te), -1) - self.T[te]) ** 2).sum())
        return err / len(self.T)

    def loss_increase(self, Z_shuffled: np.ndarray) -> float:
        return self._loss(Z_shuffled) - self.base


def linear_cka(A: np.ndarray, B: np.ndarray) -> float:
    A = A - A.mean(0)
    B = B - B.mean(0)
    num = np.linalg.norm(A.T @ B) ** 2
    den = np.linalg.norm(A.T @ A) * np.linalg.norm(B.T @ B)
    return float(num / den) if den > 0 else float("nan")


def random_relu(Xn: np.ndarray, width: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(_seed("kumo-rp", seed, Xn.shape[1]))
    W = rng.standard_normal((Xn.shape[1], width)) / np.sqrt(Xn.shape[1])
    b = rng.uniform(-1, 1, width)
    return np.maximum(Xn @ W + b, 0)


def atlas(lab: dict[str, tuple[np.ndarray, np.ndarray]], Xn: np.ndarray, y: np.ndarray, targets: dict[str, np.ndarray],
          n_c: int, names: list[str], kind: str, seed: int = 0) -> dict:
    """What the CLS holds, on the query rows (indices >= n_c; they never carry a label).

    ``lab``: labelling -> (E (R, 1024), layers (6, R, 1024)), ``own`` being the true labels. Baselines (raw X,
    random ReLU features of width 1,024) do not depend on the labelling. Quality: R^2, AUC (binary y) or accuracy
    (multiclass y). Keys kept from the pilot code: ``y_cls``, ``y_raw``, ``y_rp``, ``y_cls_context_leaky``,
    ``y_layer``, ``x_cls``, ``x_rest`` (all for ``own``)."""
    q = slice(n_c, len(y))
    Xq = Xn[q]
    R = random_relu(Xn, lab["own"][0].shape[1], seed)[q]
    yq = y[q]

    def tkind(name: str) -> str:
        return kind if name.startswith("y") else "regression"

    tq = {"y": yq, **{k: v[q] for k, v in targets.items()}}
    keep = [j for j in range(Xq.shape[1]) if np.std(Xq[:, j]) > 0]
    out: dict = {"targets": {}, "retention": {}, "layers": {}, "cka": {}, "raw": {}, "rp": {}}
    for t, v in tq.items():
        if tkind(t) == "multiclass":
            out["raw"][t], out["rp"][t] = _probe_y(Xq, v, "multiclass", seed), _probe_y(R, v, "multiclass", seed)
        else:
            out["raw"][t] = _quality(v, _cv_pred(Xq, v, seed), tkind(t))
            out["rp"][t] = _quality(v, _cv_pred(R, v, seed), tkind(t))
    for name, (E, L) in lab.items():
        Eq = E[q]
        out["targets"][name] = {t: (_probe_y(Eq, v, tkind(t), seed) if tkind(t) == "multiclass"
                                    else _quality(v, _cv_pred(Eq, v, seed), tkind(t))) for t, v in tq.items()}
        P = _cv_pred(Eq, Xq[:, keep], seed)  # all x_j at once
        out["retention"][name] = {names[j]: _quality(Xq[:, j], P[:, i], "regression") for i, j in enumerate(keep)}
        lay_t = {t: tq[t] for t in ("y", "f") if t in tq}
        out["layers"][name] = {t: [_probe_y(Ll[q], v, tkind(t), seed) for Ll in L] for t, v in lay_t.items()}
        if name != "own":
            E0, L0 = lab["own"]
            out["cka"][name] = [linear_cka(L0[i][q], L[i][q]) for i in range(len(L))] + [linear_cka(E0[q], Eq)]
    E0, L0 = lab["own"]
    # pilot-code keys (own labelling)
    out["y_cls"] = out["targets"]["own"]["y"]
    out["y_raw"], out["y_rp"] = out["raw"]["y"], out["rp"]["y"]
    out["y_cls_context_leaky"] = _probe_y(E0[:n_c], y[:n_c], kind, seed)  # leaks the label: a reference only
    out["y_layer"] = out["layers"]["own"]["y"]
    out["x_cls"] = out["retention"]["own"]
    rest = {}
    for j in keep:  # x_j from the other raw columns: what the CLS could keep about x_j via its neighbours
        others = np.delete(Xq, j, axis=1)
        rest[names[j]] = _quality(Xq[:, j], _cv_pred(others, Xq[:, j], seed), "regression")
    out["x_rest"] = rest
    return out
