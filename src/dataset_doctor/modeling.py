"""Encoding, models, folds and metrics. Everything here runs in Pyodide as well."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import (HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestClassifier,
                              RandomForestRegressor)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

MODELS = {"boosting": "boosted trees", "forest": "random forest", "linear": "linear model"}
METRICS = {
    "classification": {"accuracy": "accuracy", "balanced_accuracy": "balanced accuracy", "auc": "ROC AUC"},
    "regression": {"r2": "R²", "mae": "mean absolute error", "rmse": "root mean squared error"},
}
LOWER_IS_BETTER = {"mae", "rmse"}
MAX_LEVELS = 100


class Encoded:
    """Numbers stay as they are; categories become integer codes, rarest ones pooled."""

    def __init__(self, df: pd.DataFrame):
        self.columns = list(df.columns)
        cols, self.categorical, self.levels = [], [], []
        for c in self.columns:
            s = df[c]
            if s.dtype == object:
                counts = s.value_counts()
                top = counts[counts >= 2].index[:MAX_LEVELS]
                codes = pd.Series(np.arange(len(top), dtype=float), index=top)
                v = s.map(codes).astype(float)
                v[s.notna() & v.isna()] = float(len(top))
                cols.append(v.to_numpy())
                self.categorical.append(True)
                self.levels.append(len(top) + 1)
            else:
                cols.append(s.to_numpy(dtype=float))
                self.categorical.append(False)
                self.levels.append(0)
        self.X = np.column_stack(cols) if cols else np.zeros((len(df), 0))
        self.categorical = np.array(self.categorical, dtype=bool)
        self.levels = np.array(self.levels, dtype=int)


def _one_hot(X, categorical, levels):
    parts = []
    for j in range(X.shape[1]):
        if categorical[j]:
            v = X[:, j]
            parts.append((v[:, None] == np.arange(levels[j])[None, :]).astype(float))
        else:
            parts.append(X[:, [j]])
    return np.hstack(parts) if parts else np.zeros((len(X), 0))


def fit_predict(Xtr, ytr, Xte, categorical, levels, n_classes, model="boosting", seed=0, light=False):
    """Return class probabilities (n, K), or predictions (n,) when n_classes is 0."""
    if n_classes:
        present = np.unique(ytr)
        prior = np.bincount(ytr, minlength=n_classes) / len(ytr)
        if len(present) == 1 or Xtr.shape[1] == 0:
            return np.tile(prior, (len(Xte), 1))
    elif Xtr.shape[1] == 0:
        return np.full(len(Xte), ytr.mean())
    if model == "boosting":
        iters = 100 if n_classes <= 3 else 50
        kw = dict(max_iter=iters // 2 if light else iters, max_leaf_nodes=15 if light else 31, early_stopping=False,
                  random_state=seed, categorical_features=categorical if categorical.any() else None,
                  min_samples_leaf=min(20, max(2, len(ytr) // 20)))
        est = (HistGradientBoostingClassifier if n_classes else HistGradientBoostingRegressor)(**kw)
    elif model == "forest":
        kw = dict(n_estimators=100, random_state=seed, n_jobs=1)
        est = RandomForestClassifier(**kw) if n_classes else RandomForestRegressor(**kw)
    elif model == "linear":
        Xtr, Xte = _one_hot(Xtr, categorical, levels), _one_hot(Xte, categorical, levels)
        last = LogisticRegression(max_iter=300) if n_classes else Ridge()
        est = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(), last)
    else:
        raise ValueError(f"unknown model {model!r}")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        est.fit(Xtr, ytr)
        if not n_classes:
            return est.predict(Xte)
        P = np.zeros((len(Xte), n_classes))
        P[:, est.classes_.astype(int)] = est.predict_proba(Xte)
        return P


def strata_of(y, n_classes):
    if n_classes:
        return y
    ranks = pd.Series(y).rank(method="first").to_numpy()
    return np.floor((ranks - 1) * min(10, max(1, len(y) // 10)) / len(y)).astype(int)


def make_folds(strata, k, seed):
    rng = np.random.default_rng(seed)
    order = np.lexsort((rng.random(len(strata)), strata))
    fold = np.empty(len(strata), dtype=int)
    fold[order] = (np.arange(len(strata)) + rng.integers(k)) % k
    return fold


def oof(X, y, categorical, levels, n_classes, fold, model="boosting", seed=0, light=False, keep=None, train_ok=None):
    """Out-of-fold predictions for rows in keep, trained on rows in keep & train_ok."""
    n = len(y)
    keep = np.ones(n, bool) if keep is None else keep
    train_ok = keep if train_ok is None else keep & train_ok
    P = np.full((n, n_classes) if n_classes else n, np.nan)
    for f in np.unique(fold):
        te = keep & (fold == f)
        tr = train_ok & (fold != f)
        if not te.any():
            continue
        if tr.sum() < 2:
            tr = keep & (fold != f)
        P[te] = fit_predict(X[tr], y[tr], X[te], categorical, levels, n_classes, model, seed, light)
    return P


# ---------------------------------------------------------------- metrics

def _auc_batch(pos, s, W):
    order = np.argsort(s, kind="stable")
    s, pos, W = s[order], pos[order], W[:, order]
    starts = np.flatnonzero(np.r_[True, s[1:] != s[:-1]])
    wp = np.add.reduceat(W * pos, starts, axis=1)
    wn = np.add.reduceat(W * ~pos, starts, axis=1)
    below = np.cumsum(wn, axis=1) - wn
    P, N = wp.sum(1), wn.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (wp * (below + 0.5 * wn)).sum(1) / (P * N)


def metric_batch(name, y, P, W):
    """Metric for each row of weights W (B, n). Rows without a prediction must have weight 0."""
    ok = ~np.isnan(P if P.ndim == 1 else P[:, 0])
    y, P, W = y[ok], P[ok], W[:, ok]
    if name == "accuracy":
        return (W @ (P.argmax(1) == y)) / W.sum(1)
    if name == "balanced_accuracy":
        hit, out, cnt = P.argmax(1) == y, 0.0, 0.0
        for c in np.unique(y):
            m = y == c
            tot = W[:, m].sum(1)
            with np.errstate(invalid="ignore", divide="ignore"):
                r = (W[:, m] @ hit[m]) / tot
            out, cnt = out + np.where(tot > 0, np.nan_to_num(r), 0), cnt + (tot > 0)
        return out / cnt
    if name == "auc":
        if P.shape[1] == 2:
            return _auc_batch(y == 1, P[:, 1], W)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return np.nanmean([_auc_batch(y == c, P[:, c], W) for c in np.unique(y)], axis=0)
    if name == "r2":
        tot = W.sum(1)
        mean = (W @ y) / tot
        sst = W @ y**2 - tot * mean**2
        return 1 - (W @ (y - P) ** 2) / np.maximum(sst, 1e-300)
    if name == "mae":
        return (W @ np.abs(y - P)) / W.sum(1)
    if name == "rmse":
        return np.sqrt((W @ (y - P) ** 2) / W.sum(1))
    raise ValueError(name)


def metric(name, y, P):
    return float(metric_batch(name, y, P, np.ones((1, len(y))))[0])


def explained(y, P, n_classes):
    """Share of the target explained out of fold: 1 - log loss / entropy, or R²."""
    if not n_classes:
        return float(1 - np.mean((y - P) ** 2) / max(np.var(y), 1e-300))
    prior = np.bincount(y, minlength=n_classes) / len(y)
    h = -np.sum(prior[prior > 0] * np.log(prior[prior > 0]))
    p = np.clip(P[np.arange(len(y)), y], 1e-3, 1)
    return float(1 + np.mean(np.log(p)) / max(h, 1e-300))


def default_metric(task, y, n_classes):
    if task == "regression":
        return "r2"
    if np.bincount(y).max() / len(y) <= 0.75:
        return "accuracy"
    return "auc" if n_classes == 2 else "balanced_accuracy"
