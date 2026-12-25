"""Load benchmark datasets and plant known problems in them."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from datasets import REPORT, TUNE

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"


def load(name, rows=None, seed=0):
    did, task = {**TUNE, **REPORT}[name]
    df = pd.read_parquet(RAW / f"openml_{did}.pq")
    target = json.loads((RAW / f"openml_{did}.json").read_text())["default_target_attribute"]
    for c in df.columns:
        if isinstance(df[c].dtype, pd.CategoricalDtype) or df[c].dtype == bool:
            s = df[c].astype(object)
            num = pd.to_numeric(s, errors="coerce")
            df[c] = num if num.notna().sum() == s.notna().sum() and c != target else s.where(s.isna(), s.astype(str))
    if name == "grid-stability":
        df = df.drop(columns=[c for c in ("stabf",) if c in df])
    df = df.dropna(subset=[target]).reset_index(drop=True)
    df[target] = df[target].astype(float) if task == "regression" else df[target].astype(str)
    if rows and len(df) > rows:
        df = df.sample(rows, random_state=seed).reset_index(drop=True)
    return df, target, task


def synthetic(seed, task="classification", rows=1500):
    """Clean by construction: independent rows, no copies, no wrong labels beyond the stated class overlap."""
    from sklearn.datasets import make_classification, make_regression
    rng = np.random.default_rng(seed)
    if task == "classification":
        X, y = make_classification(rows, 12, n_informative=6, n_redundant=2, n_classes=2 + seed % 2, flip_y=0,
                                   class_sep=1.0, random_state=seed)
        y = np.array([f"c{v}" for v in y], dtype=object)
    else:
        X, y = make_regression(rows, 12, n_informative=6, noise=20, random_state=seed)
    df = pd.DataFrame(X, columns=[f"x{i}" for i in range(12)])
    df["x10"] = pd.cut(df.x10, 5, labels=list("abcde")).astype(str)
    df["x11"] = np.round(df.x11 + rng.normal(0, 0.1, rows), 1)
    df["y"] = y
    return df


def leak(df, target, task, noise, rng):
    """A copy of the target with this share of entries scrambled (or this much relative noise)."""
    df = df.copy()
    y = df[target]
    if task == "regression":
        v = y + rng.normal(0, 1, len(df)) * y.std() * noise
    else:
        v = y.to_numpy(object).copy()
        hit = rng.random(len(df)) < noise
        v[hit] = rng.permutation(y.to_numpy(object))[hit]
        codes = {c: chr(97 + i % 26) + str(i) for i, c in enumerate(rng.permutation(np.unique(y.astype(str))))}
        v = np.array([codes[str(c)] for c in v], dtype=object)
    df.insert(int(rng.integers(len(df.columns) - 1)), "planted_leak", v)
    return df


def leak_blank(df, target, task, noise, rng):
    """A numeric column that is filled in mostly for one outcome, like a cause of death."""
    df = df.copy()
    y = df[target]
    pos = (y > y.median()) if task == "regression" else (y == y.value_counts().index[0])
    filled = np.where(rng.random(len(df)) < noise, rng.random(len(df)) < 0.5, pos)
    df.insert(0, "planted_leak", np.where(filled, rng.normal(50, 10, len(df)).round(1), np.nan))
    return df


def copies(df, target, rate, rng, how="exact"):
    """Add rate * n copies of random rows, shuffled in. Returns the frame and a source id per row."""
    n = len(df)
    pick = rng.choice(n, max(1, int(rate * n)), replace=False)
    extra = df.iloc[pick].reset_index(drop=True).copy()
    feats = [c for c in df.columns if c != target]
    num = [c for c in feats if pd.api.types.is_numeric_dtype(df[c])]
    if how == "jitter":
        for c in num:
            extra[c] = extra[c] + rng.normal(0, 0.01, len(extra)) * df[c].std()
    elif how == "one":
        for i in range(len(extra)):
            for c in rng.permutation(feats):
                other = df[c].iloc[int(rng.integers(n))]
                if other != extra.at[i, c] and not pd.isna(other):
                    extra.at[i, c] = other
                    break
    out = pd.concat([df, extra], ignore_index=True)
    src = np.r_[np.arange(n), pick]
    order = rng.permutation(len(out))
    return out.iloc[order].reset_index(drop=True), src[order]


def flip(df, target, task, rate, rng):
    """Replace this share of targets by a different class, or by another row's value. Returns frame and mask."""
    df = df.copy()
    n = len(df)
    hit = np.zeros(n, bool)
    hit[rng.choice(n, int(rate * n), replace=False)] = True
    y = df[target].to_numpy(dtype=object if task != "regression" else float).copy()
    if task == "regression":
        y[hit] = rng.permutation(y)[hit]
    else:
        classes = np.unique(y.astype(str))
        for i in np.flatnonzero(hit):
            y[i] = rng.choice(classes[classes != y[i]])
    changed = y != df[target].to_numpy()
    df[target] = y
    return df, changed


def shift(df, target, size, share, rng):
    """Shift this share of columns in the frame: numbers by size standard deviations, categories by resampling."""
    df = df.copy()
    feats = [c for c in df.columns if c != target and df[c].nunique() > 1]
    hit = list(rng.choice(feats, max(1, int(round(share * len(feats)))), replace=False))
    for c in hit:
        if pd.api.types.is_numeric_dtype(df[c]):
            df[c] = df[c] + size * df[c].std()
        else:
            top = df[c].value_counts().index[0]
            m = rng.random(len(df)) < min(1, 0.4 * size)
            df.loc[m, c] = top
    return df, hit
