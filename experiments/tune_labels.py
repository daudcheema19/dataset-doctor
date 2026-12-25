"""Label check on the TUNE datasets: which score separates planted wrong labels best, and at what threshold?

Writes results/tune_labels.csv. Args: worker index, worker count.
"""
import sys

import numpy as np
import pandas as pd

from plant import ROOT, flip, load
from datasets import TUNE
from dataset_doctor.modeling import Encoded, fit_predict, make_folds, oof, strata_of

w, k = int(sys.argv[1]), int(sys.argv[2])
jobs = [(d, r) for d in TUNE for r in (0.0, 0.05, 0.15)]
rows = []
for d, rate in jobs[w::k]:
    df, t, task = load(d, 2000)
    rng = np.random.default_rng(1)
    bad = np.zeros(len(df), bool)
    if rate:
        df, bad = flip(df, t, task, rate, rng)
    E = Encoded(df.drop(columns=t))
    if task == "regression":
        y, K = df[t].to_numpy(float), 0
    else:
        y = pd.factorize(df[t], sort=True)[0]
        K = y.max() + 1
    Ps = {}
    for m in ("boosting", "forest", "linear"):
        reps = [oof(E.X, y, E.categorical, E.levels, K, make_folds(strata_of(y, K), 5, s), m, s) for s in range(2)]
        Ps[m] = np.mean(reps, 0)
    Ps["boost+forest"] = (Ps["boosting"] + Ps["forest"]) / 2
    Ps["all"] = (Ps["boosting"] + Ps["forest"] + Ps["linear"]) / 3
    for m, P in Ps.items():
        if K:
            own = P[np.arange(len(y)), y]
            th = np.array([own[y == c].mean() for c in range(K)])
            Q = np.where(P >= th, P, -1.0)
            Q[np.arange(len(y)), y] = -1
            s = np.where(Q.max(1) >= 0, Q.max(1) - own, 0)
            grid = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
        else:
            r = np.abs(y - P)
            o = np.argsort(P)
            sp = np.empty(len(y))
            sp[o] = 1.4826 * pd.Series(r[o]).rolling(max(25, len(y) // 20), center=True, min_periods=10).median().bfill().ffill()
            s = r / np.maximum(sp, 0.5 * 1.4826 * np.median(r))
            grid = (3, 4, 5, 6, 7, 8, 10, 12)
        for g in grid:
            f = s >= g
            rows.append(dict(dataset=d, task=task, rate=rate, model=m, threshold=g, flagged=f.mean(),
                             recall=f[bad].mean() if bad.any() else np.nan,
                             precision=bad[f].mean() if f.any() and bad.any() else np.nan, false=f[~bad].mean()))
pd.DataFrame(rows).to_csv(ROOT / "results" / f"tune_labels_{w}.csv", index=False)
