"""Does leaving suspects out of training inflate the cross-validated score?

Half of each TUNE dataset is examined, the other half is a holdout the tool never sees. 'global' picks suspects
once from all rows; 'nested' picks them again inside each training fold. Compare the change each reports with the
change on the holdout. 'tool' is what the package itself reports, which must track the holdout. Args: worker index, worker count. Writes results/label_bias.csv.
"""
import sys

import numpy as np
import pandas as pd

from dataset_doctor import examine
from datasets import TUNE
from dataset_doctor.checks import Thresholds, label_errors
from dataset_doctor.modeling import MODELS, Encoded, fit_predict, make_folds, metric, oof, strata_of
from plant import ROOT, flip, load

w, k = int(sys.argv[1]), int(sys.argv[2])
th, rows = Thresholds(), []
jobs = [(d, r, s) for s in range(3) for d in TUNE for r in (0.0, 0.1)]
for d, rate, seed in jobs[w::k]:
    df, t, task = load(d, 2400, seed)
    rng = np.random.default_rng(seed)
    if rate:
        df, _ = flip(df, t, task, rate, rng)
    E = Encoded(df.drop(columns=t))
    y = df[t].to_numpy(float) if task == "regression" else pd.factorize(df[t], sort=True)[0]
    K = 0 if task == "regression" else int(y.max()) + 1
    half = rng.permutation(len(y))
    dev, hold = half[: len(y) // 2], half[len(y) // 2:]
    X, yd, c, lv = E.X[dev], y[dev], E.categorical, E.levels
    m = "accuracy" if K else "r2"

    def suspects(rows_):
        P = np.mean([oof(X[rows_], yd[rows_], c, lv, K, make_folds(strata_of(yd[rows_], K), 5, seed + 50 + i), mm, seed)
                     for i, mm in enumerate(MODELS)], 0)
        return rows_[[r[0] for r in label_errors(yd[rows_], P, K, th) if r[1] == "likely"]]

    alld = np.arange(len(dev))
    ok = np.ones(len(dev), bool)
    ok[suspects(alld)] = False
    fold = make_folds(strata_of(yd, K), 5, seed)
    base = oof(X, yd, c, lv, K, fold, seed=seed)
    glob = oof(X, yd, c, lv, K, fold, seed=seed, train_ok=ok)
    nest = base.copy()
    for f in range(5):
        tr = alld[fold != f]
        tr = np.setdiff1d(tr, suspects(tr))
        nest[fold == f] = fit_predict(X[tr], yd[tr], X[fold == f], c, lv, K, seed=seed)
    h0 = fit_predict(X, yd, E.X[hold], c, lv, K, seed=seed)
    h1 = fit_predict(X[ok], yd[ok], E.X[hold], c, lv, K, seed=seed)
    b = metric(m, yd, base)
    exam = examine(df.iloc[dev], t, task=task, metric=m, seed=seed, boot=20)
    # Score only the label fix, so the three estimates answer the same question.
    tool = exam.score({f.id for f in exam.findings if f.kind == "label" and f.default})
    rows.append(dict(dataset=d, task=task, rate=rate, seed=seed, dropped=1 - ok.mean(), given=b,
                     cv_global=metric(m, yd, glob) - b, cv_nested=metric(m, yd, nest) - b,
                     tool=tool['change']['value'], holdout=metric(m, y[hold], h1) - metric(m, y[hold], h0),
                     naive=metric(m, yd[ok], glob[ok]) - b))
pd.DataFrame(rows).to_csv(ROOT / "results" / f"label_bias_{w}.csv", index=False)
