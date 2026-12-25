"""Duplicate check on TUNE: planted copies found against rows flagged in untouched data, by safety factor and FDR."""
from itertools import product

import numpy as np
import pandas as pd

import plant
from dataset_doctor.checks import Thresholds, duplicates
from datasets import TUNE

rows = []
for name in TUNE:
    df, t, _ = plant.load(name, 2000, 0)
    X = plant.pd.DataFrame(df.drop(columns=t))
    X = X.apply(lambda s: s.astype(float) if pd.api.types.is_numeric_dtype(s) else s.astype(object))
    for safety, q in product((1, 3, 10, 30), (0.01, 0.001)):
        th = Thresholds(dup_safety=safety, dup_q=q)
        base = duplicates(X, th)
        r = dict(dataset=name, safety=safety, q=q)
        for k in ("exact", "near"):
            r[f"untouched_{k}"] = sum(len(g["rows"]) for g in base[k] if g["level"] != "possible") / len(X)
        for how in ("exact", "jitter", "one"):
            D, src = plant.copies(X, None, 0.05, np.random.default_rng(0), how)
            s = pd.Series(src)
            want = set(s[s.duplicated(keep=False)])
            got = set()
            res = duplicates(D, th)
            for g in res["exact"] + res["near"]:
                if g["level"] != "possible":
                    ids = src[g["rows"]]
                    got |= {i for i in ids if (ids == i).sum() > 1}
            r[how] = len(got & want) / len(want)
        rows.append(r)
d = pd.DataFrame(rows)
d.to_csv(plant.ROOT / "results" / "tune_duplicates.csv", index=False)
print(d.groupby(["safety", "q"]).mean(numeric_only=True).round(3))
print(d[(d.q == 0.01) & d.safety.isin([3, 30])].round(2).to_string())
