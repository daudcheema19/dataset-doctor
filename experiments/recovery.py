"""Score recovery: does the fixed score land where an honest one would?

Each REPORT dataset is split into a part that gets damaged (a leak, 20% copies, 5% wrong labels) and a holdout.
The truth is the score on the holdout, with the same 5% label noise, of the same model trained on the part's undamaged
features (no leak column, no copies, wrong labels left in). Compared: the score as given, the tool's fixed score, and naive cleaning, which
drops suspect rows from the test folds too. Also run with nothing planted. Args: worker, workers.
Writes results/recovery.csv through merge.py; jobs already in that file are skipped.
Row identifiers that ship with two datasets are removed first, so that the reference is not itself inflated.
"""
import sys

import numpy as np
import pandas as pd

import plant
from dataset_doctor import examine, from_frame
from dataset_doctor.modeling import Encoded, fit_predict, metric
from datasets import REPORT

w, k = int(sys.argv[1]), int(sys.argv[2])
rows = []
jobs = [(d, s, dmg) for s in range(3) for d in REPORT for dmg in (False, True)]
final = plant.ROOT / "results" / "recovery.csv"
if final.exists():
    old = pd.read_csv(final)
    done = set(zip(old.dataset, old.seed, old.damaged))
    jobs = [j for j in jobs if j not in done]
for d, seed, damaged in jobs[w::k]:
    df, t, task = plant.load(d, 6000, seed)
    df = df.drop(columns=[c for c in ("ID", "phone_number") if c in df])
    rng = np.random.default_rng(500 + seed)
    order = rng.permutation(len(df))
    m = min(1500, len(df) // 2)
    part, hold = df.iloc[order[:m]].reset_index(drop=True), df.iloc[order[m:]].reset_index(drop=True)
    name = "accuracy" if task == "classification" else "r2"
    if damaged:
        part, _ = plant.flip(part, t, task, 0.05, rng)
        hold, _ = plant.flip(hold, t, task, 0.05, rng)
    # Reference model: same rows and labels as the damaged file, without the leak and the copies.
    both = pd.concat([part, hold], ignore_index=True)
    E = Encoded(from_frame(both.drop(columns=t)).data)
    y = pd.factorize(both[t], sort=True)[0] if task == "classification" else both[t].to_numpy(float)
    K = int(y.max()) + 1 if task == "classification" else 0
    a, b = np.arange(len(part)), np.arange(len(part), len(both))
    # 80% of the rows, as in 5-fold cross-validation, averaged over 5 draws.
    truth = np.mean([metric(name, y[b], fit_predict(E.X[s], y[s], E.X[b], E.categorical, E.levels, K, seed=i))
                     for i in range(5) for s in [np.random.default_rng(i).choice(a, int(0.8 * len(a)), replace=False)]])
    leak_noise = np.nan
    if damaged:
        leak_noise = 0.1
        part = plant.leak(part, t, task, leak_noise, rng)
        part, _ = plant.copies(part, t, 0.2, rng)
    e = examine(part, t, task=task, metric=name, seed=seed, repeats=2, boot=200)
    r = e.score()
    drop = {f.rows[0] for f in e.findings if f.kind == "label" and f.default}
    spec = e._spec(e.defaults())
    keep = spec["keep"] & ~np.isin(e.sample, list(drop))
    naive = np.mean([metric(name, np.where(keep, e.ys, 0)[keep], e._predict(spec, i)[keep]) for i in range(2)])
    rows.append(dict(dataset=d, task=task, seed=seed, damaged=damaged, truth=truth, given=r["given"]["value"], fixed=r["fixed"]["value"],
                     low=r["fixed"]["low"], high=r["fixed"]["high"], naive=naive,
                     leak_ticked="L:planted_leak" in e.defaults(), **{f"part_{q}": v["value"] for q, v in r["contributions"].items()}))
    pd.DataFrame(rows).to_csv(plant.ROOT / "results" / f"recovery_{w}.csv", index=False)
