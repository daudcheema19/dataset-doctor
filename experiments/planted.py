"""Plant known problems and record what each check finds. Resumable; run several workers.

usage: python experiments/planted.py {tune|report|synthetic} WORKER WORKERS
"""
import json
import sys
import time

import numpy as np
import pandas as pd

import plant
from dataset_doctor import examine, from_frame
from dataset_doctor.modeling import Encoded, make_folds, metric, oof, strata_of
from datasets import REPORT, TUNE

ROWS = 2000
SCENARIOS = (
    [("untouched", "", 0.0)]
    + [("leakage", "noisy copy", r) for r in (0.0, 0.1, 0.25, 0.5, 0.75)]
    + [("leakage", "filled in after", r) for r in (0.0, 0.1, 0.25, 0.5)]
    + [("duplicate", h, r) for h in ("exact", "jitter", "one") for r in (0.01, 0.05, 0.2)]
    + [("label", "wrong", r) for r in (0.02, 0.05, 0.1, 0.2)]
    + [("drift", "shift", r) for r in (0.0, 0.1, 0.25, 0.5, 1.0)]
)


def frame(group, name, seed):
    if group == "synthetic":
        task = "regression" if name.endswith("r") else "classification"
        return plant.synthetic(int(name[1:-1]) * 100 + seed, task), "y", task
    return plant.load(name, ROWS, seed)


def flagged(e, kind, levels=("strong", "likely")):
    return [f for f in e.findings if f.kind == kind and f.level in levels]


def run(group, name, seed, kind, how, rate):
    df, t, task = frame(group, name, seed)
    rng = np.random.default_rng(1000 + seed)
    n, d = len(df), df.shape[1] - 1
    out = dict(group=group, dataset=name, task=task, seed=seed, kind=kind, how=how, rate=rate, n=n, d=d)
    if kind == "untouched":
        e = examine(df, t, task=task, seed=seed)
        dup = flagged(e, "duplicate")
        out.update(
            leak_cols=[f.columns[0] for f in flagged(e, "leakage")],
            leak_cols_any=[f.columns[0] for f in e.findings if f.kind == "leakage" and f.level != "info"],
            exact_rows=len({r for f in dup if f.sub == "exact" for r in f.rows}),
            near_rows=len({r for f in dup if f.sub == "near" for r in f.rows}),
            any_identical_rows=len({r for f in e.findings if f.sub == "exact" for r in f.rows}),
            label_rows=len(flagged(e, "label")), label_rows_any=sum(f.kind == "label" for f in e.findings))
    elif kind == "leakage":
        df = (plant.leak if how == "noisy copy" else plant.leak_blank)(df, t, task, rate, rng)
        e = examine(df, t, task=task, seed=seed, checks=("leakage",))
        got = {f.columns[0]: f.level for f in e.findings if f.kind == "leakage" and f.level != "info"}
        # How much the leak is worth: the change in out-of-fold score when the model may use it.
        y = pd.factorize(df[t], sort=True)[0] if task == "classification" else df[t].to_numpy(float)
        K = int(y.max()) + 1 if task == "classification" else 0
        E, fold = Encoded(from_frame(df.drop(columns=t)).data), make_folds(strata_of(y, K), 5, seed)
        c = np.array([x != "planted_leak" for x in E.columns])
        m = "accuracy" if K else "r2"
        got_in = metric(m, y, oof(E.X, y, E.categorical, E.levels, K, fold))
        got_out = metric(m, y, oof(E.X[:, c], y, E.categorical[c], E.levels[c], K, fold))
        out.update(inflation=got_in - got_out, honest=got_out)
        out.update(level=got.pop("planted_leak", "missed"), others=[c for c, lv in got.items() if lv != "possible"])
    elif kind == "duplicate":
        base = {tuple(f.rows) for f in flagged(examine(df, t, task=task, seed=seed, checks=("duplicate",)), "duplicate")}
        df, src = plant.copies(df, t, rate, rng, how)
        e = examine(df, t, task=task, seed=seed, checks=("duplicate",))
        s = pd.Series(src)
        planted = set(s[s.duplicated(keep=False)])
        found, false = set(), 0
        for f in flagged(e, "duplicate"):
            ids = src[f.rows]
            hit = {i for i in ids if (ids == i).sum() > 1}
            found |= hit
            # Groups with no planted pair that were not already flagged before planting.
            if not hit and not any(set(ids) <= set(b) for b in base):
                false += len(f.rows)
        out.update(planted=len(planted), found=len(found & planted), false_rows=false, rows=len(df))
    elif kind == "label":
        df, bad = plant.flip(df, t, task, rate, rng)
        e = examine(df, t, task=task, seed=seed, checks=("label",))
        for lv, key in ((("likely",), ""), (("likely", "possible"), "_any")):
            rows = np.array([f.rows[0] for f in flagged(e, "label", lv)], int)
            out.update({"planted": int(bad.sum()), f"found{key}": int(bad[rows].sum()), f"false_rows{key}": int((~bad[rows]).sum())})
    elif kind == "drift":
        order = rng.permutation(n)
        tr, te = df.iloc[order[: int(0.7 * n)]], df.iloc[order[int(0.7 * n):]]
        hit = []
        if rate:
            te, hit = plant.shift(te, t, rate, 0.2, rng)
        e = examine(tr, t, te, task=task, seed=seed, checks=("drift",))
        got = {f.columns[0] for f in e.findings if f.sub == "column"}
        out.update(planted=len(hit), found=len(got & set(hit)), false_cols=len(got - set(hit)), overall="S:*" in e.by_id,
                   auc=e.drift["auc"])
    return out


if __name__ == "__main__":
    group, w, k = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    names = {"tune": list(TUNE), "report": list(REPORT), "synthetic": ["s0c", "s1c", "s2c", "s3c", "s0r", "s1r"]}[group]
    seeds = range(2) if group == "tune" else range(5)
    jobs = [(group, n, s, *sc) for s in seeds for n in names for sc in SCENARIOS]
    path = plant.ROOT / "results" / "checkpoints" / f"planted_{group}_{w}of{k}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    for p in path.parent.glob(f"planted_{group}_*.jsonl"):
        for line in p.read_text().splitlines():
            r = json.loads(line)
            done.add((r["group"], r["dataset"], r["seed"], r["kind"], r["how"], r["rate"]))
    with path.open("a") as f:
        for job in jobs[w::k]:
            if job in done:
                continue
            t0 = time.time()
            r = run(*job)
            r["seconds"] = round(time.time() - t0, 2)
            f.write(json.dumps(r) + "\n")
            f.flush()
    print("finished", flush=True)
