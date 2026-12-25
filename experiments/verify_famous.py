"""Checks made by hand on the notable findings, as code. Writes results/verify_famous.txt."""
import numpy as np
import pandas as pd

from famous import load
from plant import ROOT

out = []


def say(*a):
    out.append(" ".join(str(x) for x in a))
    print(out[-1], flush=True)


def groups(df, target):
    f = [c for c in df.columns if c != target]
    g = df.groupby(f, dropna=False)[target]
    n = g.size()
    return n[n > 1], g.nunique()[n > 1]


rng = np.random.default_rng(0)
for name in ("wine-quality-red", "wine-quality-white"):
    df, _ = load(name)
    n, k = groups(df, "quality")
    p = df.quality.value_counts(normalize=True)
    chance = np.mean([(p**m).sum() for m in n])
    gap = [np.diff(np.sort(i)).min() for i in df.groupby(list(df.columns[:-1])).indices.values() if len(i) > 1]
    say(f"{name}: {len(df)} rows, {len(df) - len(df.drop_duplicates(df.columns[:-1]))} extra copies in {len(n)} groups; "
        f"rating agrees inside {int((k == 1).sum())} groups ({chance * len(n):.0f} expected if ratings were independent); "
        f"{np.mean(np.array(gap) == 1):.0%} of groups have copies on adjacent lines")

df, _ = load("heart-disease-comprehensive")
n, k = groups(df, "target")
say(f"heart-disease-comprehensive: {int((n - 1).sum())} extra copies in {len(n)} groups, sizes {n.value_counts().to_dict()}, target agrees in {int((k == 1).sum())}")
i = np.array([v for v in df.groupby(list(df.columns[:-1])).indices.values() if len(v) == 2])
say(f"  second copies sit in file rows {i.max(1).min() + 1} to {i.max(1).max() + 1}; "
    f"{(i.max(1) >= 920).mean():.0%} are in the last 270 rows, the size of the Statlog heart file")

df, _ = load("spambase")
n, k = groups(df, "class")
say(f"spambase: {int((n - 1).sum())} extra copies in {len(n)} groups, largest {n.max()}, target agrees in {int((k == 1).sum())}")

df, _ = load("titanic")
b = df.boat.notna()
s = df.survived.astype(float)
say(f"titanic: with a lifeboat number {b.sum()} people, {s[b].mean():.1%} survived; without {(~b).sum()}, {s[~b].mean():.1%} survived")
d = df.body.notna()
say(f"  with a body number {d.sum()} people, {s[d].mean():.1%} survived")

df, _ = load("bike-sharing-hourly")
say("bike-sharing: casual + registered equals cnt in", f"{(df.casual + df.registered == df.cnt).mean():.1%} of rows")

tr, te = load("kdd-cup-99")
f = [c for c in tr.columns if c != "label"]
h = lambda d: pd.util.hash_pandas_object(d[f].astype(str), index=False)  # noqa: E731
a, b = h(tr), h(te)
say(f"kdd-cup-99: {1 - a.nunique() / len(a):.1%} of training rows and {1 - b.nunique() / len(b):.1%} of test rows repeat an earlier row in the same file; "
    f"{b.isin(a).mean():.1%} of test rows also occur in training")

df, _ = load("credit-card-fraud")
n = df.duplicated([c for c in df.columns if c != "Class"], keep="first")
say(f"credit-card-fraud: {int(n.sum())} extra copies, of which {int((df.Class.astype(str)[n].str.strip(chr(39)) == '1').sum())} are fraud; columns {list(df.columns)[:3]}...")

df, _ = load("concrete-strength")
mix = [c for c in df.columns if c not in ("age", "strength")]
g = df.groupby(mix).ngroup()
size = g.value_counts()
say(f"concrete: {len(df)} rows from {g.nunique()} mixes; {size[g].gt(1).mean():.1%} of rows share a mix with another row; "
    f"{int(df.duplicated(mix + ['age']).sum())} rows repeat mix and age")

df, _ = load("diamonds")
c = df.columns.tolist()
n, k = groups(df, "price")
say(f"diamonds: {int((n - 1).sum())} rows repeat every feature ({int(df.duplicated().sum())} repeat the price as well); columns {c}")

df, _ = load("student-performance")
say(f"student-performance: correlation of G3 with G2 {df.G3.corr(df.G2):.3f}, with G1 {df.G3.corr(df.G1):.3f}")

(ROOT / "results" / "verify_famous.txt").write_text("\n".join(out) + "\n")
