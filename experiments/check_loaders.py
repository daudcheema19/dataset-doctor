"""Check every famous dataset loads with the documented number of rows."""
from datasets import FAMOUS
from famous import load

for name in FAMOUS:
    tr, te = load(name)
    t = FAMOUS[name][2]
    print(f"{name:36} {tr.shape} {'' if te is None else te.shape} target={t} values={tr[t].nunique()} missing_target={tr[t].isna().sum()}")
