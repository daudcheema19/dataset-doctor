"""Turn planted-run checkpoints into the tables used in the write-up. usage: summarise.py {tune|report|synthetic}"""
import json
import sys

import numpy as np
import pandas as pd

from plant import ROOT

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)
group = sys.argv[1]
rows = [json.loads(x) for p in sorted((ROOT / "results/checkpoints").glob(f"planted_{group}_*.jsonl")) for x in p.read_text().splitlines()]
d = pd.DataFrame(rows).drop_duplicates(["dataset", "seed", "kind", "how", "rate"])
d.drop(columns="seconds").sort_values(["dataset", "seed", "kind", "how", "rate"]).to_json(
    ROOT / "results" / f"planted_{group}.jsonl", orient="records", lines=True)
out = {}


def ratio(x, a, b):
    return x[a].sum() / x[b].sum() if x[b].sum() else np.nan


L = d[d.kind == "leakage"].copy()
L["caught"], L["mentioned"] = L.level.isin(["strong", "likely"]), L.level != "missed"
L["false"] = L.others.map(len) / L.d
out["leakage"] = L.groupby(["task", "how", "rate"]).agg(runs=("d", "size"), caught=("caught", "mean"), mentioned=("mentioned", "mean"),
                                                        other_columns_flagged=("false", "mean"))
L["worth"] = pd.cut(L.inflation, [-1, 0.01, 0.05, 0.15, 1], labels=["under 1 point", "1 to 5", "5 to 15", "over 15"])
out["leakage by how much it inflates the score"] = L.groupby(["task", "worth"], observed=True).agg(
    runs=("d", "size"), caught=("caught", "mean"), mentioned=("mentioned", "mean"))
D = d[d.kind == "duplicate"]
out["duplicate"] = D.groupby(["how", "rate"]).apply(lambda x: pd.Series(dict(
    runs=len(x), found=(x.found / x.planted).mean(), worst_dataset=(x.found / x.planted).groupby(x.dataset).mean().min(),
    false_rows=(x.false_rows / x.rows).mean())), include_groups=False)
Y = d[d.kind == "label"]
out["label"] = Y.groupby(["task", "rate"]).apply(lambda x: pd.Series(dict(
    runs=len(x), found=(x.found / x.planted).mean(), precision=ratio(x.assign(f=x.found + x.false_rows), "found", "f"),
    false_rows=(x.false_rows / (x.n - x.planted)).mean(), found_any=(x.found_any / x.planted).mean(),
    false_any=(x.false_rows_any / (x.n - x.planted)).mean())), include_groups=False)
S = d[d.kind == "drift"]
out["drift"] = S.groupby("rate").apply(lambda x: pd.Series(dict(
    runs=len(x), overall=x.overall.astype(float).mean(), columns_found=ratio(x, "found", "planted"),
    false_cols=(x.false_cols / (x.d - x.planted)).mean())), include_groups=False)
U = d[d.kind == "untouched"].copy()
U["leaks"] = U.leak_cols.map(len)
for c in ("exact_rows", "near_rows", "any_identical_rows", "label_rows", "label_rows_any"):
    U[c] = U[c] / U.n
out["untouched"] = U.groupby(["task", "dataset"])[["leaks", "exact_rows", "near_rows", "any_identical_rows", "label_rows", "label_rows_any"]].mean()
text = "\n\n".join(f"## {k}\n{v.round(3).to_string()}" for k, v in out.items())
(ROOT / "results" / f"planted_{group}.txt").write_text(text + "\n")
print(text)
print("\nuntouched, columns flagged:", {n: sorted({c for x in g.leak_cols for c in x}) for n, g in U.groupby("dataset") if g.leaks.sum()})
