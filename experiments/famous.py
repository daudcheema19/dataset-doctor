"""Load and examine every dataset in FAMOUS. Resumable.

usage: python experiments/famous.py run WORKER WORKERS | python experiments/famous.py table
"""
import gzip
import io
import json
import sys
import time
import zipfile

import numpy as np
import pandas as pd

from datasets import FAMOUS
from plant import ROOT, RAW

OUT = ROOT / "results" / "famous"


def _names(text):
    return text.split()


def load(name):
    """Return (train, test or None). Column names follow each dataset's documentation."""
    src, did, target, _ = FAMOUS[name]
    U = RAW / f"uci_{did}"
    csv = dict(skipinitialspace=True, na_values=["?"])
    if src == "openml":
        df = pd.read_parquet(RAW / f"openml_{did}.pq")
        for c in df.columns:
            if isinstance(df[c].dtype, pd.CategoricalDtype):
                s = df[c].astype(object)
                num = pd.to_numeric(s, errors="coerce")
                df[c] = num if num.notna().sum() == s.notna().sum() else s
        return df, None
    if name == "adult":
        cols = _names("age workclass fnlwgt education education_num marital_status occupation relationship race sex "
                      "capital_gain capital_loss hours_per_week native_country income")
        tr = pd.read_csv(U / "adult.data", names=cols, **csv)
        te = pd.read_csv(U / "adult.test", names=cols, skiprows=1, **csv)
        te["income"] = te.income.str.rstrip(".")
        return tr, te
    if name == "iris":
        return pd.read_csv(U / "iris.data", names=_names("sepal_length sepal_width petal_length petal_width class")), None
    if name == "mushroom":
        cols = _names("class cap_shape cap_surface cap_color bruises odor gill_attachment gill_spacing gill_size gill_color "
                      "stalk_shape stalk_root stalk_surface_above_ring stalk_surface_below_ring stalk_color_above_ring "
                      "stalk_color_below_ring veil_type veil_color ring_number ring_type spore_print_color population habitat")
        return pd.read_csv(U / "agaricus-lepiota.data", names=cols, **csv), None
    if name == "breast-cancer-wisconsin-original":
        cols = _names("id clump_thickness cell_size cell_shape adhesion epithelial_size bare_nuclei bland_chromatin "
                      "normal_nucleoli mitoses class")
        return pd.read_csv(U / "breast-cancer-wisconsin.data", names=cols, **csv), None
    if name == "breast-cancer-wisconsin-diagnostic":
        base = _names("radius texture perimeter area smoothness compactness concavity concave_points symmetry fractal_dimension")
        cols = ["id", "diagnosis"] + [f"{b}_{s}" for s in ("mean", "se", "worst") for b in base]
        return pd.read_csv(U / "wdbc.data", names=cols), None
    if name == "heart-disease-cleveland":
        cols = _names("age sex cp trestbps chol fbs restecg thalach exang oldpeak slope ca thal num")
        df = pd.read_csv(U / "processed.cleveland.data", names=cols, **csv)
        df["num"] = np.where(df.num > 0, "disease", "none")  # the usual two-class version
        return df, None
    if name.startswith("wine-quality"):
        return pd.read_csv(U / f"winequality-{name.split('-')[-1]}.csv", sep=";"), None
    if name == "bank-marketing":
        with zipfile.ZipFile(U / "bank.zip") as z:
            return pd.read_csv(io.BytesIO(z.read("bank-full.csv")), sep=";"), None
    if name == "german-credit":
        cols = _names("checking_status duration credit_history purpose credit_amount savings employment installment_rate "
                      "personal_status other_parties residence_since property age other_installments housing existing_credits "
                      "job dependents telephone foreign_worker class")
        df = pd.read_csv(U / "german.data", sep=" ", names=cols)
        df["class"] = df["class"].map({1: "good", 2: "bad"})
        return df, None
    if name == "spambase":
        names = [ln.split(":")[0] for ln in (U / "spambase.names").read_text(errors="replace").splitlines()
                 if ":" in ln and ln.startswith(("word_", "char_", "capital_"))]
        return pd.read_csv(U / "spambase.data", names=names + ["class"]), None
    if name == "covertype":
        cols = (_names("elevation aspect slope horiz_hydro vert_hydro horiz_road hillshade_9am hillshade_noon hillshade_3pm "
                       "horiz_fire") + [f"wilderness_{i}" for i in range(1, 5)] + [f"soil_{i}" for i in range(1, 41)] + ["cover_type"])
        return pd.read_csv(U / "covtype.data.gz", names=cols), None
    if name == "bike-sharing-hourly":
        return pd.read_csv(U / "hour.csv"), None
    if name == "credit-default-taiwan":
        df = pd.read_excel(U / "default of credit card clients.xls", header=1)
        return df.rename(columns={"default payment next month": "default"}), None
    if name == "kdd-cup-99":
        cols = [ln.split(":")[0] for ln in (U / "kddcup.names").read_text().splitlines()[1:] if ":" in ln] + ["label"]

        def read(f):
            df = pd.read_csv(io.BytesIO(gzip.decompress((RAW / "kdd99" / f).read_bytes())), names=cols)
            df["label"] = np.where(df.label == "normal.", "normal", "attack")  # the usual two-class version
            return df
        return read("kddcup.data_10_percent.gz"), read("corrected.gz")
    if name == "student-performance":
        with zipfile.ZipFile(U / "student.zip") as z:
            return pd.read_csv(io.BytesIO(z.read("student-por.csv")), sep=";"), None
    if name == "concrete-strength":
        df = pd.read_excel(U / "Concrete_Data.xls")
        df.columns = _names("cement slag fly_ash water superplasticizer coarse_aggregate fine_aggregate age strength")
        return df, None
    if name == "abalone":
        return pd.read_csv(U / "abalone.data", names=_names("sex length diameter height whole_weight shucked_weight "
                                                            "viscera_weight shell_weight rings")), None
    if name == "car-evaluation":
        return pd.read_csv(U / "car.data", names=_names("buying maint doors persons lug_boot safety class")), None
    raise KeyError(name)


def examine_one(name):
    from dataset_doctor import examine
    from dataset_doctor.doctor import Finding
    from dataset_doctor.report import html
    from review import REVIEW
    _, _, target, task = FAMOUS[name]
    t0 = time.time()
    tr, te = load(name)
    if not pd.api.types.is_numeric_dtype(tr[target]) or task == "classification":
        for df in (tr, te):
            if df is not None:
                df[target] = df[target].map(lambda v: f"{v:g}" if isinstance(v, (int, float, np.number)) else str(v))
    e = examine(tr, target, te, task=task)
    res = e.score()
    leaks, copies, reason = REVIEW[name]
    accepted = {f"L:{c}" for c in leaks} | {f.id for f in e.findings if f.kind == "duplicate" and f.default
                                           and (copies == "all" or copies == f.sub)}
    drop = [c for c in leaks if f"L:{c}" not in e.by_id]
    for c in drop:  # columns the tool did not list at all
        e.findings.append(Finding(f"L:{c}", "leakage", "added in review", "info", c, reason, columns=[c]))
        e.by_id[f"L:{c}"] = e.findings[-1]
    reviewed = e.score(accepted)
    for c in drop:
        e.findings.remove(e.by_id.pop(f"L:{c}"))
    all_of = {k: e.score({f.id for f in e.findings if f.kind == k and f.default})["change"] for k in ("leakage", "duplicate", "label")
              if any(f.kind == k and f.default for f in e.findings)}
    groups = {}
    for f in e.findings:
        g = groups.setdefault(f"{f.kind}/{f.sub}/{f.level}", dict(findings=0, rows=0, examples=[]))
        g["findings"] += 1
        g["rows"] += len(f.rows)
        if len(g["examples"]) < 8 or f.kind in ("leakage", "drift"):
            g["examples"].append(dict(id=f.id, title=f.title, why=f.why, rows=[int(e.row_numbers[r]) for r in f.rows[:6]]))
    s = e.summary()
    s.pop("classes")
    dup = [f for f in e.findings if f.kind == "duplicate"]
    s["extra_copies_flagged"] = sum(len(f.rows) - 1 for f in dup if f.default)
    s["conflicting_groups"] = sum(f.extra["conflict"] for f in dup if f.sub == "exact")
    s["cross_groups"] = sum(f.extra["cross"] for f in dup)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.html").write_text(html(e, result=res, limit=50))
    (OUT / f"{name}.json").write_text(json.dumps(dict(name=name, summary=s, result=res, reviewed=reviewed, review=reason, alone=all_of, groups=groups,
                                                      strongest_columns=sorted(e.alone.items(), key=lambda kv: -kv[1])[:5],
                                                      ), indent=1))
    print(name, round(time.time() - t0, 1), "s", flush=True)


def table():
    from dataset_doctor.report import fmt, fmt_change
    lines = ["| Dataset | Rows | Metric | Baseline | As given | Tool's suggestions | After review | Leaks | Copies |",
             "|---|---|---|---|---|---|---|---|---|"]
    for name in FAMOUS:
        d = json.loads((OUT / f"{name}.json").read_text())
        r, v, s, m = d["result"], d["reviewed"], d["summary"], d["result"]["metric"]
        c = {k: fmt_change(x["value"], m).replace(" points", "") for k, x in v["contributions"].items()}
        iv = lambda x: f"{fmt(x['value'], m)} ({fmt(x['low'], m)} to {fmt(x['high'], m)})"  # noqa: E731
        lines.append(f"| {name} | {s['rows']:,} | {r['metric_name']} | {fmt(r['baseline'], m)} | {iv(r['given'])} | "
                     f"{fmt(r['fixed']['value'], m)} | {iv(v['fixed'])} | {c.get('leakage', '')} | {c.get('duplicate', '')} |")
    text = "\n".join(lines) + "\n"
    (ROOT / "results" / "famous.md").write_text(text)
    print(text)


if __name__ == "__main__":
    if sys.argv[1] == "table":
        table()
    else:
        w, k = int(sys.argv[2]), int(sys.argv[3])
        for name in list(FAMOUS)[w::k]:
            if not (OUT / f"{name}.json").exists():
                examine_one(name)
