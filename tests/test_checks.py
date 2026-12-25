import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import balanced_accuracy_score, r2_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import plant  # noqa: E402
from dataset_doctor import DoctorError, examine  # noqa: E402
from dataset_doctor.modeling import make_folds, metric_batch  # noqa: E402


@pytest.fixture(scope="module")
def clean():
    return plant.synthetic(0, rows=600)


def ids(e, kind, levels=("strong", "likely")):
    return [f for f in e.findings if f.kind == kind and f.level in levels]


def test_metrics_match_sklearn():
    rng = np.random.default_rng(0)
    y = rng.integers(3, size=300)
    P = rng.dirichlet(np.ones(3), 300).round(1) + 0.01 * np.eye(3)[y]
    w = rng.integers(0, 3, (4, 300))
    for b in range(4):
        rep = np.repeat(np.arange(300), w[b])
        yy, PP = y[rep], P[rep]
        want = np.mean([roc_auc_score(yy == c, PP[:, c]) for c in range(3)])
        assert metric_batch("auc", y, P, w)[b] == pytest.approx(want)
        assert metric_batch("balanced_accuracy", y, P, w)[b] == pytest.approx(balanced_accuracy_score(yy, PP.argmax(1)))
        t = y + 0.5
        assert metric_batch("r2", t, P[:, 0], w)[b] == pytest.approx(r2_score(t[rep], P[rep, 0]))


def test_folds_are_balanced():
    y = np.r_[np.zeros(83, int), np.ones(17, int)]
    f = make_folds(y, 5, 0)
    assert max(np.bincount(f)) - min(np.bincount(f)) <= 1
    assert set(np.bincount(f[y == 1])) <= {3, 4}


def test_clean_data_is_left_alone(clean):
    e = examine(clean, "y")
    assert not ids(e, "leakage") and not ids(e, "duplicate")
    r = e.score(set())
    assert r["given"] == r["fixed"] and r["change"]["value"] == 0


def test_leak_is_found_and_removed(clean):
    df = plant.leak(clean, "y", "classification", 0.02, np.random.default_rng(0))
    e = examine(df, "y")
    assert [f.columns for f in ids(e, "leakage")] == [["planted_leak"]]
    r, honest = e.score(), examine(clean, "y").score(set())
    assert r["given"]["value"] > 0.95
    assert abs(r["fixed"]["value"] - honest["given"]["value"]) < 0.04
    assert "planted_leak" not in e.cleaned()["train"]


def test_identifier_ordered_by_outcome(clean):
    df = clean.sort_values("y").reset_index(drop=True)
    df.insert(0, "row_id", np.arange(len(df)))
    e = examine(df, "y")
    assert "L:row_id" in e.defaults()
    assert e.score()["change"]["value"] < 0


def test_total_of_parts():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"a": rng.poisson(5, 300), "b": rng.poisson(50, 300), "c": rng.normal(size=300)}).astype(float)
    df["total"] = df.a + df.b
    e = examine(df, "total", task="regression")
    assert {f.columns[0] for f in e.findings if f.sub == "part of the target"} == {"a", "b"}


@pytest.mark.parametrize("how", ["exact", "jitter", "one"])
def test_copies_are_found(clean, how):
    df, src = plant.copies(clean, "y", 0.1, np.random.default_rng(0), how)
    e = examine(df, "y")
    found = {r for f in ids(e, "duplicate") for r in f.rows}
    truth = set(np.flatnonzero(pd.Series(src).duplicated(keep=False)))
    assert len(found & truth) / len(truth) > 0.9 and len(found - truth) <= 2


def test_coincidental_copies_are_not_blamed():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({c: rng.choice(list("ab"), 500) for c in "pqrs"})
    df["y"] = rng.choice(["u", "v"], 500)
    e = examine(df, "y")
    assert e.summary()["extra_copies"] > 400 and not ids(e, "duplicate")


def test_label_flips_and_scoring_keeps_every_row(clean):
    df, bad = plant.flip(clean, "y", "classification", 0.05, np.random.default_rng(0))
    e = examine(df, "y")
    rows = {f.rows[0] for f in e.findings if f.kind == "label"}
    assert len(rows & set(np.flatnonzero(bad))) / bad.sum() > 0.5
    r = e.score({f.id for f in e.findings if f.kind == "label"})
    assert r["n_scored_fixed"] == r["n_scored"] == len(df)
    assert r["label_ceiling"] > r["fixed"]["value"]


def test_train_test_mode(clean):
    rng = np.random.default_rng(0)
    tr, te = clean.iloc[:400].copy(), clean.iloc[400:].copy()
    te["x0"] += 5
    tr = pd.concat([tr, te.iloc[:50]])
    e = examine(tr, "y", te)
    assert "S:x0" in e.by_id and "S:x0" not in e.defaults()
    cross = [f for f in e.findings if f.extra.get("cross")]
    assert len(cross) == 50
    r = e.score()
    assert r["n_scored_fixed"] == r["n_scored"] == 200  # training copies go, the test set stays whole
    out = e.cleaned()
    assert len(out["test"]) == 200 and len(out["train"]) == 400
    assert not any(e.is_test[f.rows[0]] for f in e.findings if f.kind == "label")
    assert rng is not None


def test_contributions_add_up(clean):
    df = plant.leak(clean, "y", "classification", 0.1, np.random.default_rng(1))
    df, _ = plant.copies(df, "y", 0.3, np.random.default_rng(1))
    e = examine(df, "y")
    r = e.score()
    assert sum(v["value"] for v in r["contributions"].values()) == pytest.approx(r["change"]["value"], abs=1e-6)


def test_cleaned_keeps_original_text():
    from dataset_doctor import read_table
    rows = "\n".join(f"{i * 0.37:.3f},00{i % 7},{i * i % 83},{i ** 3 % 89},{'yes' if i % 3 else 'no'}" for i in range(100))
    e = examine(read_table(("a,code,b,c,y\n" + rows + "\n0.370,001,1,1,yes\n").encode()), "y")
    out = e.cleaned()["train"]
    assert out.code.iloc[1] == "001" and len(out) == 100


@pytest.mark.parametrize("df,target,msg", [
    (pd.DataFrame({"a": range(10), "y": [0, 1] * 5}), "y", "Too few"),
    (pd.DataFrame({"a": range(100), "y": 1}), "y", "only one value"),
    (pd.DataFrame({"a": range(100), "y": [f"n{i}" for i in range(100)]}), "y", "different values"),
    (pd.DataFrame({"a": range(100), "y": [0, 1] * 50}), "z", "no column")])
def test_friendly_errors(df, target, msg):
    with pytest.raises(DoctorError, match=msg):
        examine(df, target)


def test_odd_shapes():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"only": [np.nan] * 50 + list(rng.normal(size=50)), "y": ["rare"] * 2 + ["b"] * 98})
    examine(df, "y").score()
    examine(pd.DataFrame({"c": ["k"] * 60 + ["m"] * 40, "y": rng.normal(size=100)}), "y").score()


def test_big_data_is_sampled_with_copies_intact():
    df = plant.synthetic(1, rows=4000)
    df = pd.concat([df, df.iloc[:2000]], ignore_index=True)
    e = examine(df, "y", max_model_rows=1500, repeats=1)
    share = pd.Series(e._groups([f for f in e.findings if f.kind == "duplicate"], len(df))[e.sample]).duplicated(keep=False).mean()
    assert len(e.sample) <= 1500 and share == pytest.approx(4000 / 6000, abs=0.05)


def test_rare_class_survives_sampling_and_is_weighted_back():
    rng = np.random.default_rng(0)
    n = 20_000
    y = np.zeros(n, int)
    y[:60] = 1
    df = pd.DataFrame(rng.normal(size=(n, 4)), columns=list("abcd"))
    df["a"] += 3 * y
    df["y"] = y
    e = examine(df, "y", max_model_rows=2000, repeats=1, boot=50)
    assert (e.ys == 1).sum() == 60 and len(e.sample) <= 2000
    assert e.weight[e.ys == 1].sum() / e.weight.sum() == pytest.approx(60 / n, rel=0.05)
    r = e.score(set())
    assert r["metric"] == "auc" and r["given"]["value"] > 0.85
    assert e.score(set(), "accuracy")["baseline"] == pytest.approx(1 - 60 / n, abs=1e-3)


def test_huge_identical_group_keeps_its_weight():
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.normal(size=(6000, 4)), columns=list("abcd"))
    df["y"] = np.where(rng.random(6000) < 0.4, "p", "q")
    one = df.iloc[[0]].assign(y="p")
    df = pd.concat([df] + [one] * 6000, ignore_index=True)
    e = examine(df, "y", max_model_rows=1500, repeats=1, boot=50, checks=("duplicate",))
    r = e.score(metric="accuracy")
    assert r["given"]["value"] > 0.7  # half of the rows are one record the model has memorised
    assert r["fixed"]["value"] < 0.62  # what is left is noise
    assert (e.weight / e.weight.sum())[e.thinned > 1].sum() == pytest.approx(0.5, abs=0.01)
