"""The browser bridge, run natively."""
import json
from pathlib import Path

import pytest

from dataset_doctor import web

SAMPLES = Path(__file__).resolve().parents[1] / "demo" / "samples"


def call(fn, *a):
    out = json.loads(fn(*a))
    assert out["ok"], out.get("error")
    return out


def test_sample_with_known_faults():
    d = call(web.load, str(SAMPLES / "planted.csv"))
    assert d["guess"] == "outcome" and d["rows"] == 1150
    heard, early = [], []
    e = call(web.examine, json.dumps({"target": "outcome"}), lambda m, p: heard.append(m))
    ids = sum([k["defaults"] for k in e["kinds"].values()], [])
    assert "L:inspector_code" in ids and e["kinds"]["duplicate"]["total"] == 150 and heard
    r = call(web.score, json.dumps({"accepted": ids}), early.append)["result"]
    assert json.loads(early[0])["fixed"]["text"] == r["fixed"]["text"]
    assert float(r["given"]["text"][:-1]) - float(r["fixed"]["text"][:-1]) > 10
    assert len(call(web.export, "train")["text"].splitlines()) == 1001
    assert "Dataset doctor report" in call(web.export, "report")["text"]


def test_errors_are_messages(tmp_path):
    p = tmp_path / "x.csv"
    p.write_text("a,b\n1,2\n")
    assert json.loads(web.load(str(p)))["ok"]
    out = json.loads(web.examine(json.dumps({"target": "b"})))
    assert not out["ok"] and "Too few" in out["error"]


@pytest.mark.parametrize("name,target", [("cars.csv", "class")])
def test_clean_sample_has_nothing_ticked(name, target):
    call(web.load, str(SAMPLES / name))
    e = call(web.examine, json.dumps({"target": target}))
    assert not any(k["defaults"] for k in e["kinds"].values())
