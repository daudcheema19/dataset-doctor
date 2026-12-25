"""JSON bridge used by the browser demo. Holds one session; every function takes and returns JSON strings."""
from __future__ import annotations

import json

import numpy as np

from .doctor import KINDS, Examination, Options, infer_task
from .modeling import METRICS, MODELS
from .report import fmt, fmt_change, html, method_lines
from .table import DoctorError, read_table

S: dict = {}
READ_ROWS = 100_000
PER_KIND = 400  # findings sent to the page per kind; bulk actions still cover all of them


def _dump(o):
    def fix(v):
        if isinstance(v, dict):
            return {k: fix(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [fix(x) for x in v]
        if isinstance(v, (np.integer, np.bool_)):
            return v.item()
        if isinstance(v, (float, np.floating)):
            return float(v) if np.isfinite(v) else None
        return v
    return json.dumps(fix(o))


def guard(fn):
    def run(*a, **k):
        try:
            return _dump(dict(ok=True, **fn(*a, **k)))
        except DoctorError as e:
            return _dump(dict(ok=False, error=str(e)))
        except MemoryError:
            return _dump(dict(ok=False, error="The browser ran out of memory. Try a smaller file, or the command line tool."))
    return run


@guard
def load(path, role="train"):
    t = read_table(path, max_rows=READ_ROWS)
    if role == "train":
        S.clear()
    S[role] = t
    cols = [dict(name=c, distinct=int(t.data[c].nunique()), task=infer_task(t.data[c]), numeric=t.data[c].dtype != object)
            for c in t.data.columns]
    return dict(rows=t.total_rows, read=len(t.data), columns=cols, guess=_guess(cols), notes=t.notes,
                preview=t.text.head(5).to_numpy().tolist())


def _guess(cols):
    names = {c["name"].lower(): c["name"] for c in cols}
    for k in ("target", "label", "class", "y", "outcome", "survived", "churn", "price", "quality", "cnt"):
        if k in names:
            return names[k]
    return cols[-1]["name"]


@guard
def forget_test():
    S.pop("test", None)
    return {}


@guard
def examine(options, progress=None):
    o = json.loads(options)
    say = (lambda m, p: progress(m, p)) if progress else None
    S["say"] = say
    e = Examination(S["train"], o["target"], S.get("test"), Options(
        task=o.get("task") or None, metric=o.get("metric") or None, model=o.get("model") or "boosting",
        max_model_rows=int(o.get("max_model_rows") or 2500), max_near_rows=5000, repeats=2, boot=300), say)
    S["exam"] = e
    kinds = {}
    for k in KINDS:
        fs = sorted((f for f in e.findings if f.kind == k),
                    key=lambda f: ({"info": 0, "strong": 1, "likely": 2, "possible": 3}[f.level], -f.strength))
        real = [f for f in fs if f.level != "info"]
        kinds[k] = dict(name=KINDS[k], total=len(real), ids=[f.id for f in real],
                        defaults=[f.id for f in fs if f.default],
                        items=[_item(e, f) for f in fs[:PER_KIND]])
    s = e.summary()
    return dict(summary=s, kinds=kinds, metrics=METRICS[e.task], method=method_lines(e), models=MODELS)


def _item(e, f):
    d = dict(id=f.id, sub=f.sub, level=f.level, title=f.title, why=f.why, actionable=f.actionable, n_rows=len(f.rows))
    if f.sub == "strong column":
        d["bars"] = [["This column alone", f.extra["alone"]], ["All other columns together", f.extra["rest"]]]
    if f.rows:
        d["table"] = _rows(e, f)
    return d


def _rows(e, f, most=6, width=9):
    """The rows behind a finding: differing columns first, then the ones most related to the target."""
    pos = f.rows[:most]
    sub = e.data.loc[pos]
    by = sorted(e.features, key=lambda c: -e.alone.get(c, 0))
    if len(pos) > 1:
        differ = [c for c in e.features if sub[c].astype(str).nunique() > 1]
        by = differ + [c for c in by if c not in differ]
    else:
        differ = []
    cols = [e.target] + by[:width]
    cells = []
    for r in pos:
        t = (e.test_table if e.is_test[r] else e.train_table).text
        cells.append([str(t[c].iloc[e.pos[r]])[:40] for c in cols])
    return dict(columns=cols, differ=[c in differ for c in cols], cells=cells,
                rows=[("test " if e.is_test[r] else "") + f"{int(e.row_numbers[r]):,}" for r in pos])


def _show(c, m):
    return dict(c, text=fmt(c["value"], m), range=f"{fmt(c['low'], m)} to {fmt(c['high'], m)}")


def _delta(c, m):
    return dict(c, text=fmt_change(c["value"], m), range=f"{fmt_change(c['low'], m).replace(' points', '')} to {fmt_change(c['high'], m)}")


@guard
def score(request, headline=None):
    o = json.loads(request)
    e = S["exam"]
    early = (lambda m, given, fixed, change: headline(_dump(dict(
        given=_show(given, m), fixed=_show(fixed, m), change=_delta(change, m))))) if headline else None
    r = e.score(o["accepted"], o.get("metric") or None, early)
    m = r["metric"]
    S["result"], S["accepted"] = r, o["accepted"]
    r = dict(r, given=_show(r["given"], m), fixed=_show(r["fixed"], m), change=_delta(r["change"], m),
             contributions={k: dict(_delta(v, m), name=KINDS[k]) for k, v in r["contributions"].items()},
             baseline_text=fmt(r["baseline"], m), cv_text=fmt(r["cv_on_train"], m), ceiling_text=fmt(r["label_ceiling"], m))
    return dict(result=r)


@guard
def export(what, drop_labels=False):
    e, acc = S["exam"], set(S["accepted"])
    if what == "report":
        return dict(text=html(e, acc, S["result"]))
    return dict(text=e.cleaned(acc, bool(drop_labels))[what].to_csv(index=False))
