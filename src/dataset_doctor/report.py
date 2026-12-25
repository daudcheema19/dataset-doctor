"""A self-contained HTML report and a JSON-ready dictionary."""
from __future__ import annotations

from html import escape

from .doctor import KINDS, Examination

CSS = """body{font:16px/1.5 system-ui,sans-serif;max-width:60rem;margin:2rem auto;padding:0 1rem;color:#1d2b26}
h1,h2{color:#1f4a3d}table{border-collapse:collapse;width:100%;font-size:.9rem;margin:.5rem 0 1.5rem}
td,th{border-bottom:1px solid #c9c4ae;padding:.35rem .5rem;text-align:left;vertical-align:top}
.big{font-size:1.5rem;font-weight:700}.muted{color:#55625b}.wrap{overflow-x:auto}"""


def fmt(v, metric):
    if v is None or v != v:
        return "n/a"
    if metric in ("accuracy", "balanced_accuracy"):
        return f"{100 * v:.1f}%"
    return f"{v + 0.0 if abs(v) >= 5e-4 else 0:.3f}" if metric in ("auc", "r2") else f"{v:,.4g}"


def fmt_change(v, metric):
    if metric in ("accuracy", "balanced_accuracy"):
        s = f"{100 * v:+.1f} points"
    else:
        s = f"{v:+.3f}" if metric in ("auc", "r2") else f"{v:+,.4g}"
    s = s.replace("-", "\u2212")
    return s[1:] if v == 0 or not s.strip("+\u22120. points") else s


def headline(res) -> str:
    m = res["metric"]
    g, f = res["given"], res["fixed"]
    return (f"{res['metric_name']} as given: {fmt(g['value'], m)} [{fmt(g['low'], m)} to {fmt(g['high'], m)}]. "
            f"After the accepted fixes: {fmt(f['value'], m)} [{fmt(f['low'], m)} to {fmt(f['high'], m)}]. "
            f"Trivial baseline: {fmt(res['baseline'], m)}.")


METHOD = [
    "Scores as given come from {how}. The same splits are used before and after the fixes, so the difference is not split noise.",
    "Suspected leaks are left out of the model. Whether a strong column is a leak depends on when its value is known, which only you can say.",
    "Duplicate groups are reduced to one copy, so no row is scored by a model that has seen its copy. No distinct row is removed from scoring.",
    "Rows with suspect labels are left out of training only and are still scored against their original label. Removing them from the test "
    "would raise the score automatically, because they were picked for being rows the model gets wrong. In cross-validation, "
    "a suspect is left out of a fold's training rows only if models that never saw that fold also suspect it.",
    "Contributions are Shapley values: the average effect of a fix over every order in which the fixes could be applied.",
    "Intervals are 95% bootstrap intervals over rows (whole duplicate groups at a time) and over the repeated splits. They do not cover the "
    "effect of collecting a different training set, so the real uncertainty is somewhat larger.",
]


def method_lines(exam: Examination) -> list[str]:
    s = exam.summary()
    how = ("a model trained on the training file and scored on the test file" if exam.has_test else
           f"5-fold cross-validation, repeated {s['repeats']} times")
    return [m.format(how=f"{how} ({s['model']})") for m in METHOD]


def to_dict(exam: Examination, accepted=None, result=None, max_rows=20) -> dict:
    accepted = exam.defaults() if accepted is None else set(accepted)
    result = result or exam.score(accepted)
    return dict(target=exam.target, summary=exam.summary(), result=result, headline=headline(result), method=method_lines(exam),
                findings=[dict(id=f.id, kind=f.kind, sub=f.sub, level=f.level, title=f.title, why=f.why, columns=f.columns,
                               rows=[_where(exam, r) for r in f.rows[:max_rows]], n_rows=len(f.rows),
                               accepted=f.id in accepted) for f in exam.findings])


def _where(exam, r):
    return ("test " if exam.is_test[r] else "") + str(int(exam.row_numbers[r]))


def html(exam: Examination, accepted=None, result=None, limit=200) -> str:
    d = to_dict(exam, accepted, result)
    r, s, m = d["result"], d["summary"], d["result"]["metric"]
    e = lambda x: escape(str(x))  # noqa: E731
    p = [f"<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content='width=device-width'>"
         f"<title>Dataset doctor report</title><style>{CSS}</style><h1>Dataset doctor report</h1>",
         f"<p class=muted>Target: {e(exam.target)}. {s['rows']:,} rows, {s['features']} features, {e(s['model'])}.</p>",
         f"<p class=big>{fmt(r['given']['value'], m)} as given, {fmt(r['fixed']['value'], m)} after the accepted fixes</p>",
         f"<p>{e(d['headline'])} Change: {fmt_change(r['change']['value'], m)} "
         f"[{fmt_change(r['change']['low'], m)} to {fmt_change(r['change']['high'], m)}].</p>"]
    if r["contributions"]:
        p.append("<h2>What caused the change</h2><table><tr><th>Problem<th>Contribution<th>95% interval")
        p += [f"<tr><td>{KINDS[k]}<td>{fmt_change(v['value'], m)}<td>{fmt_change(v['low'], m)} to {fmt_change(v['high'], m)}"
              for k, v in r["contributions"].items()]
        p.append("</table>")
    if r["cv_on_train"] is not None:
        p.append(f"<p>Cross-validation on the training file alone gives {fmt(r['cv_on_train'], m)}.</p>")
    if r["label_ceiling"] is not None:
        p.append(f"<p>If every accepted label finding really is wrong and were corrected, the score would read at most about "
                 f"{fmt(r['label_ceiling'], m)}. That is an upper limit, not a result: only rows the model disagrees with were looked at.</p>")
    p.append("<h2>Findings</h2><p>These are suspicions for a person to judge. 'Accepted' marks the ones applied to the score above.</p>")
    for k, name in KINDS.items():
        fs = [f for f in d["findings"] if f["kind"] == k]
        p.append(f"<h3>{name}: {len(fs)}</h3>")
        if fs:
            p.append("<div class=wrap><table><tr><th>Accepted<th>How sure<th>Finding<th>Why<th>Data rows")
            p += [f"<tr><td>{'yes' if f['accepted'] else 'no'}<td>{f['level']}<td>{e(f['title'])}<td>{e(f['why'])}"
                  f"<td>{e(', '.join(f['rows']))}{'...' if f['n_rows'] > len(f['rows']) else ''}" for f in fs[:limit]]
            p.append("</table></div>")
            if len(fs) > limit:
                p.append(f"<p class=muted>{len(fs) - limit:,} more not shown.</p>")
    p.append("<h2>Method</h2><ul>" + "".join(f"<li>{e(x)}" for x in d["method"]) + "</ul>")
    if s["notes"]:
        p.append("<h2>Notes on the file</h2><ul>" + "".join(f"<li>{e(x)}" for x in s["notes"]) + "</ul>")
    return "".join(p)
