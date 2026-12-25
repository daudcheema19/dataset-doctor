"""Command line: dataset-doctor data.csv --target y [--test test.csv]"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .doctor import KINDS, examine
from .modeling import METRICS, MODELS
from .report import fmt, fmt_change, headline, html, to_dict
from .table import DoctorError, read_table


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="dataset-doctor", description="Find out how much of a model's score is real.")
    ap.add_argument("csv")
    ap.add_argument("--target", required=True, help="column to predict")
    ap.add_argument("--test", help="optional second CSV used as the test set")
    ap.add_argument("--task", choices=["classification", "regression"])
    ap.add_argument("--metric", choices=[m for g in METRICS.values() for m in g])
    ap.add_argument("--model", choices=list(MODELS), default="boosting")
    ap.add_argument("--max-model-rows", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reject", action="append", default=[], metavar="ID", help="untick a finding, e.g. L:column or D:3 (repeatable)")
    ap.add_argument("--accept", action="append", default=[], metavar="ID", help="tick a finding")
    ap.add_argument("--ignore", action="append", default=[], choices=list(KINDS), help="untick a whole kind of finding")
    ap.add_argument("--report", help="write an HTML report here")
    ap.add_argument("--json", help="write all findings as JSON here")
    ap.add_argument("--clean", help="write a cleaned CSV here (a test file gets _test added to the name)")
    ap.add_argument("--drop-labels", action="store_true", help="also drop accepted label suspects from the cleaned training CSV")
    ap.add_argument("--show", type=int, default=5, help="findings to print per kind")
    a = ap.parse_args(argv)
    try:
        exam = examine(read_table(a.csv), a.target, read_table(a.test) if a.test else None, task=a.task, metric=a.metric,
                       model=a.model, max_model_rows=a.max_model_rows, seed=a.seed)
        unknown = [i for i in a.accept + a.reject if i not in exam.by_id]
        if unknown:
            raise DoctorError(f"No such finding: {', '.join(unknown)}")
        ids = {i for i in exam.defaults() if exam.by_id[i].kind not in a.ignore} - set(a.reject) | set(a.accept)
        res = exam.score(ids)
    except (DoctorError, OSError) as e:
        print(f"dataset-doctor: {e}", file=sys.stderr)
        return 2
    m = res["metric"]
    print(headline(res))
    print(f"Change: {fmt_change(res['change']['value'], m)} "
          f"[{fmt_change(res['change']['low'], m)} to {fmt_change(res['change']['high'], m)}]")
    for k, v in res["contributions"].items():
        print(f"  {KINDS[k]:<16} {fmt_change(v['value'], m)}")
    if res["cv_on_train"] is not None:
        print(f"Cross-validation on the training file: {fmt(res['cv_on_train'], m)}")
    for k, name in KINDS.items():
        fs = [f for f in exam.findings if f.kind == k]
        print(f"\n{name}: {sum(f.level != 'info' for f in fs)} finding(s), {sum(f.id in ids for f in fs)} accepted")
        for f in fs[: a.show]:
            print(f"  [{'x' if f.id in ids else ' '}] {f.id}  ({f.level}) {f.title}. {f.why}")
    for n in exam.notes:
        print(f"note: {n}")
    if a.report:
        Path(a.report).write_text(html(exam, ids, res), encoding="utf-8")
    if a.json:
        Path(a.json).write_text(json.dumps(to_dict(exam, ids, res), indent=1), encoding="utf-8")
    if a.clean:
        out = Path(a.clean)
        for key, df in exam.cleaned(ids, a.drop_labels).items():
            df.to_csv(out if key == "train" else out.with_name(f"{out.stem}_test{out.suffix}"), index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
