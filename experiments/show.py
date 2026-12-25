"""Print one famous dataset's findings for checking by hand. usage: show.py NAME..."""
import json
import sys

from plant import ROOT

for n in sys.argv[1:]:
    d = json.loads((ROOT / "results/famous" / f"{n}.json").read_text())
    s, r = d["summary"], d["result"]
    f = lambda v: f"{v['value']:.3f} [{v['low']:.3f},{v['high']:.3f}]"  # noqa: E731
    print(f"=== {n} {s['rows']} rows, {r['metric']} base {r['baseline']:.3f} given {f(r['given'])} fixed {f(r['fixed'])}",
          {k: f(v) for k, v in r["contributions"].items()}, "cv", r["cv_on_train"])
    print("   extra copies", s["extra_copies"], "expected", s["expected_copies"], "flagged", s["extra_copies_flagged"], "conflict",
          s["conflicting_groups"], "cross", s["cross_groups"], "drift", s["drift_auc"], [x for x in s["notes"]][:4])
    print("   alone", [(a, round(b, 2)) for a, b in d["strongest_columns"]])
    for k, g in d["groups"].items():
        show = 8 if k.startswith(("leak", "drift")) else 2
        print("  ", k, g["findings"], "findings", g["rows"], "rows")
        for e in g["examples"][:show]:
            print("       ", e["title"], "|", e["why"][:150], e["rows"][:4])
