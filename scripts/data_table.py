"""Write DATA.md from the dataset lists and the metadata saved by download.py."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
from datasets import FAMOUS, REPORT, TUNE  # noqa: E402

RAW = ROOT / "data" / "raw"


def meta(did):
    return json.loads((RAW / f"openml_{did}.json").read_text())


L = ["# Data sources", "", "Downloaded by `scripts/download.py`; not redistributed here except the samples listed in "
     "`demo/samples/SOURCES.md`. Licences are as stated by the source. OpenML's \"Public\" is the uploader's label, not a "
     "formal licence.", ""]
for title, group in (("Used to tune thresholds", TUNE), ("Used to report planted-problem results", REPORT)):
    L += [f"## {title}", "", "| Dataset | OpenML id | Licence |", "|---|---|---|"]
    L += [f"| {n} | [{i}](https://www.openml.org/d/{i}) | {meta(i)['licence']} |" for n, (i, _) in group.items()] + [""]
L += ["## Famous datasets", "", "| Dataset | Source | Licence |", "|---|---|---|"]
for n, (src, i, _, _) in FAMOUS.items():
    if src == "uci":
        extra = " (files from the Internet Archive's copy of kdd.ics.uci.edu)" if i == 130 else ""
        L.append(f"| {n} | [UCI {i}](https://archive.ics.uci.edu/dataset/{i}){extra} | CC BY 4.0 |")
    else:
        L.append(f"| {n} | [OpenML {i}](https://www.openml.org/d/{i}) | {meta(i)['licence']} |")
(ROOT / "DATA.md").write_text("\n".join(L) + "\n")
