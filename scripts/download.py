"""Download the public datasets into data/raw (not committed). Safe to re-run.

usage: python scripts/download.py [tune] [report] [famous]
"""
import io
import json
import sys
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
from datasets import FAMOUS, REPORT, TUNE  # noqa: E402

RAW = ROOT / "data" / "raw"
UCI = {
    2: "adult", 53: "iris", 73: "mushroom", 15: "breast+cancer+wisconsin+original",
    17: "breast+cancer+wisconsin+diagnostic", 45: "heart+disease", 186: "wine+quality",
    222: "bank+marketing", 144: "statlog+german+credit+data", 94: "spambase", 31: "covertype",
    275: "bike+sharing+dataset", 350: "default+of+credit+card+clients", 130: "kdd+cup+1999+data",
    320: "student+performance", 165: "concrete+compressive+strength", 1: "abalone", 19: "car+evaluation",
}


def fetch(url):
    with urllib.request.urlopen(url, timeout=300) as r:
        return r.read()


def openml(did):
    out = RAW / f"openml_{did}.pq"
    if not out.exists():
        d = json.loads(fetch(f"https://www.openml.org/api/v1/json/data/{did}"))["data_set_description"]
        out.with_suffix(".json").write_text(json.dumps(
            {k: d.get(k) for k in ("name", "version", "licence", "default_target_attribute", "url", "citation")}))
        bucket = f"https://data.openml.org/datasets/{int(did) // 10000:04d}/{int(did):04d}/dataset_{did}.pq"
        out.write_bytes(fetch(bucket))
    return f"openml {did}: {out.stat().st_size / 1e6:.2f} MB"


def kdd99(out):
    """The UCI zip holds empty links and kdd.ics.uci.edu refuses downloads, so use the archived originals."""
    out.mkdir(exist_ok=True)
    for name in ("kddcup.data_10_percent.gz", "corrected.gz"):
        if not (out / name).exists():
            (out / name).write_bytes(fetch(
                f"https://web.archive.org/web/2015id_/http://kdd.ics.uci.edu/databases/kddcup99/{name}"))
    return f"kdd99: {sum(f.stat().st_size for f in out.iterdir()) / 1e6:.2f} MB"


def uci(did):
    out = RAW / f"uci_{did}"
    if did == 130:
        return kdd99(RAW / "kdd99")
    if not out.exists():
        blob = fetch(f"https://archive.ics.uci.edu/static/public/{did}/{UCI[did]}.zip")
        tmp = RAW / f"uci_{did}.part"
        tmp.mkdir(exist_ok=True)
        zipfile.ZipFile(io.BytesIO(blob)).extractall(tmp)  # extractall refuses paths outside tmp
        tmp.rename(out)
    return f"uci {did}: {sum(f.stat().st_size for f in out.rglob('*') if f.is_file()) / 1e6:.2f} MB"


def safe(job):
    kind, did = job
    try:
        return (openml if kind == "openml" else uci)(did)
    except Exception as e:  # keep going; report every failure
        return f"FAILED {kind} {did}: {e}"


if __name__ == "__main__":
    want = set(sys.argv[1:]) or {"tune", "report", "famous"}
    RAW.mkdir(parents=True, exist_ok=True)
    jobs = set()
    if "tune" in want:
        jobs |= {("openml", v[0]) for v in TUNE.values()}
    if "report" in want:
        jobs |= {("openml", v[0]) for v in REPORT.values()}
    if "famous" in want:
        jobs |= {(v[0], v[1]) for v in FAMOUS.values()}
    with ThreadPoolExecutor(4) as ex:
        for line in ex.map(safe, sorted(jobs)):
            print(line, flush=True)
