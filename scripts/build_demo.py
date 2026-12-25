"""Fill demo/runtime with everything the page needs, so it never contacts another host.

Downloads the Pyodide runtime and wheels (checked against the hashes in Pyodide's lock file) and builds this
package's wheel. Safe to re-run. About 41 MB; not committed.
"""
import hashlib
import json
import shutil
import subprocess
import urllib.request
from pathlib import Path

VERSION = "314.0.8"
BASE = f"https://cdn.jsdelivr.net/pyodide/v{VERSION}/full/"
CORE = ["pyodide.mjs", "pyodide.asm.mjs", "pyodide.asm.wasm", "python_stdlib.zip", "pyodide-lock.json"]
NEED = ["numpy", "pandas", "scikit-learn"]
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "demo" / "runtime"


def get(name, sha=None):
    p = OUT / name
    if not p.exists():
        with urllib.request.urlopen(urllib.request.Request(BASE + name, headers={"User-Agent": "build-demo"}), timeout=300) as r:
            blob = r.read()
        if sha and hashlib.sha256(blob).hexdigest() != sha:
            raise SystemExit(f"hash mismatch for {name}")
        p.write_bytes(blob)
    return p


OUT.mkdir(parents=True, exist_ok=True)
for name in CORE:
    get(name)
packages = json.loads((OUT / "pyodide-lock.json").read_text())["packages"]
todo, seen = list(NEED), {}
while todo:
    n = todo.pop()
    if n not in seen:
        seen[n] = packages[n]
        todo += packages[n]["depends"]
for n, p in seen.items():
    get(p["file_name"], p["sha256"])
for old in OUT.glob("dataset_doctor-*.whl"):
    old.unlink()
subprocess.run(["uv", "build", "--wheel", "-q", "-o", str(OUT)], check=True, cwd=ROOT)
(OUT / ".gitignore").unlink(missing_ok=True)
wheel = next(OUT.glob("dataset_doctor-*.whl")).name
sizes = {p.name: p.stat().st_size for p in OUT.iterdir() if p.name != "manifest.json"}
(OUT / "manifest.json").write_text(json.dumps({"wheel": wheel, "packages": NEED, "bytes": sum(sizes.values()),
                                              "pyodide": VERSION}))
shutil.rmtree(ROOT / "build", ignore_errors=True)
print(f"{len(sizes)} files, {sum(sizes.values()) / 1e6:.1f} MB in {OUT}")
