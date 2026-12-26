"""Save the examined "Planted faults" sample as demo/samples/preset.json, which the page shows when it opens.

Runs the package in headless Chromium, like a visitor's browser would, so the saved numbers are the ones the
page works out itself. Run it after any change to the package or to planted.csv, once build_demo.py is done.
"""
import json
import os

from bench_browser import DEMO, SETUP, serve
from playwright.sync_api import sync_playwright

SAMPLE = dict(train="planted.csv", target="outcome")
RUN = """async ([url, s]) => {
  const options = { target: s.target, model: "boosting", task: "" };
  const load = await call("load", { file: await (await fetch(url + "samples/" + s.train)).blob(), role: "train" });
  const exam = await call("examine", { options });
  const score = await call("score", { request: { accepted: Object.values(exam.kinds).flatMap((k) => k.defaults), metric: exam.summary.metric } });
  return { sample: s, options, load, exam, score };
}"""

server, url = serve()
with sync_playwright() as pw:
    browser = pw.chromium.launch(executable_path=os.environ.get("CHROMIUM"))
    page = browser.new_page()
    page.goto(url + "samples/SOURCES.md")
    page.evaluate(SETUP.replace('"worker.js"', f'"{url}worker.js"'))
    out = page.evaluate(RUN, [url, SAMPLE])
    browser.close()
bad = [k for k in ("load", "exam", "score") if not out[k]["ok"]]
if bad:
    raise SystemExit(f"failed: {bad} {out[bad[0]]}")
path = DEMO / "samples" / "preset.json"
path.write_text(json.dumps(out, separators=(",", ":")))
print(path, f"{path.stat().st_size / 1e3:.0f} KB", out["score"]["result"]["given"]["text"], out["score"]["result"]["fixed"]["text"])
