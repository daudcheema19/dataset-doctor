"""Time the package inside headless Chromium on the sample files, without the page around it."""
import functools
import http.server
import os
import threading
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

DEMO = Path(__file__).resolve().parents[1] / "demo"
SAMPLES = [("planted.csv", "outcome"), ("bank.csv", "y"), ("wine-red.csv", "quality"), ("cars.csv", "class")]
SETUP = """() => {
  const w = new Worker("worker.js", { type: "module" });
  const waiting = {};
  let n = 0;
  window.seen = [];
  w.onmessage = ({ data }) => { if (data.type === "done") waiting[data.id](data.out); else window.seen.push(data.message); };
  w.onerror = (e) => window.seen.push("ERROR " + e.message);
  window.call = (job, a) => new Promise((r) => { waiting[++n] = r; w.postMessage({ job, id: n, ...a }); });
}"""


class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *a):
        pass


def serve(directory=DEMO):
    s = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=str(directory)))
    threading.Thread(target=s.serve_forever, daemon=True).start()
    return s, f"http://127.0.0.1:{s.server_port}/"


if __name__ == "__main__":
    server, url = serve()
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=os.environ.get("CHROMIUM"))
        page = browser.new_page()
        page.goto(url + "samples/SOURCES.md")
        page.evaluate("url => { const b = document.createElement('base'); b.href = url; document.head.append(b); }", url)
        page.evaluate(SETUP.replace('"worker.js"', f'"{url}worker.js"'))
        for name, target in SAMPLES:
            t = [time.time()]
            r = page.evaluate("async ([u, f]) => call('load', { file: await (await fetch(u + 'samples/' + f)).blob(), role: 'train' })",
                              [url, name])
            t.append(time.time())
            if not r["ok"]:
                print(name, r["error"], page.evaluate("seen.slice(-3)"))
                continue
            r = page.evaluate("t => call('examine', { options: { target: t } })", target)
            t.append(time.time())
            if not r["ok"]:
                print(name, r["error"])
                continue
            ids = sum([k["defaults"] for k in r["kinds"].values()], [])
            s = page.evaluate("a => call('score', { request: { accepted: a } })", ids)
            t.append(time.time())
            print(name, "load/examine/score seconds:", [round(b - a, 1) for a, b in zip(t, t[1:])],
                  {k: (v["total"], len(v["defaults"])) for k, v in r["kinds"].items()}, flush=True)
            print("  ", s.get("error") or [s["result"][k]["text"] for k in ("given", "fixed")]
                  + [f"{k} {v['text']}" for k, v in s["result"]["contributions"].items()], flush=True)
        browser.close()
