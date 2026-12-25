// Runs the Python package. Started from a blob so it inherits the page's content security policy,
// which only allows requests to the site the page came from.
import { loadPyodide } from "./runtime/pyodide.mjs";

let py, web;

async function start() {
  const base = new URL("./runtime/", import.meta.url).href;
  const manifest = await (await fetch(base + "manifest.json")).json();
  postMessage({ type: "boot", message: "Downloading Python (about 40 MB, once)", share: 0.1 });
  py = await loadPyodide({ indexURL: base });
  postMessage({ type: "boot", message: "Loading the statistics libraries", share: 0.4 });
  await py.loadPackage(manifest.packages, { messageCallback: () => {} });
  postMessage({ type: "boot", message: "Loading dataset doctor", share: 0.8 });
  await py.loadPackage(base + manifest.wheel, { messageCallback: () => {} });
  web = py.pyimport("dataset_doctor.web");
  postMessage({ type: "boot", message: "Ready", share: 1 });
}
const ready = start().catch((e) => { postMessage({ type: "boot-failed", message: String(e) }); throw e; });

const jobs = {
  // The file is mounted, not copied, so large files do not fill memory.
  load({ file, role }) {
    const dir = "/" + role;
    try { py.FS.unmount(dir); } catch { try { py.FS.mkdir(dir); } catch { /* exists */ } }
    py.FS.mount(py.FS.filesystems.WORKERFS, { blobs: [{ name: "data.csv", data: file }] }, dir);
    return web.load(dir + "/data.csv", role);
  },
  forget: () => web.forget_test(),
  examine: ({ options }) => web.examine(JSON.stringify(options), (message, share) => postMessage({ type: "progress", message, share })),
  score: ({ request }) => web.score(JSON.stringify(request), (text) => postMessage({ type: "headline", headline: JSON.parse(text) })),
  export: ({ what, dropLabels }) => web.export.callKwargs(what, { drop_labels: dropLabels }),
};

onmessage = async ({ data }) => {
  let out;
  try {
    await ready;
    out = JSON.parse(jobs[data.job](data));
  } catch (e) {
    const lines = String(e.message || e).trim().split("\n");
    out = { ok: false, error: "Something went wrong: " + lines[lines.length - 1] };
  }
  postMessage({ type: "done", id: data.id, out });
};
