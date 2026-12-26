const $ = (id) => document.getElementById(id);
const SVG = "http://www.w3.org/2000/svg";
// All file content goes in through textContent, never as HTML.
function el(tag, props = {}, ...kids) {
  const n = Object.assign(document.createElement(tag), props);
  n.append(...kids.filter((k) => k !== null && k !== undefined));
  return n;
}
function svg(tag, attrs, text) {
  const n = document.createElementNS(SVG, tag);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
  if (text !== undefined) n.textContent = text;
  return n;
}

const SAMPLES = [
  { name: "Planted faults", text: "Made-up data with a leak, 15% copied rows and 6% wrong labels", train: "planted.csv", target: "outcome" },
  { name: "Red wine", text: "Predict a taster's rating from chemistry", train: "wine-red.csv", target: "quality" },
  { name: "Bike rentals", text: "Train on 2011, test on 2012", train: "bikes-2011.csv", test: "bikes-2012.csv", target: "cnt" },
  { name: "Bank calls", text: "Will the customer sign up? Look at duration", train: "bank.csv", target: "y" },
  { name: "Car ratings", text: "Nothing wrong here, as a comparison", train: "cars.csv", target: "class" },
];
const TOO_BIG = 1024 ** 3;

let worker, jobs = 0, exam = null, accepted = new Set(), tab = null, run = 0, scoring = false, again = false, files = {};
const waiting = new Map();

// The page opens on a sample examined in advance (samples/preset.json), so it shows results without Python.
// Python starts, and catches up with what is on screen, the first time something has to be worked out.
let preset = null;
async function wake(p, examined) {
  try {
    if (!p.file) p.file = await sampleFile(p.sample.train);
    const steps = [["load", { file: p.file, role: "train" }]];
    if (examined) steps.push(["examine", { options: p.options }]);
    for (const [job, args] of steps) {
      if (preset !== p) return { ok: false, error: "Another file was chosen." };
      const out = await send(job, args);
      if (!out.ok) return out;
    }
  } catch (e) { return { ok: false, error: "The sample could not be loaded. " + e.message }; }
  if (preset === p) preset = null;
  return { ok: true };
}
async function call(job, args = {}) {
  if (preset) {
    const out = await wake(preset, job === "score" || job === "export");
    if (!out.ok) return out;
    if (job === "export") await send("score", { request: { accepted: [...accepted], metric: $("metric").value } });
  }
  return send(job, args);
}
function send(job, args) {
  if (!worker) {
    // A blob worker inherits this page's security policy; a plain one would not.
    // The import has to be dynamic to pass the policy, so messages that arrive before it finishes are kept.
    const src = `const early = []; onmessage = (e) => early.push(e); await import(${JSON.stringify(new URL("worker.js", location.href).href)}); early.forEach((e) => onmessage(e));`;
    worker = new Worker(URL.createObjectURL(new Blob([src], { type: "text/javascript" })), { type: "module" });
    worker.onmessage = ({ data }) => {
      if (data.type === "done") { waiting.get(data.id)(data.out); waiting.delete(data.id); }
      else if (data.type === "boot-failed") fail("Python could not be loaded in this browser. A recent version of Chrome, Edge, Firefox or Safari is needed. (" + data.message.slice(0, 200) + ")");
      else if (data.type === "headline") onHeadline(data.headline);
      else busy(data.message, data.share);
    };
    worker.onerror = (e) => fail("The Python worker could not start. " + (e.message || ""));
  }
  return new Promise((done) => { waiting.set(++jobs, done); worker.postMessage({ job, id: jobs, ...args }); });
}
function busy(text, share) {
  $("status").hidden = false;
  $("status-text").textContent = text + "…";
  if (share === undefined || share === null) $("bar").removeAttribute("value"); else $("bar").value = share;
}
const idle = () => { $("status").hidden = true; };
function fail(text) { idle(); lock(false); $("error").textContent = text; $("error").hidden = false; $("error").scrollIntoView({ block: "nearest" }); }
function lock(on) { for (const b of [$("go"), ...document.querySelectorAll(".sample, #downloads button")]) b.disabled = on; }
const hideResults = () => { for (const s of ["result", "findings", "downloads", "method"]) $(s).hidden = true; };

// ---------------------------------------------------------------- data

async function loadFile(file, role) {
  $("error").hidden = true;
  hideResults();
  run++;
  if (role === "train") leavePreset();
  if (file.size > TOO_BIG) { fail("That file is over 1 GB, which is too much for a browser. The command line version reads it in chunks."); return null; }
  busy("Reading " + file.name);
  lock(true);
  const out = await call("load", { file, role });
  lock(false);
  if (!out.ok) { fail(`${file.name}: ${out.error}`); return null; }
  idle();
  files[role] = file.name;
  $(role + "-text").textContent = `${file.name}: ${out.rows.toLocaleString()} rows, ${out.columns.length} columns`;
  $("drop-" + role).classList.add("full");
  if (role === "train") { clearTest(); showSetup(out); } else $("remove-test").hidden = false;
  return out;
}
// Python has not seen the opening sample yet, so its settings go too: examining them would find no file.
function leavePreset() {
  if (preset) $("setup").hidden = true;
  preset = null;
  $("loaded").hidden = true;
}
function clearTest() {
  delete files.test;
  $("test-text").textContent = "A second file to score on";
  $("drop-test").classList.remove("full");
  $("remove-test").hidden = true;
}
function showSetup(out) {
  $("setup").hidden = false;
  $("target").replaceChildren(...out.columns.map((c) => el("option", { value: c.name, textContent: `${c.name} (${c.distinct.toLocaleString()} values)` })));
  $("target").value = out.guess;
  $("shape").textContent = [`${out.rows.toLocaleString()} rows and ${out.columns.length} columns.`, ...out.notes].join(" ");
  $("task").value = "";
  preview(out);
  $("target").onchange = () => preview(out);
}
function preview(out) {
  const t = out.columns.findIndex((c) => c.name === $("target").value);
  const cls = (i) => (i === t ? "is-target" : "");
  $("preview").replaceChildren(
    el("thead", {}, el("tr", {}, ...out.columns.slice(0, 40).map((c, i) => el("th", { textContent: c.name, className: cls(i), scope: "col" })))),
    el("tbody", {}, ...out.preview.map((r) => el("tr", {}, ...r.slice(0, 40).map((v, i) => el("td", { textContent: v, className: cls(i) }))))));
}
async function sampleFile(f) {
  const r = await fetch("samples/" + f);
  if (!r.ok) throw new Error(`${f}: ${r.status}`);
  return new File([await r.blob()], f);
}
async function sample(s) {
  hideResults();
  run++;
  leavePreset();
  try {
    if (!(await loadFile(await sampleFile(s.train), "train"))) return;
    $("target").value = s.target;
    $("target").onchange();
    if (s.test && !(await loadFile(await sampleFile(s.test), "test"))) return;
    examine();
  } catch (e) { fail("The sample could not be loaded. " + e.message); }
}

// ---------------------------------------------------------------- examine and score

async function examine() {
  $("error").hidden = true;
  hideResults();
  const mine = ++run;
  lock(true);
  busy("Starting", 0);
  const out = await call("examine", { options: { target: $("target").value, model: $("model").value, task: $("task").value } });
  if (mine !== run) return;
  if (!out.ok) return fail(out.error);
  showExam(out);
  await score(true);
}
function showExam(out) {
  exam = out;
  accepted = new Set(Object.values(out.kinds).flatMap((k) => k.defaults));
  $("metric").replaceChildren(...Object.entries(out.metrics).map(([v, t]) => el("option", { value: v, textContent: t })));
  $("metric").value = out.summary.metric;
  tab = Object.keys(out.kinds).find((k) => out.kinds[k].total) || "leakage";
  $("findings").hidden = false;
  drawTabs();
  $("method-list").replaceChildren(...out.method.map((m) => el("li", { textContent: m })));
  const notes = out.summary.notes;
  $("notes").replaceChildren(...(notes.length ? [el("h3", { textContent: "Notes on this file" }), el("ul", {}, ...notes.map((n) => el("li", { textContent: n })))] : []));
  $("method").hidden = false;
}
async function score(first = false) {
  if (scoring) { again = true; return; }
  scoring = true;
  const mine = run;
  do {
    again = false;
    $("result").classList.add("stale");
    lock(true);
    if (!first) busy("Updating the score", 0.5);
    // The two headline numbers arrive before the share of each problem is known.
    onHeadline = (h) => {
      if (!first || mine !== run) return;
      drawNumbers(h, true);
      $("n-base").textContent = "…";
      $("verdict").textContent = `The change is ${h.change.text}. Working out how much each problem contributed…`;
      for (const id of ["chart", "parts"]) $(id).replaceChildren();
      $("extra").textContent = "";
    };
    const out = await call("score", { request: { accepted: [...accepted], metric: $("metric").value } });
    if (mine !== run) break;
    if (!out.ok) { fail(out.error); break; }
    if (!again) drawResult(out.result);
    first = false;
  } while (again);
  scoring = false;
  if (mine === run) { idle(); lock(false); }
}

// ---------------------------------------------------------------- result

let onHeadline = () => {};
function drawNumbers(r, scroll) {
  $("result").hidden = false;
  $("result").classList.remove("stale");
  $("n-given").textContent = r.given.text;
  $("n-fixed").textContent = r.fixed.text;
  $("ci-given").textContent = "95% interval " + r.given.range;
  $("ci-fixed").textContent = "95% interval " + r.fixed.range;
  if (scroll) $("result").scrollIntoView({ block: "start" });
}

function drawResult(r) {
  drawNumbers(r, false);
  $("downloads").hidden = false;
  $("dl-test").hidden = !files.test;
  $("n-base").textContent = r.baseline_text;
  $("base-what").textContent = exam.summary.task === "regression" ? "the trivial baseline: the average" : "the trivial baseline: the commonest class";
  $("verdict").textContent = verdict(r);
  drawChart(r);
  const parts = Object.values(r.contributions);
  $("parts").replaceChildren(...(parts.length ? [el("table", {}, el("thead", {}, el("tr", {}, ...["Accepted fix", "Effect on the score", "95% interval"].map((t) => el("th", { textContent: t, scope: "col" })))),
    el("tbody", {}, ...parts.map((p) => el("tr", {}, el("td", { textContent: p.name }), el("td", { textContent: p.text }), el("td", { textContent: p.range })))))] : []));
  const s = exam.summary, notes = [];
  if (r.cv_on_train !== null) notes.push(`Cross-validation on the training file alone gives ${r.cv_text}. The figures above are for the test file.`);
  if (r.label_ceiling !== null) notes.push(`If every accepted label finding really is wrong and were corrected, the score would read at most about ${r.ceiling_text}. That is an upper limit, not a result.`);
  notes.push(`Measured with ${s.model} on ${r.n_scored.toLocaleString()} rows.`);
  $("extra").textContent = notes.join(" ");
}
function verdict(r) {
  const worse = r.lower_is_better ? r.change.value > 0 : r.change.value < 0;
  const clear = r.change.low > 0 || r.change.high < 0;
  if (!r.accepted) return "No fixes are applied, so both scores are the same.";
  if (!clear) return "The accepted fixes make no clear difference: the change is within the uncertainty.";
  if (!worse) return `If the ticked findings are right, the score was understated: ${r.change.text}.`;
  const share = r.share_real;
  if (share === null || share > 1 || share < 0) return `If the ticked findings are right, part of the score was not real: ${r.change.text}.`;
  return `If the ticked findings are right, ${Math.round(100 * share)}% of the improvement over guessing is real. The change is ${r.change.text}.`;
}
function drawChart(r) {
  const W = Math.max(300, Math.min(960, $("chart").clientWidth || 900)), H = 128, L = 8, R = 8;
  const vals = [r.given.low, r.given.high, r.fixed.low, r.fixed.high, r.given.value, r.fixed.value, r.baseline].filter((v) => v !== null);
  let lo = Math.min(...vals), hi = Math.max(...vals);
  const pad = (hi - lo || 1) * 0.08;
  lo -= pad; hi += pad;
  const x = (v) => L + ((v - lo) / (hi - lo)) * (W - L - R);
  const s = svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": `As given ${r.given.text}, after fixes ${r.fixed.text}, trivial baseline ${r.baseline_text}` });
  s.append(svg("line", { class: "axis", x1: L, x2: W - R, y1: 104, y2: 104 }));
  const bx = x(r.baseline), right = bx > W * 0.6;
  s.append(svg("line", { class: "base", x1: bx, x2: bx, y1: 8, y2: 104 }), svg("text", { x: bx, y: 122, "text-anchor": right ? "end" : "start" }, `baseline ${r.baseline_text}`));
  [["given", "As given", 34, "--given"], ["fixed", "After fixes", 78, "--fixed"]].forEach(([k, name, y, color]) => {
    const c = r[k], fill = getComputedStyle(document.documentElement).getPropertyValue(color).trim();
    const g = svg("g", {});
    g.append(svg("title", {}, `${name}: ${c.text}, 95% interval ${c.range}`));
    g.append(svg("rect", { x: L, y: y - 20, width: W - L - R, height: 40, fill: "transparent" }));
    g.append(svg("line", { x1: x(c.low), x2: x(c.high), y1: y, y2: y, stroke: fill, "stroke-width": 4, "stroke-linecap": "round", opacity: 0.55 }));
    g.append(svg("circle", { cx: x(c.value), cy: y, r: 8, fill, stroke: "#1F2E2A", "stroke-width": 2 }));
    const end = x(c.value) > W * 0.5;
    g.append(svg("text", { x: x(c.value) + (end ? 8 : -8), y: y - 14, "text-anchor": end ? "end" : "start" }, `${name} ${c.text}`));
    s.append(g);
  });
  $("chart").replaceChildren(s);
}

// ---------------------------------------------------------------- findings

const count = (k) => exam.kinds[k].ids.filter((i) => accepted.has(i)).length;
function drawTabs() {
  const keys = Object.keys(exam.kinds).filter((k) => k !== "drift" || files.test);
  $("tabs").replaceChildren(...keys.map((k) => {
    const b = el("button", { type: "button", className: "tab", id: "tab-" + k }, exam.kinds[k].name, el("span", { className: "n", textContent: exam.kinds[k].total.toLocaleString() }));
    b.setAttribute("role", "tab");
    b.setAttribute("aria-selected", k === tab);
    b.setAttribute("aria-controls", "pane");
    b.tabIndex = k === tab ? 0 : -1;
    b.onclick = () => { tab = k; drawTabs(); };
    b.onkeydown = (e) => {
      const step = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
      if (step) { tab = keys[(keys.indexOf(k) + step + keys.length) % keys.length]; drawTabs(); $("tab-" + tab).focus(); }
    };
    return b;
  }));
  drawPane();
}
const NONE = {
  leakage: "No column gives the target away on its own. A leak that is weaker than your other columns can still be missed, so check when each column's value is known.",
  duplicate: "No copied rows found.",
  label: "No labels stand out as wrong.",
  drift: "The test file looks like the training file.",
};
function drawPane(shown = 20) {
  const k = exam.kinds[tab], pane = $("pane");
  pane.setAttribute("aria-labelledby", "tab-" + tab);
  const quiet = k.items.filter((f) => f.sub === "strongest column"), loud = k.items.filter((f) => f.sub !== "strongest column");
  const watch = quiet.length ? [el("h3", { textContent: "Strongest columns, for your judgement" }), ...quiet.map((f) => finding(f, () => {}))] : [];
  if (!loud.length) { pane.replaceChildren(el("p", { textContent: NONE[tab] }), ...watch); return; }
  const tally = el("span", { className: "quiet" });
  const refresh = () => { tally.textContent = `${count(tab).toLocaleString()} of ${k.ids.length.toLocaleString()} ticked`; };
  const all = (ids) => { for (const i of [...k.ids, ...k.items.map((f) => f.id)]) accepted.delete(i); for (const i of ids) accepted.add(i); drawPane(shown); score(); };
  const button = (text, ids) => el("button", { type: "button", className: "link", textContent: text, onclick: () => all(ids) });
  const bulk = el("div", { className: "bulk" }, tally);
  if (k.ids.length > 1) bulk.append(button("Tick all", k.ids), button("Untick all", []), button("Back to suggested", k.defaults));
  refresh();
  const items = loud.slice(0, shown).map((f) => finding(f, refresh));
  pane.replaceChildren(bulk, ...items);
  if (shown < loud.length) pane.append(el("button", { type: "button", className: "btn line", textContent: "Show more", onclick: () => drawPane(shown + 40) }));
  else if (k.total > loud.length) pane.append(el("p", { className: "quiet", textContent: `${(k.total - loud.length).toLocaleString()} weaker ones are not listed here. The buttons above cover them too, and the command line version lists them all.` }));
  pane.append(...watch);
}
const LEVEL = { strong: "strong evidence", likely: "likely", possible: "possible", info: "for information" };
function finding(f, refresh) {
  const id = "f-" + f.id;
  let mark = el("span", { className: "dot" });
  if (f.actionable) {
    mark = el("input", { type: "checkbox", id, checked: accepted.has(f.id) });
    mark.onchange = () => { if (mark.checked) accepted.add(f.id); else accepted.delete(f.id); refresh(); score(); };
  }
  const box = el("div", { className: "finding" }, mark,
    el(f.actionable ? "label" : "p", { className: "title", htmlFor: id }, f.title, el("span", { className: "level " + f.level, textContent: LEVEL[f.level] })),
    el("p", { className: "why", textContent: f.why }));
  if (f.bars) box.append(meter(f.bars));
  if (f.table) box.append(rows(f));
  return box;
}
function meter(bars) {
  const m = el("div", { className: "meter" });
  bars.forEach(([name, v], i) => {
    const s = svg("svg", { viewBox: "0 0 100 12", preserveAspectRatio: "none", "aria-hidden": "true" });
    s.append(svg("rect", { width: 100, height: 12, fill: "#E2D9C6" }), svg("rect", { width: 100 * Math.max(0, Math.min(1, v)), height: 12, fill: i ? "#00845F" : "#B8741A" }));
    m.append(el("span", { className: "name", textContent: name }), s, el("span", { textContent: Math.round(100 * v) + "%" }));
  });
  return m;
}
function rows(f) {
  const t = f.table;
  const d = el("details", {}, el("summary", { textContent: f.n_rows === 1 ? "Show the row" : `Show the rows${f.n_rows > t.rows.length ? ` (first ${t.rows.length} of ${f.n_rows.toLocaleString()})` : ""}` }));
  d.addEventListener("toggle", () => {
    if (!d.open || d.children.length > 1) return;
    const cls = (i, cell) => (i === 0 ? "is-target" : cell && t.differ[i] ? "differ" : "");
    const box = el("div", { className: "scroll", tabIndex: 0 }, el("table", {},
      el("thead", {}, el("tr", {}, el("th", { textContent: "row", scope: "col" }), ...t.columns.map((c, i) => el("th", { textContent: c, className: cls(i), scope: "col" })))),
      el("tbody", {}, ...t.cells.map((r, j) => el("tr", {}, el("td", { textContent: t.rows[j] }), ...r.map((v, i) => el("td", { textContent: v || "(blank)", className: cls(i, true) })))))));
    box.setAttribute("role", "region");
    box.setAttribute("aria-label", "Rows behind this finding");
    d.append(box);
  });
  return d;
}

// ---------------------------------------------------------------- downloads and wiring

async function download(what) {
  const out = await call("export", { what, dropLabels: $("drop-labels").checked });
  if (!out.ok) return fail(out.error);
  const report = what === "report";
  const stem = (files[what] || files.train).replace(/\.\w+$/, "");
  const a = el("a", { href: URL.createObjectURL(new Blob([out.text], { type: report ? "text/html" : "text/csv" })), download: report ? `${stem}-report.html` : `${stem}-cleaned.csv` });
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 10000);
}
for (const role of ["train", "test"]) {
  const input = $("file-" + role), drop = $("drop-" + role);
  const take = (file) => {
    if (!file) return;
    if (role === "test" && !files.train) return fail("Choose the main CSV first, then the test CSV.");
    loadFile(file, role);
  };
  input.onchange = () => { take(input.files[0]); input.value = ""; };
  drop.ondragover = (e) => { e.preventDefault(); drop.classList.add("over"); };
  drop.ondragleave = () => drop.classList.remove("over");
  drop.ondrop = (e) => { e.preventDefault(); drop.classList.remove("over"); take(e.dataTransfer.files[0]); };
}
for (const type of ["dragover", "drop"]) addEventListener(type, (e) => e.preventDefault());
$("remove-test").onclick = async () => { clearTest(); hideResults(); run++; await call("forget"); };
$("go").onclick = examine;
$("metric").onchange = () => score();
for (const b of document.querySelectorAll("[data-export]")) b.onclick = () => download(b.dataset.export);
$("samples").append(...SAMPLES.map((s) => el("button", { type: "button", className: "sample", onclick: () => sample(s) }, el("strong", { textContent: s.name }), s.text)));

// Open on the examined sample, unless the visitor has already started something or the file is missing.
fetch("samples/preset.json").then((r) => (r.ok ? r.json() : null)).then((p) => {
  if (!p || run) return;
  files.train = p.sample.train;
  showSetup(p.load);
  $("target").value = p.options.target;
  $("target").onchange();
  showExam(p.exam);
  drawResult(p.score.result);
  $("loaded").hidden = false;
  preset = p;
}).catch(() => {});

// Contour lines behind the header.
for (let i = 0; i < 13; i++) {
  let d = "";
  for (let a = 0; a <= 72; a++) {
    const t = (a / 72) * 2 * Math.PI;
    const r = 50 + i * 31 + 17 * Math.sin(3 * t + i * 0.25) + 11 * Math.cos(2 * t - i * 0.4) + i * 2.6 * Math.sin(t + 1);
    d += `${a ? "L" : "M"}${(450 + r * 1.08 * Math.cos(t)).toFixed(1)} ${(430 + r * 0.86 * Math.sin(t)).toFixed(1)}`;
  }
  $("contours").append(svg("path", { d: d + "Z" }));
}
