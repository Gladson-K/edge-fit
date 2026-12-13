"use strict";

const $ = (id) => document.getElementById(id);

function clear(node) {
  while (node.firstChild) node.removeChild(node.firstChild);
}

function el(tag, attrs, ...children) {
  const node = document.createElement(tag);
  if (attrs) {
    for (const [key, value] of Object.entries(attrs)) {
      if (value == null || value === false) continue;
      if (key === "className") node.className = value;
      else if (key === "text") node.textContent = value;
      else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
      else node.setAttribute(key, value === true ? "" : value);
    }
  }
  for (const child of children.flat()) {
    if (child == null) continue;
    node.append(child.nodeType ? child : document.createTextNode(String(child)));
  }
  return node;
}

const fmtBytes = (n) => {
  if (n == null) return "—";
  if (n < 1024) return `${n} B`;
  if (n < 1048576) return `${(n / 1024).toFixed(1)} KiB`;
  return `${(n / 1048576).toFixed(2)} MiB`;
};
const fmtNum = (n) => (n == null ? "—" : Number(n).toLocaleString());
const fmtMs = (n) => (n == null ? "—" : `${Number(n).toFixed(3)} ms`);
const fmtCos = (n) => (n == null ? "n/a" : Number(n).toFixed(6));

function setStatus(node, message, kind) {
  node.hidden = !message;
  node.className = "status" + (kind ? ` ${kind}` : "");
  node.textContent = message || "";
}

function stat(label, value) {
  return el("div", { className: "stat" }, el("b", null, value), el("span", null, label));
}

function downloadText(name, text) {
  const url = URL.createObjectURL(new Blob([text], { type: "text/markdown" }));
  const a = el("a", { href: url, download: name });
  document.body.append(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

function wireDrop(dropId, inputId, nameId) {
  const drop = $(dropId);
  const input = $(inputId);
  const name = $(nameId);
  const update = () => {
    name.textContent = input.files.length ? input.files[0].name : "No file selected";
  };
  input.addEventListener("change", update);
  for (const ev of ["dragenter", "dragover"]) {
    drop.addEventListener(ev, (e) => {
      e.preventDefault();
      drop.classList.add("drag");
    });
  }
  for (const ev of ["dragleave", "dragend"]) {
    drop.addEventListener(ev, () => drop.classList.remove("drag"));
  }
  drop.addEventListener("drop", (e) => {
    e.preventDefault();
    drop.classList.remove("drag");
    if (e.dataTransfer.files.length) {
      input.files = e.dataTransfer.files;
      update();
    }
  });
  return input;
}

async function api(res) {
  let data = null;
  try {
    data = await res.json();
  } catch (_) {
    /* non-JSON error */
  }
  if (!res.ok) {
    const detail = data && data.detail;
    const msg = typeof detail === "string" ? detail : detail ? JSON.stringify(detail) : `HTTP ${res.status}`;
    throw new Error(msg);
  }
  return data;
}

function fillTargets(select, targets, includeNone) {
  clear(select);
  if (includeNone) select.append(el("option", { value: "" }, "None (method only)"));
  const groups = new Map();
  for (const t of targets) {
    if (!groups.has(t.category)) groups.set(t.category, []);
    groups.get(t.category).push(t);
  }
  for (const category of [...groups.keys()].sort()) {
    const group = el("optgroup", { label: category });
    const items = groups.get(category).sort((a, b) => a.name.localeCompare(b.name));
    for (const t of items) {
      const suffix = t.verified ? "" : " · illustrative";
      group.append(el("option", { value: t.name, title: t.description || "" }, `${t.name} · ${t.precision}${suffix}`));
    }
    select.append(group);
  }
  if ([...select.options].some((o) => o.value === "npu-int8")) select.value = "npu-int8";
}

function fillMethods(select, methods) {
  clear(select);
  for (const m of methods) {
    const label = m.available ? `${m.id} — ${m.label}` : `${m.id} (unavailable)`;
    select.append(el("option", {
      value: m.id,
      disabled: !m.available,
      title: m.available ? m.label : `Unavailable: ${m.reason}`,
    }, label));
  }
  const preferred = methods.find((m) => m.id === "w8a8" && m.available);
  const first = methods.find((m) => m.available);
  if (preferred || first) select.value = (preferred || first).id;
}

async function loadMeta() {
  const [targetsRes, methodsRes] = await Promise.all([fetch("/api/targets"), fetch("/api/methods")]);
  const targets = await api(targetsRes);
  const methods = await api(methodsRes);
  fillTargets($("analyze-target"), targets, false);
  fillTargets($("run-target"), targets, true);
  fillMethods($("run-method"), methods);
}

function findingNode(f) {
  const card = el("article", { className: "finding" });
  card.append(el("h4", null,
    el("span", { className: `badge ${f.severity}` }, String(f.severity).toUpperCase()),
    ` ${f.code} · ${f.title}`,
  ));
  if (f.detail) card.append(el("p", null, f.detail));
  if (f.nodes && f.nodes.length) {
    const shown = f.nodes.slice(0, 8).join(", ");
    const more = f.nodes.length > 8 ? ` (+${f.nodes.length - 8} more)` : "";
    card.append(el("p", { className: "mono" }, `Nodes: ${shown}${more}`));
  }
  if (f.fix) card.append(el("p", null, el("b", null, "Fix: "), f.fix));
  return card;
}

function renderAnalyze(data) {
  const report = data.report;
  const root = $("analyze-result");
  clear(root);
  const verdictClass = report.verdict === "blocked" ? "error" : report.verdict === "ready" ? "info" : "warn";
  root.append(el("div", { className: "verdict" },
    el("span", { className: `badge ${verdictClass}` }, report.verdict.toUpperCase()),
    ` ${report.score}/100 · ${report.target} (${report.precision})`,
  ));
  const s = report.summary;
  root.append(el("div", { className: "summary" },
    stat("Parameters", fmtNum(s.params)),
    stat("Weights at target", `${s.size_target_mb} MB`),
    stat("FP32 size", `${s.size_fp32_mb} MB`),
    stat("MACs", fmtNum(s.macs)),
    stat("Nodes", fmtNum(s.nodes)),
    stat("Opset", fmtNum(s.opset)),
    stat("Latency lower bound", s.latency_lower_bound_ms == null ? "—" : `${s.latency_lower_bound_ms} ms`),
  ));

  root.append(el("h3", null, `Findings (${report.findings.length})`));
  const list = el("div", { className: "findings" });
  if (!report.findings.length) {
    list.append(el("p", { className: "note" }, "No issues found for this target."));
  } else {
    for (const f of report.findings) list.append(findingNode(f));
  }
  root.append(list);

  if (data.markdown) {
    root.append(el("div", { className: "downloads" },
      el("a", { href: "#", onclick: (e) => { e.preventDefault(); downloadText("edgefit-report.md", data.markdown); } }, "Download Markdown report"),
    ));
  }
}

function layerTable(profile) {
  const layers = profile.layers.slice(0, 25);
  if (!layers.length) return el("p", { className: "note" }, "No per-layer events were returned.");
  const head = el("tr", null,
    el("th", null, "Layer"), el("th", null, "Op"), el("th", null, "Time"),
    el("th", null, "%"), el("th", null, "Params"), el("th", null, "Flags"),
  );
  const body = el("tbody");
  for (const layer of layers) {
    body.append(el("tr", null,
      el("td", { className: "mono" }, layer.name),
      el("td", null, layer.op),
      el("td", { className: "num" }, fmtMs(layer.dur_us_mean / 1000)),
      el("td", { className: "num" }, `${Number(layer.percent).toFixed(1)}%`),
      el("td", { className: "num" }, fmtNum(layer.params)),
      el("td", null, layer.sensitive ? "!" : ""),
    ));
  }
  const wrap = el("div", { className: "table-wrap" }, el("table", null, el("thead", null, head), body));
  const more = profile.layers.length > layers.length
    ? `Top ${layers.length} of ${profile.layers.length} layers.`
    : `${profile.layers.length} layers.`;
  return el("div", null, wrap, el("p", { className: "note" }, `${more} Host CPU emulation, not target-silicon timing.`));
}

function renderRun(data) {
  const q = data.quant;
  const root = $("run-result");
  clear(root);
  root.append(el("div", { className: "verdict" }, `Quantization · ${q.method}`));
  const ratio = q.compression_ratio >= 1
    ? `${q.compression_ratio}× smaller`
    : `${(1 / q.compression_ratio).toFixed(2)}× larger than source`;
  const cos = q.accuracy ? fmtCos(q.accuracy.min_cosine) : "n/a";
  root.append(el("div", { className: "summary" },
    stat("Source", fmtBytes(q.source_size_bytes)),
    stat("Output", fmtBytes(q.size_bytes)),
    stat("Size change", ratio),
    stat("Parameters", fmtNum(q.params)),
    stat("Opset", fmtNum(q.opset)),
    stat("Nodes", fmtNum(q.nodes)),
    stat("Min cosine", cos),
    stat("Calibration", q.calibration || "none"),
  ));
  if (q.accuracy_error) {
    root.append(el("p", { className: "note" }, `Accuracy could not be measured: ${q.accuracy_error}`));
  } else if (q.accuracy) {
    root.append(el("p", { className: "note" },
      `Accuracy over ${q.accuracy.samples} sample(s): mean RMSE ${Number(q.accuracy.mean_rmse).toFixed(6)}.`,
      " Random calibration is not evidence of real-world quality.",
    ));
  }

  root.append(el("h3", null, "Execution profile"));
  if (data.profile) {
    const p = data.profile;
    root.append(el("div", { className: "summary" },
      stat("Mean wall time", fmtMs(p.wall_ms_mean)),
      stat("Throughput", `${Number(p.throughput_per_s).toFixed(1)}/s`),
      stat("Session init", fmtMs(p.session_init_ms)),
      stat("Device", p.device),
      stat("Inputs", (p.input_shapes || []).join(", ") || "—"),
    ));
    root.append(layerTable(p));
  } else if (data.profile_error) {
    root.append(el("p", { className: "note" }, `Profiling unavailable: ${data.profile_error}`));
  } else {
    root.append(el("p", { className: "note" }, "Profiling was disabled for this run."));
  }

  if (data.artifacts && data.artifacts.length) {
    const links = el("div", { className: "downloads" });
    for (const a of data.artifacts) {
      links.append(el("a", { href: a.url, download: a.name }, `${a.name} (${fmtBytes(a.size_bytes)})`));
    }
    root.append(el("h3", null, "Artifacts"), links,
      el("p", { className: "note" }, `Temporary download token: ${data.job}. Artifacts expire automatically.`));
  }
}

async function withBusy(prefix, work) {
  const button = $(`${prefix}-button`);
  const status = $(`${prefix}-status`);
  const label = button.textContent;
  button.disabled = true;
  button.textContent = "Working…";
  setStatus(status, "Running locally. Large models can take a while.", "");
  try {
    await work();
    setStatus(status, "Done.", "ok");
  } catch (err) {
    setStatus(status, err.message || String(err), "error");
  } finally {
    button.disabled = false;
    button.textContent = label;
  }
}

async function postForm(url, formData) {
  const res = await fetch(url, { method: "POST", body: formData });
  return api(res);
}

function init() {
  const analyzeInput = wireDrop("analyze-drop", "analyze-file", "analyze-name");
  const runInput = wireDrop("run-drop", "run-file", "run-name");

  fetch("/api/health")
    .then((r) => api(r))
    .then((h) => {
      $("health").textContent = `v${h.version} · local · max ${h.max_upload_mb} MiB`;
    })
    .catch(() => {
      $("health").textContent = "backend unavailable";
    });

  loadMeta().catch((err) => {
    setStatus($("analyze-status"), `Could not load targets/methods: ${err.message}`, "error");
  });

  $("analyze-form").addEventListener("submit", (e) => {
    e.preventDefault();
    const file = analyzeInput.files[0];
    if (!file) return;
    const body = new FormData();
    body.append("file", file);
    body.append("target", $("analyze-target").value);
    withBusy("analyze", async () => renderAnalyze(await postForm("/api/analyze", body)));
  });

  $("run-form").addEventListener("submit", (e) => {
    e.preventDefault();
    const file = runInput.files[0];
    if (!file) return;
    const body = new FormData();
    body.append("file", file);
    body.append("method", $("run-method").value);
    body.append("target", $("run-target").value);
    body.append("calib", $("run-calib").value);
    body.append("samples", $("run-samples").value);
    body.append("profile_level", $("run-profile").value);
    body.append("validate", "true");
    withBusy("run", async () => renderRun(await postForm("/api/run", body)));
  });
}

document.addEventListener("DOMContentLoaded", init);
