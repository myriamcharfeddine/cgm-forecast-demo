// Page logic for the glucose forecast demo.
// The forecasting architecture is SSM-CGM-Stream by Shakson Isaac (Isaac, Collin and
// Patel, arXiv:2510.04386). Research prototype, not medical advice, never an alert.
// The page draws no threshold lines and never colours or flags any glucose value.
"use strict";

const BIN_MIN = 5;
const PROFILE_FIELDS = ["participants_age", "bmi_baseline", "hba1c_percent_baseline",
                        "participants_study_group", "demo_sex_at_birth"];
const BAND_LABEL = {
  glucose_plus_profile: "80% interval (on held-out data it contained the measured value about 78% of the time)",
  glucose_only: "80% interval (on held-out data it contained the measured value about 74% of the time)",
};
const $ = (id) => document.getElementById(id);
let examples = [];
let csvSeries = null;   // {start, values} after a CSV is parsed

// Wall-clock times are handled as minutes since 1970 in UTC so that daylight saving
// in the browser's own time zone can never shift them.
function parseWallClock(text) {
  const m = /^\s*(\d{4})-(\d{2})-(\d{2})[T ](\d{2}):(\d{2})(?::(\d{2}))?/.exec(text);
  if (!m) return null;
  const [y, mo, d, h, mi, s] = m.slice(1).map((v) => Number(v || 0));
  return { minutes: Date.UTC(y, mo - 1, d, h, mi) / 60000, seconds: s };
}
function formatWallClock(minutes) {
  return new Date(minutes * 60000).toISOString().slice(0, 19);
}

// ---------------------------------------------------------------- inputs

function selectedSource() {
  const r = document.querySelector('input[name="source"]:checked');
  return r ? r.value : null;
}

function parseCsv(text, hours) {
  const lines = text.split(/\r?\n/).filter((l) => l.trim() !== "");
  if (lines.length < 2) throw new Error("The CSV has no data rows.");
  const header = lines[0].split(",").map((h) => h.trim().replace(/^"|"$/g, "").toLowerCase());
  const it = header.indexOf("timestamp"), ig = header.indexOf("glucose_mgdl");
  if (it < 0 || ig < 0) throw new Error("The CSV needs the columns timestamp and glucose_mgdl.");
  const rows = new Map();
  lines.slice(1).forEach((line, i) => {
    const cells = line.split(",").map((c) => c.trim().replace(/^"|"$/g, ""));
    const t = parseWallClock(cells[it] || "");
    if (!t) throw new Error(`Row ${i + 2}: the timestamp is not an ISO date and time.`);
    if (t.seconds !== 0 || t.minutes % BIN_MIN !== 0) {
      throw new Error(`Row ${i + 2}: timestamps must sit on the 5 minute grid (minutes divisible by 5).`);
    }
    if (rows.has(t.minutes)) throw new Error(`Row ${i + 2}: duplicate timestamp.`);
    const raw = cells[ig];
    const v = raw === undefined || raw === "" || /^(na|nan|null)$/i.test(raw) ? null : Number(raw);
    if (v !== null && !Number.isFinite(v)) throw new Error(`Row ${i + 2}: the glucose value is not a number.`);
    rows.set(t.minutes, v);
  });
  const present = [...rows].filter(([, v]) => v !== null).map(([t]) => t).sort((a, b) => a - b);
  if (!present.length) throw new Error("The CSV has no glucose values.");
  // The most recent `hours`, ending at the last present value; missing rows become null.
  const end = present[present.length - 1];
  let start = Math.max(present[0], end - (hours * 60 / BIN_MIN - 1) * BIN_MIN);
  while (rows.get(start) == null && start < end) start += BIN_MIN;   // first value must be present
  const values = [];
  for (let t = start; t <= end; t += BIN_MIN) values.push(rows.has(t) ? rows.get(t) : null);
  return { start: formatWallClock(start), values };
}

function currentSeries() {
  const src = selectedSource();
  if (src === "csv") {
    if (!csvSeries) throw new Error("Choose a CSV file first.");
    return csvSeries;
  }
  const ex = examples.find((e) => e.id === src);
  if (!ex) throw new Error("Choose an example or upload a CSV.");
  return { start: ex.start, values: ex.glucose_mgdl };
}

function readProfile() {
  if (!$("use-profile").checked) return null;
  const p = {};
  for (const f of PROFILE_FIELDS) {
    const el = $(f);
    if (el.tagName === "SELECT") { p[f] = el.value; continue; }
    if (el.value === "") throw new Error("Fill in all five profile fields, or switch the profile off.");
    p[f] = Number(el.value);
  }
  return p;
}

function fillProfile(profile) {
  for (const f of PROFILE_FIELDS) $(f).value = profile[f];
}

// A tiny line drawing of a trace (decorative; the card text carries the meaning).
function sparkline(values, width = 72, height = 30) {
  const ys = values.filter((v) => v !== null);
  const lo = Math.min(...ys), hi = Math.max(...ys), span = Math.max(hi - lo, 1);
  const step = width / (values.length - 1);
  const pts = values.map((v, i) => v === null ? null
    : `${(i * step).toFixed(1)},${(height - 2 - ((v - lo) / span) * (height - 4)).toFixed(1)}`).filter(Boolean);
  return `<svg class="spark" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}" aria-hidden="true"
    focusable="false"><polyline points="${pts.join(" ")}" fill="none" stroke="currentColor" stroke-width="1.5"
    stroke-linejoin="round" stroke-linecap="round"/></svg>`;
}

function renderExamples(label) {
  $("synthetic-note").textContent = label;
  const box = $("examples");
  box.innerHTML = "";
  for (const e of examples) {
    const card = document.createElement("label");
    card.className = "option";
    card.innerHTML = `<input type="radio" name="source" class="sr-only">${sparkline(e.glucose_mgdl)}
      <span class="option-body"><span class="option-title"><span class="t"></span><span class="tag">Synthetic</span></span>
      <span class="option-desc"></span><span class="sr-only"></span></span>`;
    card.querySelector("input").value = e.id;
    card.querySelector(".t").textContent = e.title;
    card.querySelector(".option-desc").textContent = e.description;
    card.querySelector(".option-body > .sr-only").textContent = e.label;
    box.appendChild(card);
  }
}

function onSourceChange() {
  const src = selectedSource();
  const ex = examples.find((e) => e.id === src);
  $("csv-box").hidden = src !== "csv";
  if (ex) {
    fillProfile(ex.profile);
    onForecast();            // an example runs straight away
  } else {
    markStale();
  }
}

let hasResult = false;
function markStale() { if (hasResult) $("stale").hidden = false; }

async function onCsvChosen() {
  const file = $("csv").files[0];
  csvSeries = null;
  $("csv-status").textContent = "";
  if (!file) return;
  try {
    csvSeries = parseCsv(await file.text(), Number($("hours").value));
    const h = (csvSeries.values.length * BIN_MIN / 60).toFixed(1);
    $("csv-status").textContent = `Using ${csvSeries.values.length} values (${h} hours) starting ${csvSeries.start}.`;
    showErrors([]);
    markStale();
  } catch (err) { showErrors([err.message]); }
}

// ---------------------------------------------------------------- results

function showErrors(messages) {
  const box = $("errors");
  if (!messages.length) { box.hidden = true; box.innerHTML = ""; return; }
  box.hidden = false;
  box.innerHTML = "<strong>The forecast was not run.</strong><ul></ul>";
  const ul = box.querySelector("ul");
  for (const msg of messages) { const li = document.createElement("li"); li.textContent = msg; ul.appendChild(li); }
}

function drawChart(series, res) {
  const histX = series.values.map((_, i) =>
    formatWallClock(parseWallClock(series.start).minutes + i * BIN_MIN));
  const fx = [res.last_observed.timestamp].concat(res.timestamps);
  const g0 = [res.last_observed.glucose_mgdl];
  const anchorMin = parseWallClock(res.last_observed.timestamp).minutes;
  const traces = [
    { x: histX, y: series.values, name: "Measured glucose", mode: "lines", line: { color: "#2b2f36", width: 1.6 } },
    { x: fx, y: g0.concat(res.q10), mode: "lines", line: { width: 0 }, showlegend: false, hoverinfo: "skip" },
    { x: fx, y: g0.concat(res.q90), name: BAND_LABEL[res.input_mode], mode: "lines", fill: "tonexty",
      fillcolor: "rgba(47,98,163,0.18)", line: { width: 0 } },
    { x: fx, y: g0.concat(res.q50), name: "Forecast (median)", mode: "lines", line: { color: "#2f62a3", width: 2.4 } },
    { x: fx, y: g0.concat(res.persistence), name: "Persistence", mode: "lines",
      line: { color: "#9aa0aa", width: 1.6, dash: "dash" } },
  ];
  const layout = {
    margin: { t: 10, r: 10, b: 40, l: 55 }, hovermode: "x unified", showlegend: false,
    xaxis: { type: "date", range: [formatWallClock(Math.max(parseWallClock(series.start).minutes, anchorMin - 360)),
                                   formatWallClock(anchorMin + 65)] },
    yaxis: { title: "mg/dL" },
  };
  $("chart-empty").hidden = true;
  Plotly.react("chart", traces, layout, { responsive: true, displaylogo: false });
}

const mgdl = (v) => Math.round(v);
const signed = (v) => (v > 0 ? "+" : v < 0 ? "−" : "") + Math.abs(v);
const clock = (iso) => iso.slice(11, 16);

function renderTiles(res) {
  const last = mgdl(res.last_observed.glucose_mgdl);
  $("t-last").innerHTML = `${last}<small>mg/dL</small>`;
  $("t-last-sub").textContent = `at ${clock(res.last_observed.timestamp)}`;
  for (const [id, i] of [["t-30", 5], ["t-60", 11]]) {
    $(id).innerHTML = `${mgdl(res.q50[i])}<small>mg/dL</small>`;
    $(`${id}-sub`).textContent = `range ${mgdl(res.q10[i])} to ${mgdl(res.q90[i])}`;
  }
  $("t-change").innerHTML = `${signed(mgdl(res.q50[11]) - last)}<small>mg/dL</small>`;
  $("t-change-sub").textContent = "median minus last reading";
}

let requestId = 0;
async function onForecast() {
  showErrors([]);
  let series, profile;
  try { series = currentSeries(); profile = readProfile(); } catch (err) { showErrors([err.message]); return; }
  const body = { start: series.start, interval_minutes: BIN_MIN, glucose_mgdl: series.values };
  if (profile) body.profile = profile;
  const myId = ++requestId;               // a newer click wins over an older answer
  $("go").disabled = true;
  const slow = setTimeout(() => { $("skeleton").hidden = false; }, 200);
  try {
    const r = await fetch("/v1/forecast", { method: "POST", headers: { "content-type": "application/json" },
                                             body: JSON.stringify(body) });
    const res = await r.json();
    if (myId !== requestId) return;
    if (!r.ok) { showErrors(Array.isArray(res.detail) ? res.detail : [String(res.detail)]); return; }
    $("notice").textContent = res.notice;
    $("channels-line").hidden = false;
    $("stale").hidden = true;
    hasResult = true;
    renderTiles(res);
    drawChart(series, res);
  } catch (err) {
    if (myId === requestId) showErrors(["The forecast service did not answer. Please try again."]);
  } finally {
    clearTimeout(slow);
    if (myId === requestId) { $("skeleton").hidden = true; $("go").disabled = false; }
  }
}

async function init() {
  const data = await (await fetch("/v1/examples")).json();
  examples = data.examples;
  renderExamples(data.label);
  document.querySelectorAll('input[name="source"]').forEach((r) => r.addEventListener("change", onSourceChange));
  $("csv").addEventListener("change", onCsvChosen);
  $("hours").addEventListener("change", onCsvChosen);
  $("use-profile").addEventListener("change", () => { $("profile").disabled = !$("use-profile").checked; markStale(); });
  $("profile").addEventListener("input", markStale);
  $("hours").addEventListener("change", markStale);
  $("go").addEventListener("click", onForecast);
  const first = document.querySelector('input[name="source"]');
  first.checked = true;
  onSourceChange();          // show the first example's forecast on arrival
}

init();
