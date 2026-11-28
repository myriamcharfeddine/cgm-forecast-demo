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

// Plain names for the API's field names; the page never shows the raw ones.
const FIELD_NAMES = {
  participants_age: "Age", bmi_baseline: "BMI", hba1c_percent_baseline: "HbA1c",
  participants_study_group: "Study group", demo_sex_at_birth: "Sex at birth",
};
const RAW_NAMES = { ...FIELD_NAMES, glucose_mgdl: "the glucose history", interval_minutes: "the interval",
                    start: "the first timestamp" };

function plainWords(text) {
  return text.replace(/\b(participants_age|bmi_baseline|hba1c_percent_baseline|participants_study_group|demo_sex_at_birth|glucose_mgdl|interval_minutes)\b/g,
                      (m) => RAW_NAMES[m]);
}
const capitalise = (s) => s.charAt(0).toUpperCase() + s.slice(1);

function setFieldNote(field, text) {
  const wrap = $(field).closest(".field");
  wrap.classList.toggle("has-note", Boolean(text));
  $(`${field}-msg`).textContent = text || "";
}
function clearFieldNotes() { for (const f of PROFILE_FIELDS) setFieldNote(f, ""); }

function boundsText(field) {
  const el = $(field);
  return `${FIELD_NAMES[field]} must be between ${el.min} and ${el.max}.`;
}

// Turn one API error message into {field, text}; field is null for messages about the data.
function friendlyError(msg) {
  let m = /^profile\.(\w+) is outside the accepted range/.exec(msg);
  if (m && FIELD_NAMES[m[1]]) return { field: m[1], text: boundsText(m[1]) };
  m = /^profile\.(\w+) must be exactly one of/.exec(msg);
  if (m && FIELD_NAMES[m[1]]) return { field: m[1], text: `Choose one of the listed options for ${FIELD_NAMES[m[1]]}.` };
  m = /^profile\.(\w+) is missing/.exec(msg);
  if (m && FIELD_NAMES[m[1]]) return { field: m[1], text: `${FIELD_NAMES[m[1]]} is needed.` };
  m = /^(glucose_mgdl|start|interval_minutes): (.*)$/.exec(msg);
  const body = m ? m[2] : msg;
  return { field: null, text: capitalise(plainWords(body.replace(/^start must/, "The first timestamp must"))) };
}

function showErrors(messages) {
  const box = $("errors");
  clearFieldNotes();
  const general = [];
  for (const msg of messages) {
    const e = friendlyError(msg);
    if (e.field) setFieldNote(e.field, e.text); else general.push(e.text);
  }
  if (!messages.length) { box.hidden = true; box.innerHTML = ""; return; }
  box.hidden = false;
  box.innerHTML = "<strong>The forecast was not run.</strong>";
  if (general.length < messages.length) {
    const p = document.createElement("p"); p.className = "hint"; p.textContent = "Check the profile field marked below it.";
    box.appendChild(p);
  }
  if (general.length) {
    const ul = document.createElement("ul");
    for (const t of general) { const li = document.createElement("li"); li.textContent = t; ul.appendChild(li); }
    box.appendChild(ul);
  }
}

// Check the five fields in the browser first, with the same bounds as the API.
function checkProfileFields() {
  if (!$("use-profile").checked) return true;
  let ok = true;
  for (const f of ["participants_age", "bmi_baseline", "hba1c_percent_baseline"]) {
    const el = $(f), v = Number(el.value);
    if (el.value === "") { setFieldNote(f, `${FIELD_NAMES[f]} is needed.`); ok = false; }
    else if (!(v >= Number(el.min) && v <= Number(el.max))) { setFieldNote(f, boundsText(f)); ok = false; }
  }
  return ok;
}

// Warnings that come back with a forecast: field ones go under their field, the rest under the chart.
function renderWarnings(res) {
  clearFieldNotes();
  const general = [];
  let outside = false;
  for (const w of res.warnings) {
    const m = /^(participants_age|bmi_baseline|hba1c_percent_baseline) = /.exec(w);
    if (m) {
      outside = true;
      setFieldNote(m[1], `${FIELD_NAMES[m[1]]} is outside the range the model was trained on, so the forecast may be less reliable.`);
    } else {
      general.push(plainWords(w));
    }
  }
  $("band-note").hidden = !general.length;
  $("band-note").textContent = general.join(" ");
  return outside;
}

function renderChips(res, outside) {
  const box = $("chips");
  box.innerHTML = "";
  const add = (text, cls = "") => {
    const c = document.createElement("span"); c.className = `chip ${cls}`; c.textContent = text; box.appendChild(c);
  };
  add(res.input_mode === "glucose_plus_profile" ? "Glucose + profile" : "Glucose only");
  if (selectedSource() !== "csv") add("Synthetic example");
  const pill = document.createElement("button");
  pill.type = "button";
  pill.className = "chip chip-btn";
  pill.id = "wearable-pill";
  pill.textContent = "Wearable: typical values";
  pill.setAttribute("aria-controls", "wearable-panel");
  pill.addEventListener("click", () => setWearableOpen(!wearableOpen));
  box.appendChild(pill);
  if (outside) add("Input outside training range", "note");
  setWearableOpen(wearableOpen);
}

// What fed the forecast: glucose and profile from the user, wearable channels at typical values.
const CHANNEL_GROUPS = [
  ["heart_rate_", "Heart rate"], ["respiratory_rate_", "Breathing rate"],
  ["oxygen_saturation_", "Oxygen saturation"], ["stress_level_", "Stress"], ["sleep_", "Sleep"],
  ["activity_", "Activity and steps"], ["calories_", "Calories"], ["cgm_count", "CGM sample count (glucose sensor)"],
];
let wearableOpen = false;

function setWearableOpen(open) {
  wearableOpen = open;
  $("wearable-panel").hidden = !open;
  for (const id of ["wearable-chip", "wearable-pill"]) {
    const el = $(id);
    if (el) el.setAttribute("aria-expanded", String(open));
  }
  $("wearable-chip").querySelector(".chev").textContent = open ? "−" : "+";
}

function renderSources(res) {
  $("sources").hidden = false;
  $("profile-source-tag").textContent = res.input_mode === "glucose_plus_profile" ? "Provided by you" : "Not used";
  const n = res.filled_channels.length;
  $("wearable-intro").textContent = "The study's wrist device (Garmin Vivosmart 5) records heart rate, breathing rate, " +
    "oxygen saturation, stress, sleep, steps and calories. This demo does not take that data, so " +
    `${n} channels use typical training values.`;
  const dl = $("channel-groups");
  dl.innerHTML = "";
  const used = new Set();
  for (const [prefix, label] of CHANNEL_GROUPS) {
    const names = res.filled_channels.filter((c) => c.startsWith(prefix) && !used.has(c));
    if (!names.length) continue;
    names.forEach((c) => used.add(c));
    const dt = document.createElement("dt"); dt.textContent = label;
    const dd = document.createElement("dd"); dd.textContent = names.join(", ");
    dl.append(dt, dd);
  }
  const rest = res.filled_channels.filter((c) => !used.has(c));
  if (rest.length) {
    const dt = document.createElement("dt"); dt.textContent = "Other";
    const dd = document.createElement("dd"); dd.textContent = rest.join(", ");
    dl.append(dt, dd);
  }
}

function renderAbout(res) {
  const src = selectedSource();
  const ex = examples.find((e) => e.id === src);
  const rows = [
    ["Data", ex ? `${ex.title}. ${ex.label}` : "Your CSV upload"],
    ["Input mode", res.input_mode === "glucose_plus_profile" ? "Glucose + five-field profile" : "Glucose only, no profile"],
    ["History length", `${res.history_hours} hours`],
    ["Last reading", `${mgdl(res.last_observed.glucose_mgdl)} mg/dL at ${clock(res.last_observed.timestamp)}`],
    ["Band", BAND_LABEL[res.input_mode]],
    ["Model version", res.model_version],
  ];
  const dl = $("about-list");
  dl.innerHTML = "";
  for (const [k, v] of rows) {
    const dt = document.createElement("dt"); dt.textContent = k;
    const dd = document.createElement("dd"); dd.textContent = v;
    dl.append(dt, dd);
  }
  $("about-channels").textContent = `Only glucose is measured here. ${res.filled_channels.length} other channels ` +
    "(heart rate, respiratory rate, oxygen saturation, stress, sleep stages, activity and steps, calories, CGM " +
    "sample count) are filled with typical values from training. To the model this reads as a wearer who sat " +
    "still all day. The forecast is a research output, not medical advice, and it never raises alerts.";
  $("about-channel-names").textContent = "Channels filled: " + res.filled_channels.join(", ") + ".";
}

// Small bars for MAE in the accuracy table, scaled to the largest value in the table.
function renderAccuracyBars() {
  const rows = [...document.querySelectorAll(".acc-table tbody tr")];
  const maes = rows.map((r) => Number(r.cells[1].textContent));
  const max = Math.max(...maes);
  rows.forEach((r, i) => {
    const cell = r.cells[1];
    const value = cell.textContent;
    cell.innerHTML = `<span class="mae"><span class="mae-num"></span><span class="mae-bar" aria-hidden="true"><span></span></span></span>`;
    cell.querySelector(".mae-num").textContent = value;
    cell.querySelector(".mae-bar span").style.width = `${(maes[i] / max) * 100}%`;
  });
}

function highlightMode(mode) {
  document.querySelectorAll(".acc-table tbody tr").forEach((r) => r.classList.toggle("current", r.dataset.mode === mode));
}

const cssVar = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const MARKER_MINUTES = new Set([15, 30, 45, 60]);
let lastDrawn = null;      // kept so the chart can be redrawn when the colour scheme changes

function renderLegend(res) {
  const items = [
    ["sw-history", "Measured glucose"],
    ["sw-median", "Forecast (median)"],
    ["sw-band", BAND_LABEL[res.input_mode]],
    ["sw-persist", "Persistence (last value carried forward)"],
  ];
  const box = $("legend");
  box.innerHTML = "";
  for (const [cls, text] of items) {
    const chip = document.createElement("span");
    chip.className = "legend-chip";
    chip.innerHTML = `<span class="swatch ${cls}"></span><span></span>`;
    chip.lastChild.textContent = text;
    box.appendChild(chip);
  }
}

function describeForAssistiveTech(res) {
  const r = (i) => `${mgdl(res.q50[i])} mg/dL (range ${mgdl(res.q10[i])} to ${mgdl(res.q90[i])})`;
  $("chart-summary").textContent = `Last reading ${mgdl(res.last_observed.glucose_mgdl)} mg/dL at ` +
    `${clock(res.last_observed.timestamp)}. Forecast in 15 minutes ${r(2)}, in 30 minutes ${r(5)}, ` +
    `in 45 minutes ${r(8)}, in 60 minutes ${r(11)}. ${BAND_LABEL[res.input_mode]}.`;
}

function drawChart(series, res) {
  lastDrawn = { series, res };
  const c = { history: cssVar("--history"), accent: cssVar("--accent"), soft: cssVar("--accent-soft"),
              persist: cssVar("--persistence"), grid: cssVar("--grid"), muted: cssVar("--muted"),
              zone: cssVar("--forecast-zone"), faint: cssVar("--faint"), surface: cssVar("--surface"),
              text: cssVar("--text"), border: cssVar("--border") };
  const startMin = parseWallClock(series.start).minutes;
  const histX = series.values.map((_, i) => formatWallClock(startMin + i * BIN_MIN));
  const anchorTs = res.last_observed.timestamp;
  const anchorMin = parseWallClock(anchorTs).minutes;
  const last = res.last_observed.glucose_mgdl;
  const fx = [anchorTs].concat(res.timestamps);
  const range = res.q10.map((lo, i) => [mgdl(lo), mgdl(res.q90[i])]);
  const traces = [
    { x: histX, y: series.values, mode: "lines", line: { color: c.history, width: 1.6 },
      hovertemplate: "Measured glucose: %{y:.0f} mg/dL<extra></extra>" },
    { x: fx, y: [last].concat(res.q10), mode: "lines", line: { width: 0 }, hoverinfo: "skip" },
    { x: fx, y: [last].concat(res.q90), mode: "lines", line: { width: 0 }, fill: "tonexty",
      fillcolor: c.soft, hoverinfo: "skip" },
    // Joins the last reading to the first forecast step without a hover entry of its own.
    { x: fx.slice(0, 2), y: [last, res.q50[0]], mode: "lines", line: { color: c.accent, width: 2.4 }, hoverinfo: "skip" },
    { x: res.timestamps, y: res.q50, customdata: range, mode: "lines+markers",
      line: { color: c.accent, width: 2.4 },
      marker: { color: c.accent, size: res.minutes.map((m) => (MARKER_MINUTES.has(m) ? 7 : 0)) },
      hovertemplate: "Forecast (median): %{y:.0f} mg/dL<br>80% range: %{customdata[0]} to %{customdata[1]} mg/dL<extra></extra>" },
    { x: res.timestamps, y: res.persistence, mode: "lines", line: { color: c.persist, width: 1.6, dash: "dash" },
      hovertemplate: "Persistence (last value carried forward): %{y:.0f} mg/dL<extra></extra>" },
  ];
  // Open on the last 6 hours plus the forecast, with a y range fitted to that window.
  const x0 = Math.max(startMin, anchorMin - 360), x1 = anchorMin + 65;
  const visible = series.values.filter((v, i) => v !== null && startMin + i * BIN_MIN >= x0)
    .concat(res.q10, res.q90, [last]);
  const lo = Math.min(...visible), hi = Math.max(...visible), pad = Math.max(5, (hi - lo) * 0.08);
  const layout = {
    margin: { t: 26, r: 12, b: 36, l: 52 }, showlegend: false, hovermode: "x unified",
    paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)",
    font: { family: getComputedStyle(document.body).fontFamily, color: c.muted, size: 12 },
    hoverlabel: { bgcolor: c.surface, bordercolor: c.border, font: { color: c.text, size: 13 } },
    xaxis: { type: "date", range: [formatWallClock(x0), formatWallClock(x1)], gridcolor: c.grid, zeroline: false,
             showline: false, tickformat: "%H:%M", hoverformat: "%H:%M, %b %d", fixedrange: false },
    yaxis: { title: { text: "mg/dL", standoff: 8 }, range: [lo - pad, hi + pad], gridcolor: c.grid,
             zeroline: false, showline: false, tickformat: "d" },
    shapes: [
      { type: "rect", xref: "x", yref: "paper", x0: anchorTs, x1: formatWallClock(x1), y0: 0, y1: 1,
        fillcolor: c.zone, line: { width: 0 }, layer: "below" },
      { type: "line", xref: "x", yref: "paper", x0: anchorTs, x1: anchorTs, y0: 0, y1: 1,
        line: { color: c.faint, width: 1, dash: "dot" } },
    ],
    annotations: [
      { x: anchorTs, y: 1, xref: "x", yref: "paper", yanchor: "bottom", xanchor: "right", xshift: -4, text: "Now",
        showarrow: false, font: { color: c.muted, size: 11 } },
      { x: anchorTs, y: 1, xref: "x", yref: "paper", yanchor: "bottom", xanchor: "left", xshift: 4, text: "Forecast",
        showarrow: false, font: { color: c.muted, size: 11 } },
    ],
  };
  const config = { responsive: true, displaylogo: false, modeBarButtons: [["toImage"]], doubleClick: "autosize",
                   toImageButtonOptions: { filename: "glucose-forecast", scale: 2 } };
  $("chart-empty").hidden = true;
  renderLegend(res);
  describeForAssistiveTech(res);
  Plotly.react("chart", traces, layout, config);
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
  if (!checkProfileFields()) {
    $("errors").hidden = false;
    $("errors").innerHTML = "<strong>The forecast was not run.</strong><p class=\"hint\">Check the profile field marked below it.</p>";
    return;
  }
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
    renderSources(res);
    $("stale").hidden = true;
    hasResult = true;
    renderTiles(res);
    drawChart(series, res);
    renderChips(res, renderWarnings(res));
    renderAbout(res);
    highlightMode(res.input_mode);
  } catch (err) {
    if (myId === requestId) showErrors(["The forecast service did not answer. Please try again."]);
  } finally {
    clearTimeout(slow);
    if (myId === requestId) { $("skeleton").hidden = true; $("go").disabled = false; }
  }
}

// Controls are always open on wider screens and become an accordion on phones.
const wide = window.matchMedia("(min-width: 700px)");
function syncAccordion() {
  document.querySelectorAll(".acc").forEach((d) => {
    d.open = wide.matches;
    d.querySelector("summary").tabIndex = wide.matches ? -1 : 0;
  });
}
function updateSummaries() {
  const src = selectedSource();
  const ex = examples.find((e) => e.id === src);
  $("data-summary").textContent = ex ? `${ex.title} (synthetic)` : src === "csv" ? "CSV upload" : "";
  $("profile-summary").textContent = $("use-profile").checked ? "On, five fields" : "Off";
}

async function init() {
  syncAccordion();
  wide.addEventListener("change", syncAccordion);
  document.querySelectorAll(".acc > summary").forEach((s) =>
    s.addEventListener("click", (ev) => { if (wide.matches) ev.preventDefault(); }));
  // Redraw the chart with the new colours when the system switches between light and dark.
  window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => {
    if (lastDrawn) drawChart(lastDrawn.series, lastDrawn.res);
  });
  document.addEventListener("change", updateSummaries);
  const data = await (await fetch("/v1/examples")).json();
  examples = data.examples;
  renderExamples(data.label);
  renderAccuracyBars();
  document.querySelectorAll('input[name="source"]').forEach((r) => r.addEventListener("change", onSourceChange));
  $("csv").addEventListener("change", onCsvChosen);
  $("hours").addEventListener("change", onCsvChosen);
  $("use-profile").addEventListener("change", () => { $("profile").disabled = !$("use-profile").checked; markStale(); });
  $("profile").addEventListener("input", markStale);
  $("hours").addEventListener("change", markStale);
  $("go").addEventListener("click", onForecast);
  $("wearable-chip").addEventListener("click", () => setWearableOpen(!wearableOpen));
  const first = document.querySelector('input[name="source"]');
  first.checked = true;
  updateSummaries();
  onSourceChange();          // show the first example's forecast on arrival
}

init();
