// Page logic for the glucose forecast demo.
// The forecasting architecture is SSM-CGM-Stream by Shakson Isaac (Isaac, Collin and
// Patel, arXiv:2510.04386). Research prototype, not medical advice, never an alert.
// The page draws no threshold lines and does not colour or flag low values.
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

function showErrors(messages) {
  const box = $("errors");
  if (!messages.length) { box.hidden = true; box.innerHTML = ""; return; }
  box.hidden = false;
  box.innerHTML = "<strong>The forecast was not run:</strong><ul></ul>";
  const ul = box.querySelector("ul");
  for (const msg of messages) { const li = document.createElement("li"); li.textContent = msg; ul.appendChild(li); }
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
    if (!t) throw new Error(`Row ${i + 2}: timestamp is not an ISO date and time.`);
    if (t.seconds !== 0 || t.minutes % BIN_MIN !== 0) {
      throw new Error(`Row ${i + 2}: timestamps must sit on the 5 minute grid (minutes divisible by 5).`);
    }
    if (rows.has(t.minutes)) throw new Error(`Row ${i + 2}: duplicate timestamp.`);
    const raw = cells[ig];
    const v = raw === undefined || raw === "" || /^(na|nan|null)$/i.test(raw) ? null : Number(raw);
    if (v !== null && !Number.isFinite(v)) throw new Error(`Row ${i + 2}: glucose_mgdl is not a number.`);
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
  const src = $("source").value;
  if (src === "csv") {
    if (!csvSeries) throw new Error("Choose a CSV file first.");
    return csvSeries;
  }
  const ex = examples.find((e) => e.id === src);
  return { start: ex.start, values: ex.glucose_mgdl };
}

function readProfile() {
  if (!$("use-profile").checked) return null;
  const p = {};
  for (const f of PROFILE_FIELDS) {
    const el = $(f);
    if (el.tagName === "SELECT") { p[f] = el.value; continue; }
    if (el.value === "") throw new Error("Fill in all five profile fields, or untick Use a profile.");
    p[f] = Number(el.value);
  }
  return p;
}

function fillProfile(profile) {
  for (const f of PROFILE_FIELDS) $(f).value = profile[f];
}

function onSourceChange() {
  const src = $("source").value;
  const ex = examples.find((e) => e.id === src);
  $("csv-box").hidden = src !== "csv";
  $("synthetic-label").hidden = !ex;
  $("synthetic-label").textContent = ex ? ex.label : "";
  $("example-description").textContent = ex ? ex.description : "";
  if (ex) fillProfile(ex.profile);
}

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
  } catch (err) { showErrors([err.message]); }
}

function drawChart(series, res) {
  const histX = series.values.map((_, i) =>
    formatWallClock(parseWallClock(series.start).minutes + i * BIN_MIN));
  const anchor = [res.last_observed.timestamp];
  const fx = anchor.concat(res.timestamps);
  const g0 = [res.last_observed.glucose_mgdl];
  const band = BAND_LABEL[res.input_mode];
  const traces = [
    { x: histX, y: series.values, name: "Measured glucose (history)", mode: "lines",
      line: { color: "#3a3a40", width: 1.6 }, connectgaps: false },
    { x: fx, y: g0.concat(res.q10), name: "q10", mode: "lines", line: { width: 0 },
      showlegend: false, hoverinfo: "skip" },
    { x: fx, y: g0.concat(res.q90), name: band, mode: "lines", fill: "tonexty",
      fillcolor: "rgba(47,93,138,0.18)", line: { width: 0 } },
    { x: fx, y: g0.concat(res.q50), name: "Forecast (q50)", mode: "lines",
      line: { color: "#2f5d8a", width: 2.4 } },
    { x: fx, y: g0.concat(res.persistence), name: "Persistence (last value carried forward)", mode: "lines",
      line: { color: "#7a7a85", width: 1.6, dash: "dash" } },
  ];
  // Open on the last 6 hours plus the forecast; double-click the chart to see the whole history.
  const anchorMin = parseWallClock(res.last_observed.timestamp).minutes;
  const layout = {
    margin: { t: 10, r: 10, b: 40, l: 55 }, hovermode: "x unified",
    xaxis: { title: "Local time (double-click to show the whole history)", type: "date",
             range: [formatWallClock(Math.max(parseWallClock(series.start).minutes, anchorMin - 360)),
                     formatWallClock(anchorMin + 65)] },
    yaxis: { title: "Glucose (mg/dL)", rangemode: "normal" },
    legend: { orientation: "h", y: -0.18 },
  };
  Plotly.react("chart", traces, layout, { responsive: true, displaylogo: false });
}

async function onForecast() {
  showErrors([]);
  let series, profile;
  try { series = currentSeries(); profile = readProfile(); } catch (err) { showErrors([err.message]); return; }
  const body = { start: series.start, interval_minutes: BIN_MIN, glucose_mgdl: series.values };
  if (profile) body.profile = profile;
  $("go").disabled = true;
  try {
    const r = await fetch("/v1/forecast", { method: "POST", headers: { "content-type": "application/json" },
                                             body: JSON.stringify(body) });
    const res = await r.json();
    if (!r.ok) { showErrors(Array.isArray(res.detail) ? res.detail : [String(res.detail)]); return; }
    const filled = $("filled");
    filled.hidden = false;
    filled.innerHTML = "<span></span><details><summary>Show the channel names</summary><p></p></details>";
    filled.querySelector("span").textContent = `Only glucose is measured here. ${res.filled_channels.length} other ` +
      "channels (heart rate, respiratory rate, oxygen saturation, stress, sleep stages, activity and steps, " +
      "calories, CGM sample count) are filled with typical values from training.";
    filled.querySelector("p").textContent = res.filled_channels.join(", ");
    const warn = $("warnings");
    warn.innerHTML = "";
    warn.hidden = !res.warnings.length;
    for (const w of res.warnings) { const li = document.createElement("li"); li.textContent = w; warn.appendChild(li); }
    $("notice").textContent = res.notice;
    $("meta").textContent = `Input mode: ${res.input_mode === "glucose_plus_profile" ? "glucose + five-field profile" : "glucose only"}. ` +
      `History: ${res.history_hours} hours. Model version: ${res.model_version}.`;
    drawChart(series, res);
  } catch (err) {
    showErrors(["The forecast service did not answer: " + err.message]);
  } finally { $("go").disabled = false; }
}

async function init() {
  const data = await (await fetch("/v1/examples")).json();
  examples = data.examples;
  const sel = $("source");
  for (const e of examples) sel.add(new Option(`Example: ${e.title} (synthetic)`, e.id));
  sel.add(new Option("Upload a CSV", "csv"));
  sel.addEventListener("change", onSourceChange);
  $("csv").addEventListener("change", onCsvChosen);
  $("hours").addEventListener("change", onCsvChosen);
  $("use-profile").addEventListener("change", () => { $("profile").disabled = !$("use-profile").checked; });
  $("go").addEventListener("click", onForecast);
  onSourceChange();
}

init();
