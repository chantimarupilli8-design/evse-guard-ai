/* EVSE Guard AI — Frontend Controller */

const state = {
  bootstrap: null,
  dashboard: null,
  liveEval: null,
  refMetrics: null,
  metricsMode: "live",
  lastBatch: null,
  lastSingle: null,
  activeHead: "avg",
  charts: {},
  historyItems: [],
};

const VIEW_META = {
  overview: ["Security Overview", "Transformer-based intrusion detection for EVSE charging infrastructure"],
  analyze: ["Analyze CSV Dataset", "Upload EVSE traffic CSV files through the 8-step preprocessing & PyTorch pipeline"],
  inspector: ["Live Flow Inspector", "Single-flow Transformer inference with Multi-Head Self-Attention heatmap"],
  history: ["Detection History Log", "Persistent SQLite audit records across all uploads and inspections"],
  metrics: ["Model & Performance Metrics", "Compare live executed PyTorch metrics with Report Chapter 5.4 reference values"],
  about: ["About Project Report", "VIIT Department of IT · Design Thinking & Innovation (2026–27)"],
};

const CLASS_COLORS = ["#10b981", "#f43f5e", "#f59e0b", "#8b5cf6", "#06b6d4"];
const CLASS_SHORT = ["Normal", "DoS", "Tampering", "Unauthorized", "Malware"];
const CLASS_NAMES = [
  "Normal Traffic",
  "DoS Attack",
  "Data Tampering",
  "Unauthorized Access",
  "Malware-related Activity",
];

function $(id) { return document.getElementById(id); }

function fmtNum(n) {
  return Number(n ?? 0).toLocaleString("en-IN");
}

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function showToast(msg, isError = false) {
  const el = document.createElement("div");
  el.className = "toast" + (isError ? " error" : "");
  el.textContent = msg;
  $("toastContainer").appendChild(el);
  setTimeout(() => el.remove(), 3600);
}

function chartPalette() {
  const isLight = document.documentElement.getAttribute("data-theme") === "light";
  return {
    text: isLight ? "#334155" : "#94a3b8",
    grid: isLight ? "rgba(15,23,42,0.08)" : "rgba(148,163,184,0.12)",
  };
}

function upsertChart(key, canvasId, config) {
  const canvas = $(canvasId);
  if (!canvas || typeof Chart === "undefined") return;
  if (state.charts[key]) {
    state.charts[key].destroy();
  }
  state.charts[key] = new Chart(canvas.getContext("2d"), config);
}

/* ================= NAVIGATION ================= */
function switchView(view) {
  document.querySelectorAll(".nav-item").forEach(btn => {
    btn.classList.toggle("active", btn.dataset.view === view);
  });
  document.querySelectorAll(".view").forEach(sec => {
    sec.classList.toggle("active", sec.id === `view-${view}`);
  });
  const [title, sub] = VIEW_META[view] || ["EVSE Guard AI", ""];
  $("pageTitle").textContent = title;
  $("pageSubtitle").textContent = sub;
  $("sidebar").classList.remove("open");

  if (view === "overview") refreshDashboard();
  if (view === "history") loadHistory();
  if (view === "metrics") renderMetricsView();
}

function initNav() {
  document.querySelectorAll(".nav-item").forEach(btn => {
    btn.addEventListener("click", () => switchView(btn.dataset.view));
  });
  document.querySelectorAll("[data-jump]").forEach(btn => {
    btn.addEventListener("click", () => switchView(btn.dataset.jump));
  });
  $("menuBtn").addEventListener("click", () => $("sidebar").classList.add("open"));
  $("sidebarClose").addEventListener("click", () => $("sidebar").classList.remove("open"));
  $("quickSampleBtn").addEventListener("click", () => {
    window.location.href = "/api/sample-csv";
  });
}

/* ================= THEME ================= */
function applyTheme(theme) {
  document.documentElement.setAttribute("data-theme", theme);
  localStorage.setItem("evse-theme", theme);
  $("iconSun").style.display = theme === "dark" ? "block" : "none";
  $("iconMoon").style.display = theme === "light" ? "block" : "none";
  // Re-render charts so axis text matches theme
  if (state.dashboard) renderOverviewCharts();
  if (state.lastBatch) renderBatchChart();
  if (state.lastSingle) renderInspectorChart();
  if (state.liveEval) renderMetricsView();
}

function initTheme() {
  const saved = localStorage.getItem("evse-theme") || "dark";
  applyTheme(saved);
  $("themeToggle").addEventListener("click", () => {
    const cur = document.documentElement.getAttribute("data-theme");
    applyTheme(cur === "dark" ? "light" : "dark");
  });
}

/* ================= BOOTSTRAP ================= */
async function boot() {
  try {
    const res = await fetch("/api/bootstrap");
    if (!res.ok) throw new Error("Failed to load application data");
    const data = await res.json();
    state.bootstrap = data;
    state.dashboard = data.dashboard;
    state.liveEval = data.live_evaluation;
    state.refMetrics = data.report_reference;

    const cfg = data.live_evaluation?.config || data.default_model_config;
    $("sidebarEngineLabel").textContent = data.live_evaluation?.framework || "PyTorch Transformer";
    $("sidebarModelMeta").textContent = `${cfg.encoder_layers} Layers · ${cfg.attention_heads} Heads · Dim ${cfg.embedding_dim}`;

    renderOverview();
    renderPresets();
    renderAboutView();
    renderMetricsView();

    // Run initial preset classification so Live Inspector opens with real attention weights
    if (data.presets?.length) {
      loadPreset(data.presets[0], false);
    }
  } catch (err) {
    showToast(err.message, true);
  }
}

/* ================= OVERVIEW ================= */
async function refreshDashboard() {
  try {
    const res = await fetch("/api/dashboard");
    state.dashboard = await res.json();
    renderOverview();
  } catch (_) {}
}

function renderOverview() {
  const d = state.dashboard;
  if (!d) return;
  $("kpiTotal").textContent = fmtNum(d.total_records);
  $("kpiBatches").textContent = `${fmtNum(d.batches_count)} batch${d.batches_count === 1 ? "" : "es"} stored`;
  $("kpiNormal").textContent = fmtNum(d.normal_count);
  $("kpiDos").textContent = fmtNum(d.dos_count);
  $("kpiTampering").textContent = fmtNum(d.tampering_count);
  $("kpiUnauth").textContent = fmtNum(d.unauth_count);
  $("kpiMalware").textContent = fmtNum(d.malware_count);
  $("overviewThreatTag").textContent = `Threat Rate: ${d.threat_rate}%`;

  const liveAcc = state.liveEval?.metrics?.accuracy ?? "--";
  $("heroAccuracy").textContent = `${liveAcc}%`;
  $("heroConfidence").textContent = `Avg Conf: ${d.avg_confidence}%`;

  renderOverviewCharts();

  const bList = $("recentBatchesList");
  if (!d.recent_batches.length) {
    bList.innerHTML = `<p class="card-sub">No batches recorded yet.</p>`;
  } else {
    bList.innerHTML = d.recent_batches.map(b => `
      <div class="batch-item">
        <div>
          <strong title="${escapeHtml(b.batch_name)}">${escapeHtml(b.batch_name)}</strong>
          <small>${escapeHtml(b.source_type)} · ${escapeHtml(b.created_at)}</small>
        </div>
        <div class="batch-right">
          <div class="mono"><strong>${fmtNum(b.total_records)}</strong> rows</div>
          <small>${b.accuracy != null ? `Acc ${b.accuracy}%` : `Conf ${b.avg_confidence}%`}</small>
        </div>
      </div>
    `).join("");
  }

  const tbody = $("overviewRecentBody");
  if (!d.recent_records.length) {
    tbody.innerHTML = `<tr><td colspan="6" class="card-sub">No records stored yet.</td></tr>`;
  } else {
    tbody.innerHTML = d.recent_records.map(r => `
      <tr>
        <td class="mono">#${r.id}</td>
        <td class="mono">${escapeHtml(r.timestamp)}</td>
        <td class="mono">${fmtNum(r.packet_count)} / ${fmtNum(r.byte_count)}</td>
        <td><span class="badge badge-c${r.predicted_class}">${escapeHtml(r.predicted_label)}</span></td>
        <td class="mono">${r.confidence.toFixed(1)}%</td>
        <td><span class="badge ${r.status === "Safe" ? "badge-safe" : "badge-attack"}">${escapeHtml(r.status)}</span></td>
      </tr>
    `).join("");
  }
}

function renderOverviewCharts() {
  const d = state.dashboard;
  if (!d) return;
  const pal = chartPalette();

  upsertChart("ovDist", "overviewDistChart", {
    type: "bar",
    data: {
      labels: CLASS_SHORT,
      datasets: [{
        label: "Records",
        data: d.class_counts,
        backgroundColor: CLASS_COLORS.map(c => c + "cc"),
        borderColor: CLASS_COLORS,
        borderWidth: 1.5,
        borderRadius: 7,
      }],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        x: { ticks: { color: pal.text }, grid: { display: false } },
        y: { beginAtZero: true, ticks: { color: pal.text }, grid: { color: pal.grid } },
      },
    },
  });

  upsertChart("ovShare", "overviewShareChart", {
    type: "doughnut",
    data: {
      labels: ["Normal Traffic", "Cyberattacks"],
      datasets: [{
        data: [d.normal_count, d.attacks_total],
        backgroundColor: ["#10b981cc", "#f43f5ecc"],
        borderColor: ["#10b981", "#f43f5e"],
        borderWidth: 1.5,
        hoverOffset: 6,
      }],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      cutout: "66%",
      plugins: {
        legend: { position: "bottom", labels: { color: pal.text, padding: 14 } },
      },
    },
  });
}

/* ================= ANALYZE CSV ================= */
function setPipelineState(doneCount, statusText) {
  $("pipelineStateTag").textContent = statusText;
  document.querySelectorAll(".pipe-step").forEach(el => {
    const n = Number(el.dataset.step);
    el.classList.toggle("done", n <= doneCount);
    el.classList.toggle("active", n === doneCount + 1 && doneCount < 8 && statusText === "Processing…");
  });
}

function initUpload() {
  const dz = $("csvDropzone");
  const input = $("csvFileInput");

  dz.addEventListener("click", () => input.click());
  dz.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") input.click(); });
  dz.addEventListener("dragover", e => { e.preventDefault(); dz.classList.add("dragover"); });
  dz.addEventListener("dragleave", () => dz.classList.remove("dragover"));
  dz.addEventListener("drop", e => {
    e.preventDefault();
    dz.classList.remove("dragover");
    const file = e.dataTransfer.files?.[0];
    if (file) uploadCsvFile(file);
  });
  input.addEventListener("change", () => {
    if (input.files?.[0]) uploadCsvFile(input.files[0]);
    input.value = "";
  });

  $("runDemo50").addEventListener("click", () => runDemoBatch(50));
  $("runDemo500").addEventListener("click", () => runDemoBatch(500));
  $("batchClassFilter").addEventListener("change", renderBatchTable);
  $("exportBatchBtn").addEventListener("click", exportCurrentBatchCsv);
}

async function uploadCsvFile(file) {
  $("uploadError").style.display = "none";
  setPipelineState(1, "Processing…");
  const formData = new FormData();
  formData.append("file", file);
  try {
    const timer = setInterval(() => {
      const done = document.querySelectorAll(".pipe-step.done").length;
      if (done < 6) setPipelineState(done + 1, "Processing…");
    }, 120);
    const res = await fetch("/api/predict/csv", { method: "POST", body: formData });
    clearInterval(timer);
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Upload failed");
    setPipelineState(8, "Complete");
    handleBatchResult(data);
    showToast(`Classified ${fmtNum(data.summary.total_records)} records from ${data.filename}`);
  } catch (err) {
    setPipelineState(0, "Error");
    $("uploadError").textContent = err.message;
    $("uploadError").style.display = "block";
    showToast(err.message, true);
  }
}

async function runDemoBatch(count) {
  $("uploadError").style.display = "none";
  setPipelineState(3, "Processing…");
  try {
    const res = await fetch("/api/predict/demo", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ count }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Demo run failed");
    setPipelineState(8, "Complete");
    handleBatchResult(data);
    showToast(`Demo complete: ${fmtNum(data.summary.total_records)} records classified & saved to SQLite`);
  } catch (err) {
    setPipelineState(0, "Error");
    showToast(err.message, true);
  }
}

function handleBatchResult(data) {
  state.lastBatch = data;
  $("analyzeResultsWrap").style.display = "block";
  $("batchTotal").textContent = fmtNum(data.summary.total_records);
  $("batchFilename").textContent = data.filename;
  $("batchNormal").textContent = fmtNum(data.summary.normal_count);
  $("batchAttacks").textContent = fmtNum(data.summary.attacks_total);
  $("batchConf").textContent = `${data.summary.avg_confidence}%`;
  $("batchAcc").textContent = data.summary.batch_accuracy != null ? `${data.summary.batch_accuracy}%` : "No Labels";
  const ps = data.parse_stats;
  $("batchPrepNote").textContent = `${ps.duplicates_removed} dups · ${ps.missing_values_handled} imputed`;
  $("batchTableMeta").textContent = `Batch #${data.batch_id} · ${data.filename} (${fmtNum(data.results.length)} records)`;

  renderBatchChart();
  renderBatchTable();
  refreshDashboard();
}

function renderBatchChart() {
  if (!state.lastBatch) return;
  const pal = chartPalette();
  upsertChart("batchDist", "batchDistChart", {
    type: "bar",
    data: {
      labels: CLASS_SHORT,
      datasets: [{
        label: "Predicted",
        data: state.lastBatch.summary.class_counts,
        backgroundColor: CLASS_COLORS.map(c => c + "cc"),
        borderColor: CLASS_COLORS,
        borderWidth: 1.5,
        borderRadius: 7,
      }],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        x: { ticks: { color: pal.text }, grid: { display: false } },
        y: { beginAtZero: true, ticks: { color: pal.text }, grid: { color: pal.grid } },
      },
    },
  });
}

function renderBatchTable() {
  if (!state.lastBatch) return;
  const filter = $("batchClassFilter").value;
  let rows = state.lastBatch.results;
  if (filter !== "") rows = rows.filter(r => String(r.predicted_class) === filter);
  const viewRows = rows.slice(0, 250);
  $("batchResultsBody").innerHTML = viewRows.map(r => {
    const f = r.features;
    const matchHtml = r.true_class == null
      ? `<span class="tag">—</span>`
      : r.correct
        ? `<span class="badge badge-safe">✓ Match</span>`
        : `<span class="badge badge-attack">Exp: ${escapeHtml(CLASS_SHORT[r.true_class])}</span>`;
    return `
      <tr>
        <td class="mono">${r.row_index}</td>
        <td class="mono">${f.flow_duration}</td>
        <td class="mono">${f.protocol_code}</td>
        <td class="mono">${f.source_port}→${f.dest_port}</td>
        <td class="mono">${fmtNum(f.packet_count)}</td>
        <td class="mono">${fmtNum(f.byte_count)}</td>
        <td class="mono">${f.failed_auth_count}</td>
        <td class="mono">${f.data_change_flag}</td>
        <td><span class="badge badge-c${r.predicted_class}">${escapeHtml(r.predicted_label)}</span></td>
        <td class="mono">${r.confidence.toFixed(1)}%</td>
        <td>${matchHtml}</td>
      </tr>`;
  }).join("");
}

function exportCurrentBatchCsv() {
  if (!state.lastBatch) return;
  const headers = ["row_index", "flow_duration", "protocol_code", "source_port", "dest_port", "packet_count", "byte_count", "avg_packet_size", "failed_auth_count", "data_change_flag", "predicted_class", "predicted_label", "confidence", "status"];
  const lines = [headers.join(",")];
  state.lastBatch.results.forEach(r => {
    const f = r.features;
    lines.push([
      r.row_index, f.flow_duration, f.protocol_code, f.source_port, f.dest_port,
      f.packet_count, f.byte_count, f.avg_packet_size, f.failed_auth_count, f.data_change_flag,
      r.predicted_class, `"${r.predicted_label}"`, r.confidence, r.status,
    ].join(","));
  });
  const blob = new Blob([lines.join("\n")], { type: "text/csv" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `evse_results_batch_${state.lastBatch.batch_id}.csv`;
  a.click();
}

/* ================= LIVE INSPECTOR & ATTENTION HEATMAP ================= */
function renderPresets() {
  const presets = state.bootstrap?.presets || [];
  $("presetButtons").innerHTML = presets.map((p, idx) => `
    <button type="button" class="preset-btn" data-preset="${idx}">
      <strong>${escapeHtml(p.title)}</strong>
      <span>${escapeHtml(p.expected)}</span>
    </button>
  `).join("");
  document.querySelectorAll(".preset-btn").forEach(btn => {
    btn.addEventListener("click", () => {
      loadPreset(presets[Number(btn.dataset.preset)], false);
    });
  });
}

function loadPreset(preset, save = false) {
  const form = $("inspectorForm");
  Object.entries(preset.features).forEach(([k, v]) => {
    if (form.elements[k]) form.elements[k].value = v;
  });
  runSinglePrediction(save);
}

function initInspector() {
  $("inspectorForm").addEventListener("submit", e => {
    e.preventDefault();
    runSinglePrediction($("inspSaveHistory").checked);
  });
  document.querySelectorAll("#headSelector .seg-btn").forEach(btn => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#headSelector .seg-btn").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      state.activeHead = btn.dataset.head;
      renderAttentionHeatmap();
    });
  });
}

async function runSinglePrediction(saveToHistory = true) {
  const form = $("inspectorForm");
  const payload = {
    flow_duration: Number(form.elements.flow_duration.value),
    protocol_code: Number(form.elements.protocol_code.value),
    source_port: Number(form.elements.source_port.value),
    dest_port: Number(form.elements.dest_port.value),
    packet_count: Number(form.elements.packet_count.value),
    byte_count: Number(form.elements.byte_count.value),
    avg_packet_size: Number(form.elements.avg_packet_size.value),
    failed_auth_count: Number(form.elements.failed_auth_count.value),
    data_change_flag: Number(form.elements.data_change_flag.value),
    save_to_history: saveToHistory,
  };
  try {
    const res = await fetch("/api/predict/single", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Prediction failed");
    state.lastSingle = data;

    const color = CLASS_COLORS[data.predicted_class];
    $("verdictBox").style.borderLeftColor = color;
    $("inspPredLabel").textContent = data.predicted_label;
    $("inspPredLabel").style.color = color;
    $("inspPredMeta").textContent = `Confidence: ${data.confidence.toFixed(2)}% · Severity: ${data.severity} · Class ${data.predicted_class}`;
    const badge = $("inspStatusBadge");
    badge.className = `badge ${data.status === "Safe" ? "badge-safe" : "badge-attack"}`;
    badge.textContent = data.status === "Safe" ? "Normal / Safe" : "Attack Detected";

    $("featureImportanceChips").innerHTML = data.attention.feature_importance
      .slice(0, 5)
      .map(fi => `<span class="chip">${escapeHtml(fi.feature)}: ${fi.weight}%</span>`)
      .join("");

    renderInspectorChart();
    renderAttentionHeatmap();
    if (saveToHistory) {
      showToast(`Classified as ${data.predicted_label} (${data.confidence.toFixed(1)}%) and saved to SQLite`);
      refreshDashboard();
    }
  } catch (err) {
    showToast(err.message, true);
  }
}

function renderInspectorChart() {
  const data = state.lastSingle;
  if (!data) return;
  const pal = chartPalette();
  upsertChart("inspProb", "inspectorProbChart", {
    type: "bar",
    data: {
      labels: data.probabilities.map(p => p.short),
      datasets: [{
        label: "Probability (%)",
        data: data.probabilities.map(p => p.probability),
        backgroundColor: CLASS_COLORS.map(c => c + "cc"),
        borderColor: CLASS_COLORS,
        borderWidth: 1.5,
        borderRadius: 6,
      }],
    },
    options: {
      indexAxis: "y",
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        x: { min: 0, max: 100, ticks: { color: pal.text, callback: v => v + "%" }, grid: { color: pal.grid } },
        y: { ticks: { color: pal.text }, grid: { display: false } },
      },
    },
  });
}

function renderAttentionHeatmap() {
  const data = state.lastSingle;
  if (!data) return;
  const labels = (state.bootstrap?.features || []).map(f => f.short);
  const matrix = state.activeHead === "avg"
    ? data.attention.last_layer_avg
    : data.attention.heads[Number(state.activeHead)];

  const maxVal = Math.max(0.25, ...matrix.flat());
  const isLight = document.documentElement.getAttribute("data-theme") === "light";

  let html = `<table class="heatmap-table"><thead><tr><th>Query ↓ / Key →</th>`;
  labels.forEach(l => { html += `<th>${escapeHtml(l)}</th>`; });
  html += `</tr></thead><tbody>`;
  matrix.forEach((row, i) => {
    html += `<tr><th class="row-label">${escapeHtml(labels[i])}</th>`;
    row.forEach((val, j) => {
      const ratio = Math.min(1, val / maxVal);
      const bg = isLight
        ? `rgba(16, 185, 129, ${(0.05 + ratio * 0.78).toFixed(2)})`
        : `rgba(16, 185, 129, ${(0.06 + ratio * 0.85).toFixed(2)})`;
      const fg = ratio > 0.55 ? "#ffffff" : (isLight ? "#0f172a" : "#cbd5e1");
      html += `<td class="heatmap-cell" style="background:${bg};color:${fg}" title="${labels[i]} → ${labels[j]}: ${val}">${val.toFixed(2)}</td>`;
    });
    html += `</tr>`;
  });
  html += `</tbody></table>`;
  $("attentionHeatmap").innerHTML = html;
}

/* ================= HISTORY LOG ================= */
function initHistory() {
  ["historySearch", "historyClassFilter", "historyStatusFilter", "historyBatchFilter"].forEach(id => {
    $(id).addEventListener("input", () => loadHistory());
    $(id).addEventListener("change", () => loadHistory());
  });
  $("clearHistoryBtn").addEventListener("click", async () => {
    if (!confirm("Delete all stored detection history records from SQLite?")) return;
    await fetch("/api/history", { method: "DELETE" });
    showToast("SQLite detection history cleared");
    loadHistory();
    refreshDashboard();
  });
}

async function loadHistory() {
  const params = new URLSearchParams();
  const s = $("historySearch").value.trim();
  const cf = $("historyClassFilter").value;
  const sf = $("historyStatusFilter").value;
  const bf = $("historyBatchFilter").value;
  if (s) params.set("search", s);
  if (cf !== "") params.set("class_filter", cf);
  if (sf !== "") params.set("status_filter", sf);
  if (bf !== "") params.set("batch_id", bf);
  params.set("limit", "250");

  try {
    const res = await fetch(`/api/history?${params.toString()}`);
    const data = await res.json();
    state.historyItems = data.items;
    $("historyCountMeta").textContent = `Showing ${fmtNum(data.items.length)} of ${fmtNum(data.total)} matching records in SQLite`;

    // Populate batch dropdown preserving selection
    const curB = $("historyBatchFilter").value;
    $("historyBatchFilter").innerHTML = `<option value="">All Batches</option>` +
      data.batches.map(b => `<option value="${b.id}" ${String(b.id) === curB ? "selected" : ""}>#${b.id} ${escapeHtml(b.batch_name)} (${b.total_records})</option>`).join("");

    $("exportHistoryBtn").href = bf ? `/api/history/export?batch_id=${bf}` : "/api/history/export";

    const tbody = $("historyTableBody");
    if (!data.items.length) {
      tbody.innerHTML = `<tr><td colspan="13" class="card-sub">No matching records found.</td></tr>`;
      return;
    }
    tbody.innerHTML = data.items.map((r, idx) => `
      <tr>
        <td class="mono">#${r.id}</td>
        <td class="mono">${escapeHtml(r.timestamp)}</td>
        <td>${escapeHtml(r.source_type)}</td>
        <td class="mono">${r.flow_duration}</td>
        <td class="mono">${r.protocol_code}</td>
        <td class="mono">${fmtNum(r.packet_count)}</td>
        <td class="mono">${fmtNum(r.byte_count)}</td>
        <td class="mono">${r.failed_auth_count}</td>
        <td class="mono">${r.data_change_flag}</td>
        <td><span class="badge badge-c${r.predicted_class}">${escapeHtml(r.predicted_label)}</span></td>
        <td class="mono">${r.confidence.toFixed(1)}%</td>
        <td><span class="badge ${r.status === "Safe" ? "badge-safe" : "badge-attack"}">${escapeHtml(r.status)}</span></td>
        <td><button class="btn btn-ghost btn-xs" onclick="openRecordModal(${idx})">Inspect</button></td>
      </tr>
    `).join("");
  } catch (err) {
    showToast("Could not load history log", true);
  }
}

window.openRecordModal = function(idx) {
  const r = state.historyItems[idx];
  if (!r) return;
  $("modalTitle").textContent = `Record #${r.id} · ${r.predicted_label}`;
  const probRows = (r.probabilities || []).map((p, i) => `
    <div class="kv-row"><span>${escapeHtml(CLASS_NAMES[i])}</span><strong>${Number(p).toFixed(2)}%</strong></div>
  `).join("");
  $("modalBody").innerHTML = `
    <div style="margin-bottom:14px;">
      <span class="badge badge-c${r.predicted_class}">${escapeHtml(r.predicted_label)}</span>
      <span class="badge ${r.status === "Safe" ? "badge-safe" : "badge-attack"}" style="margin-left:6px;">${escapeHtml(r.status)} · ${escapeHtml(r.severity)}</span>
    </div>
    <div class="subhead">Input Features</div>
    <div class="kv-list" style="margin-bottom:14px;">
      <div class="kv-row"><span>Flow Duration</span><strong>${r.flow_duration} s</strong></div>
      <div class="kv-row"><span>Protocol Code</span><strong>${r.protocol_code}</strong></div>
      <div class="kv-row"><span>Source → Dest Port</span><strong>${r.source_port} → ${r.dest_port}</strong></div>
      <div class="kv-row"><span>Packet Count</span><strong>${fmtNum(r.packet_count)}</strong></div>
      <div class="kv-row"><span>Byte Count</span><strong>${fmtNum(r.byte_count)} bytes</strong></div>
      <div class="kv-row"><span>Avg Packet Size</span><strong>${r.avg_packet_size} bytes</strong></div>
      <div class="kv-row"><span>Failed Auth Count</span><strong>${r.failed_auth_count}</strong></div>
      <div class="kv-row"><span>Data Change Flag</span><strong>${r.data_change_flag}</strong></div>
    </div>
    <div class="subhead">Softmax Class Probabilities</div>
    <div class="kv-list">${probRows || "<div class='card-sub'>No vector saved.</div>"}</div>
  `;
  $("detailModal").style.display = "grid";
};

function initModal() {
  $("modalClose").addEventListener("click", () => { $("detailModal").style.display = "none"; });
  $("detailModal").addEventListener("click", e => {
    if (e.target.id === "detailModal") $("detailModal").style.display = "none";
  });
}

/* ================= MODEL & METRICS ================= */
function initMetrics() {
  document.querySelectorAll("#metricsModeSwitch .seg-btn").forEach(btn => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#metricsModeSwitch .seg-btn").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      state.metricsMode = btn.dataset.mode;
      renderMetricsView();
    });
  });

  $("openRetrainBtn").addEventListener("click", () => {
    $("retrainPanel").style.display = "block";
  });
  $("closeRetrainBtn").addEventListener("click", () => {
    $("retrainPanel").style.display = "none";
  });
  $("retrainForm").addEventListener("submit", handleRetrain);
}

async function handleRetrain(e) {
  e.preventDefault();
  const f = e.target;
  const payload = {
    epochs: Number(f.epochs.value),
    batch_size: Number(f.batch_size.value),
    learning_rate: Number(f.learning_rate.value),
    dropout: Number(f.dropout.value),
    embed_dim: Number(f.embed_dim.value),
    num_heads: Number(f.num_heads.value),
    num_layers: Number(f.num_layers.value),
  };
  $("startRetrainBtn").disabled = true;
  $("retrainStatus").textContent = `Training PyTorch Transformer (${payload.epochs} epochs on 4,000 synthetic records)…`;
  try {
    const res = await fetch("/api/model/retrain", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Training failed");
    state.liveEval = data.live_evaluation;
    const m = data.live_evaluation.metrics;
    $("retrainStatus").textContent = `✓ Training completed in ${data.live_evaluation.training_seconds}s — Test Accuracy: ${m.accuracy}% (Macro F1: ${m.f1_macro}%)`;
    $("sidebarModelMeta").textContent = `${payload.num_layers} Layers · ${payload.num_heads} Heads · Dim ${payload.embed_dim}`;
    renderMetricsView();
    renderOverview();
    showToast(`Model retrained! Accuracy: ${m.accuracy}%`);
  } catch (err) {
    $("retrainStatus").textContent = `Error: ${err.message}`;
    showToast(err.message, true);
  } finally {
    $("startRetrainBtn").disabled = false;
  }
}

function renderMetricsView() {
  if (!state.liveEval || !state.refMetrics) return;
  const isLive = state.metricsMode === "live";
  const m = isLive ? state.liveEval.metrics : state.refMetrics;
  const totalTest = isLive ? m.total_test_records : state.refMetrics.test_records;

  $("metricsSourceNote").textContent = isLive
    ? `Live Executed Model (${state.liveEval.framework}) · Trained on ${fmtNum(state.liveEval.train_records)} synthetic records, evaluated on ${fmtNum(state.liveEval.test_records)} held-out test records (${state.liveEval.trained_at}).`
    : state.refMetrics.source_note;

  $("metricAcc").textContent = `${m.accuracy.toFixed(2)}%`;
  $("metricCorrect").textContent = `${m.correct_predictions} / ${totalTest} correct`;
  $("metricPrec").textContent = `${m.precision_macro.toFixed(2)}%`;
  $("metricRec").textContent = `${m.recall_macro.toFixed(2)}%`;
  $("metricF1").textContent = `${m.f1_macro.toFixed(2)}%`;
  $("cmTag").textContent = `${fmtNum(totalTest)} test records`;
  $("trainTimeTag").textContent = state.liveEval ? `${state.liveEval.training_seconds}s · ${fmtNum(state.liveEval.param_count)} params` : "--";

  // Confusion Matrix Heatmap
  const cm = m.confusion_matrix;
  const maxCell = Math.max(1, ...cm.flat());
  const isLight = document.documentElement.getAttribute("data-theme") === "light";
  let cmHtml = `<table class="cm-table"><thead><tr><th>Actual ↓ / Pred →</th>`;
  CLASS_SHORT.forEach(s => { cmHtml += `<th>${s}</th>`; });
  cmHtml += `</tr></thead><tbody>`;
  cm.forEach((row, i) => {
    cmHtml += `<tr><th class="row-label">${CLASS_SHORT[i]}</th>`;
    row.forEach((val, j) => {
      const diag = i === j;
      const ratio = val / maxCell;
      const bg = diag
        ? `rgba(16, 185, 129, ${(0.18 + ratio * 0.72).toFixed(2)})`
        : val > 0
          ? `rgba(244, 63, 94, ${(0.14 + Math.min(1, val / 12) * 0.55).toFixed(2)})`
          : (isLight ? "rgba(15,23,42,0.03)" : "rgba(148,163,184,0.05)");
      const fg = (diag && ratio > 0.4) ? "#fff" : (isLight ? "#0f172a" : "#e2e8f0");
      cmHtml += `<td class="cm-cell" style="background:${bg};color:${fg}" title="Actual: ${CLASS_NAMES[i]}, Predicted: ${CLASS_NAMES[j]} (${val})">${val}</td>`;
    });
    cmHtml += `</tr>`;
  });
  cmHtml += `</tbody></table>`;
  $("confusionMatrixWrap").innerHTML = cmHtml;

  // Per-class TP/FP/FN/TN table
  $("perClassTableBody").innerHTML = m.per_class.map(c => `
    <tr>
      <td><span class="badge badge-c${c.class_id}">${escapeHtml(c.name)}</span></td>
      <td class="mono">${c.tp}</td>
      <td class="mono">${c.fp}</td>
      <td class="mono">${c.fn}</td>
      <td class="mono">${c.tn}</td>
      <td class="mono">${c.precision.toFixed(2)}%</td>
      <td class="mono">${c.recall.toFixed(2)}%</td>
      <td class="mono"><strong>${c.f1.toFixed(2)}%</strong></td>
    </tr>
  `).join("");

  const pal = chartPalette();

  // Per-class chart
  upsertChart("perClass", "perClassChart", {
    type: "bar",
    data: {
      labels: CLASS_SHORT,
      datasets: [
        { label: "Precision (%)", data: m.per_class.map(c => c.precision), backgroundColor: "#06b6d4cc", borderRadius: 5 },
        { label: "Recall (%)", data: m.per_class.map(c => c.recall), backgroundColor: "#f59e0bcc", borderRadius: 5 },
        { label: "F1-Score (%)", data: m.per_class.map(c => c.f1), backgroundColor: "#10b981cc", borderRadius: 5 },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { position: "bottom", labels: { color: pal.text } } },
      scales: {
        x: { ticks: { color: pal.text }, grid: { display: false } },
        y: { min: 80, max: 100, ticks: { color: pal.text, callback: v => v + "%" }, grid: { color: pal.grid } },
      },
    },
  });

  // Real training curves from PyTorch
  const hist = state.liveEval.history || [];
  upsertChart("trainCurve", "trainingCurveChart", {
    type: "line",
    data: {
      labels: hist.map(h => `E${h.epoch}`),
      datasets: [
        { label: "Train Accuracy (%)", data: hist.map(h => h.train_acc), borderColor: "#10b981", backgroundColor: "rgba(16,185,129,0.1)", tension: 0.3, yAxisID: "y" },
        { label: "Test Accuracy (%)", data: hist.map(h => h.test_acc), borderColor: "#06b6d4", borderDash: [4, 4], tension: 0.3, yAxisID: "y" },
        { label: "Train Loss", data: hist.map(h => h.train_loss), borderColor: "#f43f5e", tension: 0.3, yAxisID: "y1" },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { position: "bottom", labels: { color: pal.text } } },
      scales: {
        x: { ticks: { color: pal.text }, grid: { display: false } },
        y: { position: "left", ticks: { color: pal.text, callback: v => v + "%" }, grid: { color: pal.grid } },
        y1: { position: "right", ticks: { color: "#f43f5e" }, grid: { display: false } },
      },
    },
  });

  // Model comparison benchmark (poster baselines + live executed transformer)
  const cmpLabels = ["SVM (Poster)", "LSTM (Poster)", "CNN (Poster)", "Transformer (Report)", "Transformer (Live)"];
  const cmpValues = [88.0, 92.0, 94.0, 97.5, state.liveEval.metrics.accuracy];
  upsertChart("modelCmp", "modelCompareChart", {
    type: "bar",
    data: {
      labels: cmpLabels,
      datasets: [{
        label: "Accuracy (%)",
        data: cmpValues,
        backgroundColor: ["#64748baa", "#8b5cf6bb", "#06b6d4bb", "#f59e0bcc", "#10b981dd"],
        borderRadius: 7,
      }],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        x: { ticks: { color: pal.text }, grid: { display: false } },
        y: { min: 80, max: 100, ticks: { color: pal.text, callback: v => v + "%" }, grid: { color: pal.grid } },
      },
    },
  });

  // Model config table
  const cfg = state.liveEval.config;
  const rows = [
    ["Model Architecture", cfg.model],
    ["Encoder Layers", cfg.encoder_layers],
    ["Attention Heads", cfg.attention_heads],
    ["Embedding Dimension", cfg.embedding_dim],
    ["Batch Size", cfg.batch_size],
    ["Training Epochs", cfg.epochs],
    ["Learning Rate", cfg.learning_rate],
    ["Dropout", cfg.dropout],
    ["Optimizer", cfg.optimizer],
    ["Output Classes", cfg.num_classes],
    ["Train / Test Split", "80 : 20"],
  ];
  $("modelConfigTable").innerHTML = rows.map(([k, v]) => `<div class="kv-row"><span>${escapeHtml(k)}</span><strong>${escapeHtml(v)}</strong></div>`).join("");
}

/* ================= ABOUT VIEW ================= */
function renderAboutView() {
  const p = state.bootstrap?.project;
  if (!p) return;

  $("teamGrid").innerHTML = p.team.map(t => `
    <div class="team-card">
      <div class="regd">${escapeHtml(t.regd)}</div>
      <strong>${escapeHtml(t.name)}</strong>
      <small>${escapeHtml(t.full_name)}</small>
    </div>
  `).join("");

  $("sdgGrid").innerHTML = p.sdgs.map(s => `
    <div class="sdg-card" style="border-left-color:${s.color}">
      <div class="sdg-code">
        <span>${escapeHtml(s.code)}</span>
        <span class="tag">${escapeHtml(s.type)}</span>
      </div>
      <p>${escapeHtml(s.title)}</p>
    </div>
  `).join("");

  $("techStackList").innerHTML = p.tech_stack.map(t => `
    <div class="kv-row"><span>${escapeHtml(t.category)}</span><strong>${escapeHtml(t.tool)}</strong></div>
  `).join("");

  $("testCasesBody").innerHTML = p.test_cases.map(tc => `
    <tr>
      <td class="mono">${tc.id}</td>
      <td>${escapeHtml(tc.condition)}</td>
      <td><strong>${escapeHtml(tc.expected)}</strong></td>
    </tr>
  `).join("");

  $("referencesList").innerHTML = p.references.map(r => `
    <div class="ref-item">
      <div class="ref-num">[${r.id}]</div>
      <div>
        <div>${escapeHtml(r.authors)}, <strong>“${escapeHtml(r.title)}”</strong></div>
        <div class="ref-venue">${escapeHtml(r.venue)}${r.doi ? ` · DOI: ${escapeHtml(r.doi)}` : ""}</div>
      </div>
    </div>
  `).join("");
}

/* ================= INIT ================= */
window.addEventListener("DOMContentLoaded", () => {
  initNav();
  initTheme();
  initUpload();
  initInspector();
  initHistory();
  initMetrics();
  initModal();
  boot();
});
