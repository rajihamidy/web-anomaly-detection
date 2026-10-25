"use strict";

const API_URL = "/api/trustlab/detections";
const REFRESH_INTERVAL = 5000;

let activityChart = null;
let classificationChart = null;
let allDetections = [];
let refreshInProgress = false;

const $ = (id) => document.getElementById(id);

function escapeHTML(value) {
  return String(value ?? "—").replace(/[&<>"']/g, (char) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;",
    '"': "&quot;", "'": "&#39;"
  })[char]);
}

function numberFormat(value) {
  const number = Number(value);
  return Number.isFinite(number)
    ? new Intl.NumberFormat().format(number)
    : "—";
}

function isAttack(row) {
  const label = String(row.detection ?? row.prediction ?? "").toUpperCase();
  if (label.includes("ATTACK") || label.includes("MALICIOUS")) return true;
  if (label.includes("NORMAL") || label.includes("BENIGN")) return false;
  return String(row.prediction) === "1";
}

function classification(row) {
  return isAttack(row) ? "Malicious" : "Normal";
}

function timestamp(row) {
  const raw = row.detection_time ?? row.timestamp ?? row.time;
  if (!raw) return "—";

  const date = new Date(raw);
  return Number.isNaN(date.getTime())
    ? String(raw)
    : date.toLocaleString();
}

function riskValue(row) {
  let value = Number(row.attack_probability ?? row.risk_score);
  if (!Number.isFinite(value)) return null;

  // Display probability as a percentage if stored from 0 to 1.
  if (value >= 0 && value <= 1) value *= 100;
  return Math.max(0, Math.min(value, 100));
}

function riskHTML(row) {
  const value = riskValue(row);
  if (value === null) return '<span class="risk">—</span>';

  const cls = value >= 50 ? "high" : "low";
  return `<span class="risk ${cls}">${value.toFixed(1)}%</span>`;
}

function resultBadge(row) {
  const attack = isAttack(row);
  return `<span class="badge ${attack ? "attack" : "normal"}">${attack ? "MALICIOUS" : "NORMAL"}</span>`;
}

function ipAddress(row, prefix) {
  const value = row[`${prefix}_ip`] ?? row[`${prefix}Ip`];
  const port = row[`${prefix}_port`] ?? row[`${prefix}Port`];
  if (value == null || value === "") return "—";
  return port != null && port !== "" ? `${value}:${port}` : String(value);
}

function protocolName(row) {
  const value = row.protocol;
  if (value == null || value === "") return "—";
  const numeric = Number(value);
  const names = { 1: "ICMP", 6: "TCP", 17: "UDP" };
  return Number.isFinite(numeric) && names[numeric]
    ? names[numeric]
    : String(value).toUpperCase();
}

function renderTable(rows, elementId, emptyMessage) {
  const target = $(elementId);
  if (!target) return;

  if (!rows.length) {
    target.innerHTML = `<tr><td colspan="6" class="empty-state">${escapeHTML(emptyMessage)}</td></tr>`;
    return;
  }

  target.innerHTML = rows.map(row => `
    <tr>
      <td>${escapeHTML(timestamp(row))}</td>
      <td>${escapeHTML(ipAddress(row, "src"))}</td>
      <td>${escapeHTML(ipAddress(row, "dst"))}</td>
      <td>${escapeHTML(protocolName(row))}</td>
      <td>${riskHTML(row)}</td>
      <td>${resultBadge(row)}</td>
    </tr>
  `).join("");
}

function renderRecords() {
  const query = ($("detectionSearch")?.value || "").trim().toLowerCase();
  const filter = $("classificationFilter")?.value || "all";

  const filtered = allDetections.filter(row => {
    const attack = isAttack(row);
    if (filter === "attack" && !attack) return false;
    if (filter === "normal" && attack) return false;

    const searchable = [
      timestamp(row), row.src_ip, row.dst_ip,
      row.src_port, row.dst_port, protocolName(row),
      row.detection, row.prediction, row.source_flow_file
    ].join(" ").toLowerCase();

    return !query || searchable.includes(query);
  });

  renderTable(filtered, "detectionsTable", "No records match the selected filters.");
  $("recordCount").textContent = `Showing ${filtered.length} of ${allDetections.length} loaded records`;

  const alerts = allDetections.filter(isAttack).slice(0, 10);
  renderTable(alerts, "alertsTable", "No malicious detections are present in the loaded records.");
  $("alertCount").textContent = `${alerts.length} shown`;
}

function renderCharts(summary) {
  const total = Number(summary.total_detections ?? 0);
  const attacks = Number(summary.attack_detections ?? 0);
  const normal = Number(summary.normal_detections ?? Math.max(0, total - attacks));

  if (window.Chart && $("classificationChart")) {
    const data = [normal, attacks];
    if (classificationChart) {
      classificationChart.data.datasets[0].data = data;
      classificationChart.update();
    } else {
      classificationChart = new Chart($("classificationChart"), {
        type: "doughnut",
        data: {
          labels: ["Normal traffic", "Malicious traffic"],
          datasets: [{
            data,
            backgroundColor: ["#229a70", "#d84d5b"],
            borderColor: "#ffffff",
            borderWidth: 4,
            hoverOffset: 5
          }]
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          cutout: "72%",
          plugins: {
            legend: { display: false },
            tooltip: {
              callbacks: {
                label: context => `${context.label}: ${numberFormat(context.raw)}`
              }
            }
          }
        }
      });
    }
  }

  // Build recent hourly counts from the loaded detection records.
  const buckets = new Map();
  const now = new Date();
  for (let offset = 11; offset >= 0; offset--) {
    const hour = new Date(now);
    hour.setMinutes(0, 0, 0);
    hour.setHours(hour.getHours() - offset);
    buckets.set(hour.getTime(), { normal: 0, attack: 0 });
  }

  allDetections.forEach(row => {
    const date = new Date(row.detection_time ?? row.timestamp ?? row.time);
    if (Number.isNaN(date.getTime())) return;
    date.setMinutes(0, 0, 0);
    const bucket = buckets.get(date.getTime());
    if (bucket) bucket[isAttack(row) ? "attack" : "normal"]++;
  });

  const labels = [...buckets.keys()].map(time =>
    new Date(time).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })
  );
  const normalData = [...buckets.values()].map(item => item.normal);
  const attackData = [...buckets.values()].map(item => item.attack);

  if (window.Chart && $("activityChart")) {
    if (activityChart) {
      activityChart.data.labels = labels;
      activityChart.data.datasets[0].data = normalData;
      activityChart.data.datasets[1].data = attackData;
      activityChart.update();
    } else {
      activityChart = new Chart($("activityChart"), {
        type: "line",
        data: {
          labels,
          datasets: [
            {
              label: "Normal",
              data: normalData,
              borderColor: "#229a70",
              backgroundColor: "rgba(34,154,112,.08)",
              fill: true,
              tension: .35,
              pointRadius: 2
            },
            {
              label: "Malicious",
              data: attackData,
              borderColor: "#d84d5b",
              backgroundColor: "rgba(216,77,91,.07)",
              fill: true,
              tension: .35,
              pointRadius: 3
            }
          ]
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          interaction: { intersect: false, mode: "index" },
          plugins: {
            legend: {
              position: "bottom",
              labels: { usePointStyle: true, boxWidth: 7, padding: 18 }
            }
          },
          scales: {
            x: { grid: { display: false }, ticks: { maxTicksLimit: 6, color: "#8792a3" } },
            y: {
              beginAtZero: true,
              ticks: { precision: 0, color: "#8792a3" },
              grid: { color: "#edf0f5" }
            }
          }
        }
      });
    }
  }
}

function setStageStatus(elementId, value) {
  const element = $(elementId);
  if (!element) return;

  const raw = String(value ?? "UNKNOWN").toUpperCase();
  let state = "warning";
  let label = raw.replaceAll("_", " ");

  if (["RUNNING", "CONNECTED", "ONLINE", "OK", "HEALTHY"].includes(raw)) {
    state = "online";
    label = "RUNNING";
  } else if (["STOPPED", "DISCONNECTED", "OFFLINE"].includes(raw)) {
    state = "offline";
    label = "STOPPED";
  } else if (["ERROR", "FAILED", "FAILURE"].includes(raw)) {
    state = "error";
    label = "ERROR";
  } else if (["IDLE", "WAITING"].includes(raw)) {
    state = "warning";
    label = raw;
  }

  element.className = `stage-status ${state}`;
  element.textContent = label;
}

function renderPipeline(status) {
  const data = status || {};
  setStageStatus("captureStatus", data.capture ?? data.capture_status ?? data.capture_engine);
  setStageStatus("flowStatus", data.flow_extraction ?? data.flow_status ?? data.flow_engine);
  setStageStatus("detectionStatus", data.detection ?? data.ml_detection ?? data.detection_status);
  setStageStatus("databaseStatus", data.database ?? data.database_status);

  const values = [
    data.capture ?? data.capture_status ?? data.capture_engine,
    data.flow_extraction ?? data.flow_status ?? data.flow_engine,
    data.detection ?? data.ml_detection ?? data.detection_status,
    data.database ?? data.database_status
  ].map(value => String(value ?? "").toUpperCase());

  const good = values.filter(value =>
    ["RUNNING", "CONNECTED", "ONLINE", "OK", "HEALTHY"].includes(value)
  ).length;

  $("monitoringStatus").textContent =
    good === 4 ? "All systems operational" :
    good > 0 ? "Partial service availability" : "Status unavailable";

  const dot = document.querySelector(".live-indicator .status-dot");
  if (dot) {
    dot.className = `status-dot ${good === 4 ? "online" : good === 0 ? "offline" : ""}`;
  }
}

async function loadDashboard() {
  if (refreshInProgress) return;
  refreshInProgress = true;
  $("refreshButton").disabled = true;

  try {
    const response = await fetch(API_URL, { cache: "no-store" });
    if (!response.ok) throw new Error(`Detection API returned HTTP ${response.status}`);

    const payload = await response.json();
    const summary = payload.summary || {};
    allDetections = Array.isArray(payload.detections) ? payload.detections : [];

    const total = Number(summary.total_detections ?? 0);
    const attacks = Number(summary.attack_detections ?? 0);
    const normal = Number(summary.normal_detections ?? Math.max(0, total - attacks));
    const rate = total > 0 ? attacks / total * 100 : 0;

    $("totalDetections").textContent = numberFormat(total);
    $("attackDetections").textContent = numberFormat(attacks);
    $("normalDetections").textContent = numberFormat(normal);
    $("attackRate").textContent = `${rate.toFixed(2)}%`;

    renderRecords();
    renderCharts(summary);
    renderPipeline(payload.pipeline_status || {});
    $("lastUpdated").textContent = new Date().toLocaleTimeString();

  } catch (error) {
    console.error("Dashboard refresh failed:", error);
    $("monitoringStatus").textContent = "Data connection error";
    const dot = document.querySelector(".live-indicator .status-dot");
    if (dot) dot.className = "status-dot offline";
    setStageStatus("databaseStatus", "ERROR");
    $("lastUpdated").textContent = "Connection failed";
  } finally {
    refreshInProgress = false;
    $("refreshButton").disabled = false;
  }
}

$("refreshButton")?.addEventListener("click", loadDashboard);
$("detectionSearch")?.addEventListener("input", renderRecords);
$("classificationFilter")?.addEventListener("change", renderRecords);


async function loadCaptureStatus() {
  try {
    const response = await fetch("/api/capture/status", {
      cache: "no-store"
    });
    if (!response.ok) throw new Error("Could not read capture status");

    const payload = await response.json();
    const control = payload.capture_control || {};

    $("startCaptureButton").disabled = Boolean(control.active);
    $("stopCaptureButton").disabled = !control.running;

    if (payload.pipeline) renderPipeline(payload.pipeline);
  } catch (error) {
    console.error("Capture status refresh failed:", error);
  }
}

async function controlCapture(action) {
  const message = $("captureMessage");
  const startButton = $("startCaptureButton");
  const stopButton = $("stopCaptureButton");

  startButton.disabled = true;
  stopButton.disabled = true;
  message.textContent = action === "start"
    ? "Starting capture…"
    : "Stopping capture…";

  try {
    const response = await fetch(`/api/capture/${action}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" }
    });

    const payload = await response.json();
    message.textContent = payload.message ||
      (payload.success ? "Request completed." : "Request failed.");

    if (!response.ok || !payload.success) {
      throw new Error(payload.message || `HTTP ${response.status}`);
    }

    await loadCaptureStatus();
    await loadDashboard();
  } catch (error) {
    message.textContent = `Capture control error: ${error.message}`;
    console.error("Capture control failed:", error);
    await loadCaptureStatus();
  }
}

$("startCaptureButton")?.addEventListener("click", () => {
  controlCapture("start");
});

$("stopCaptureButton")?.addEventListener("click", () => {
  controlCapture("stop");
});

loadDashboard();
loadCaptureStatus();

setInterval(loadDashboard, REFRESH_INTERVAL);
setInterval(loadCaptureStatus, REFRESH_INTERVAL);