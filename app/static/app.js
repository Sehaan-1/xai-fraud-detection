/* =========================================================
   XAI Fraud Detection — Browser JS
   ========================================================= */

"use strict";

// ── DOM refs ──────────────────────────────────────────────
const form            = document.getElementById("transactionForm");
const submitBtn       = document.getElementById("submitButton");
const healthBadge     = document.getElementById("healthBadge");
const healthText      = document.getElementById("healthText");
const modelChip       = document.getElementById("modelChip");
const thresholdChip   = document.getElementById("thresholdChip");
const verdictPanel    = document.getElementById("verdictPanel");
const verdictLabel    = document.getElementById("verdictLabel");
const probabilityValue= document.getElementById("probabilityValue");
const probabilityFill = document.getElementById("probabilityFill");
const thresholdValue  = document.getElementById("thresholdValue");
const thresholdMarker = document.getElementById("thresholdMarker");
const modelVersion    = document.getElementById("modelVersion");
const latencyBadge    = document.getElementById("latencyBadge");
const driversList     = document.getElementById("driversList");
const driverCount     = document.getElementById("driverCount");
const jsonOutput      = document.getElementById("jsonOutput");
const notice          = document.getElementById("notice");
const copyJsonBtn     = document.getElementById("copyJsonBtn");

// ── Sample payloads ──────────────────────────────────────
const SAMPLES = {
  typical: {
    transactionAmount: 149.99,
    transactionType: "PURCHASE",
    posEntryMode: "05",
    posConditionCode: "00",
    merchantCountryCode: "US",
    acqCountry: "US",
    transactionHour: 14,
    transactionDayOfWeek: 2,
    transactionMonth: 6,
    transactionYear: 2024,
    isWeekend: 0,
    isLateNight: 0,
    cvvMatch: 1,
    accountAgeDays: 730,
    daysSinceAddressChange: 365,
    daysUntilExpiry: 540,
    isCardExpired: 0,
  },
  risk: {
    transactionAmount: 9999.99,
    transactionType: "PURCHASE",
    posEntryMode: "05",
    posConditionCode: "00",
    merchantCountryCode: "RU",
    acqCountry: "US",
    transactionHour: 3,
    transactionDayOfWeek: 6,
    transactionMonth: 12,
    transactionYear: 2024,
    isWeekend: 1,
    isLateNight: 1,
    cvvMatch: 0,
    accountAgeDays: 2,
    daysSinceAddressChange: 1,
    daysUntilExpiry: -30,
    isCardExpired: 1,
  },
};

// ── Field type maps ───────────────────────────────────────
const INTEGER_FIELDS = new Set(["transactionHour", "transactionDayOfWeek", "transactionMonth", "transactionYear"]);
const FLOAT_FIELDS   = new Set(["transactionAmount", "accountAgeDays", "daysSinceAddressChange", "daysUntilExpiry", "logTransactionAmount"]);
const BINARY_FIELDS  = new Set(["isWeekend", "isLateNight", "cvvMatch", "isCardExpired"]);

// ── Utilities ─────────────────────────────────────────────
function pct(v) {
  return Number.isFinite(v) ? `${(v * 100).toFixed(1)}%` : "—";
}

function showNotice(msg, kind = "info") {
  notice.textContent = msg;
  notice.className = `notice show${kind === "error" ? " error" : ""}`;
}

function clearNotice() {
  notice.textContent = "";
  notice.className = "notice";
}

// ── Health check ──────────────────────────────────────────
async function checkHealth() {
  try {
    const res  = await fetch("/health");
    const data = await res.json();

    if (!res.ok || !data.model_ready) {
      setHealthState("offline", "Model Offline");
      return;
    }

    setHealthState("ready", "API Ready");

    const nf  = data.model_metadata?.n_features;
    const thr = data.model_metadata?.optimal_threshold;

    modelChip.innerHTML = `
      <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5">
        <circle cx="12" cy="12" r="10"/><polyline points="12 6 12 12 16 14"/>
      </svg>
      ${nf ? `${nf} features` : "Model ready"}`;

    if (thr != null) {
      thresholdChip.innerHTML = `
        <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5">
          <line x1="22" y1="12" x2="2" y2="12"/><polyline points="12 2 12 22"/>
        </svg>
        Threshold ${pct(Number(thr))}`;

      // Show threshold marker on score track
      if (thresholdMarker) {
        thresholdMarker.style.display = "block";
        thresholdMarker.style.left = `${Number(thr) * 100}%`;
      }
    }
  } catch {
    setHealthState("offline", "API Offline");
  }
}

function setHealthState(state, label) {
  healthBadge.className = `health-badge ${state}`;
  healthText.textContent = label;
}

// ── Derived field updates ─────────────────────────────────
function updateDerived() {
  const amount = Math.max(0, Number(form.elements.transactionAmount.value || 0));
  const hour   = Number(form.elements.transactionHour.value || 0);
  const day    = Number(form.elements.transactionDayOfWeek.value || 0);

  form.elements.logTransactionAmount.value = Math.log1p(amount).toFixed(6);
  form.elements.isLateNight.checked = hour >= 23 || hour <= 5;
  form.elements.isWeekend.checked   = day >= 5;
}

// ── Set form from payload ─────────────────────────────────
function setFormValues(values) {
  Object.entries(values).forEach(([key, val]) => {
    const ctrl = form.elements[key];
    if (!ctrl) return;
    if (BINARY_FIELDS.has(key)) {
      ctrl.checked = Number(val) === 1;
    } else {
      ctrl.value = String(val);
    }
  });
  updateDerived();
}

// ── Read payload from form ────────────────────────────────
function readPayload() {
  updateDerived();
  const payload = {};

  Array.from(form.elements).forEach((ctrl) => {
    if (!ctrl.name || ["button", "submit", "reset"].includes(ctrl.type)) return;

    if (BINARY_FIELDS.has(ctrl.name)) {
      payload[ctrl.name] = ctrl.checked ? 1 : 0;
    } else if (INTEGER_FIELDS.has(ctrl.name)) {
      payload[ctrl.name] = parseInt(ctrl.value, 10);
    } else if (FLOAT_FIELDS.has(ctrl.name)) {
      payload[ctrl.name] = parseFloat(ctrl.value);
    } else {
      payload[ctrl.name] = ctrl.value;
    }
  });

  payload.transactionAmount    = parseFloat(payload.transactionAmount.toFixed(2));
  payload.logTransactionAmount = parseFloat(Math.log1p(payload.transactionAmount).toFixed(6));
  return payload;
}

// ── Render SHAP drivers ───────────────────────────────────
function renderDrivers(drivers = []) {
  driverCount.textContent = `${drivers.length} driver${drivers.length !== 1 ? "s" : ""}`;

  if (!drivers.length) {
    driversList.innerHTML = `
      <div class="empty-state">
        <svg width="32" height="32" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" opacity="0.3">
          <path d="M3 3h18M3 9h18M3 15h18M3 21h18"/>
        </svg>
        <p>Run an analysis to see feature explanations</p>
      </div>`;
    return;
  }

  const maxAbs = Math.max(...drivers.map((d) => Math.abs(d.shap_value)), 0.001);

  driversList.innerHTML = drivers.map((d) => {
    const isPos  = d.shap_value >= 0;
    const cls    = isPos ? "positive" : "negative";
    const barW   = Math.max(4, Math.round((Math.abs(d.shap_value) / maxAbs) * 100));
    const sign   = isPos ? "+" : "";
    const label  = isPos ? "↑ Fraud Risk" : "↓ Fraud Risk";

    return `
      <div class="driver-row">
        <div class="driver-info">
          <span class="driver-name" title="${d.feature}">${d.feature}</span>
          <span class="driver-val">Value: ${d.feature_value ?? "—"} &nbsp;·&nbsp; <span class="dir-tag ${cls}">${label}</span></span>
        </div>
        <div class="driver-right">
          <span class="driver-score ${cls}">${sign}${d.shap_value.toFixed(4)}</span>
          <div class="driver-bar">
            <div class="driver-bar-fill ${cls}" style="width:${barW}%"></div>
          </div>
        </div>
      </div>`;
  }).join("");
}

// ── Render prediction result ──────────────────────────────
function renderPrediction(data) {
  const prob   = Number(data.fraud_probability);
  const isFraud = data.prediction_binary === 1;

  // Verdict card state
  verdictPanel.classList.remove("safe", "risk");
  verdictPanel.classList.add(isFraud ? "risk" : "safe");

  verdictLabel.textContent    = data.prediction_label;
  probabilityValue.textContent = pct(prob);
  probabilityFill.style.width  = `${Math.min(prob * 100, 100).toFixed(1)}%`;
  thresholdValue.textContent   = `Threshold: ${pct(Number(data.threshold_used))}`;
  modelVersion.textContent     = `Model: ${data.model_version || "—"}`;
  latencyBadge.textContent     = `${data.processing_time_ms} ms`;

  jsonOutput.textContent = JSON.stringify(data, null, 2);

  renderDrivers(data.top_fraud_drivers || []);
}

// ── Error parsing ─────────────────────────────────────────
function parseError(data) {
  if (!data) return "Request failed.";
  if (Array.isArray(data.detail)) {
    return data.detail.map((e) => `${e.loc?.slice(-1)[0] || "field"}: ${e.msg}`).join(" | ");
  }
  return data.detail || data.error || "Request failed.";
}

// ── Form submit ───────────────────────────────────────────
async function onSubmit(e) {
  e.preventDefault();
  clearNotice();

  const payload = readPayload();
  submitBtn.disabled = true;

  const origContent = submitBtn.innerHTML;
  submitBtn.innerHTML = `
    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" class="spin">
      <circle cx="12" cy="12" r="10" stroke-dasharray="31.4" stroke-dashoffset="10"/>
    </svg>
    <span>Analyzing…</span>`;

  try {
    const res  = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();

    if (!res.ok) throw new Error(parseError(data));
    renderPrediction(data);
  } catch (err) {
    showNotice(err.message, "error");
  } finally {
    submitBtn.disabled = false;
    submitBtn.innerHTML = origContent;
  }
}

// ── Copy JSON ─────────────────────────────────────────────
if (copyJsonBtn) {
  copyJsonBtn.addEventListener("click", async () => {
    const text = jsonOutput.textContent;
    if (!text || text.startsWith("//")) return;
    try {
      await navigator.clipboard.writeText(text);
      const orig = copyJsonBtn.textContent;
      copyJsonBtn.textContent = "Copied!";
      setTimeout(() => { copyJsonBtn.innerHTML = `<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><rect x="9" y="9" width="13" height="13" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg> Copy`; }, 2000);
    } catch {}
  });
}

// ── Event wiring ──────────────────────────────────────────
form.addEventListener("submit", onSubmit);

form.addEventListener("reset", () => {
  setTimeout(() => { updateDerived(); clearNotice(); }, 0);
});

form.elements.transactionAmount.addEventListener("input", updateDerived);
form.elements.transactionHour.addEventListener("input", updateDerived);
form.elements.transactionDayOfWeek.addEventListener("change", updateDerived);

document.getElementById("typicalSample").addEventListener("click", () => {
  setFormValues(SAMPLES.typical);
  clearNotice();
});

document.getElementById("riskSample").addEventListener("click", () => {
  setFormValues(SAMPLES.risk);
  clearNotice();
});

// ── Spin animation for loading ────────────────────────────
const style = document.createElement("style");
style.textContent = `
  @keyframes spin { to { transform: rotate(360deg); } }
  .spin { animation: spin 0.8s linear infinite; }
`;
document.head.appendChild(style);

// ── Init ──────────────────────────────────────────────────
updateDerived();
checkHealth();
// Re-check health every 30 seconds
setInterval(checkHealth, 30_000);
