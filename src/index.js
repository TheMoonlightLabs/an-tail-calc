const SECURITY_HEADERS = {
  'X-Content-Type-Options': 'nosniff',
  'X-Frame-Options': 'DENY',
  'Referrer-Policy': 'strict-origin-when-cross-origin',
  'Content-Security-Policy': "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; base-uri 'self'"
};

const PRESETS = [
  {
    id: 'v8-log-engine',
    name: 'V8 Zero-Alloc Log Engine',
    rps: 1270,
    p50Ms: 2.4,
    p95Ms: 6.0,
    fanout: 4,
    workerConcurrency: 64,
    workerRssMb: 74,
    headroomPct: 30,
    uslAlpha: 0.03,
    uslBeta: 0.0008,
    uslMaxN: 64
  },
  {
    id: 'edge-api-gateway',
    name: 'Edge API Gateway (Fan-out)',
    rps: 4500,
    p50Ms: 8.5,
    p95Ms: 24.0,
    fanout: 12,
    workerConcurrency: 128,
    workerRssMb: 128,
    headroomPct: 40,
    uslAlpha: 0.05,
    uslBeta: 0.0012,
    uslMaxN: 48
  },
  {
    id: 'llm-swarm-router',
    name: 'LLM Swarm Inference Router',
    rps: 180,
    p50Ms: 140.0,
    p95Ms: 420.0,
    fanout: 3,
    workerConcurrency: 16,
    workerRssMb: 2048,
    headroomPct: 35,
    uslAlpha: 0.08,
    uslBeta: 0.0035,
    uslMaxN: 32
  }
];

function jsonResponse(data, status = 200) {
  return new Response(JSON.stringify(data), {
    status,
    headers: {
      'Content-Type': 'application/json; charset=utf-8',
      'Cache-Control': 'no-store',
      ...SECURITY_HEADERS
    }
  });
}

function htmlResponse(html, status = 200) {
  return new Response(html, {
    status,
    headers: {
      'Content-Type': 'text/html; charset=utf-8',
      'Cache-Control': 'no-store',
      ...SECURITY_HEADERS
    }
  });
}

function clampNum(val, min, max, fallback) {
  const n = Number(val);
  if (!Number.isFinite(n)) return fallback;
  return Math.min(max, Math.max(min, n));
}

// Approximate inverse standard normal CDF (Acklam's rational approximation)
function normInv(p) {
  const clamped = Math.min(0.999999, Math.max(0.000001, p));
  const a = [-3.969683028665376e1, 2.209460984245205e2, -2.759285104469687e2, 1.383577518672690e2, -3.066479806614716e1, 2.506628277459239];
  const b = [-5.447609879822406e1, 1.615858368580409e2, -1.556989798598866e2, 6.680131188771972e1, -1.328068155288572e1];
  const c = [-7.784894002430293e-3, -3.223964580411365e-1, -2.400758277161838, -2.549732539343734, 4.374664141464968, 2.938163982698783];
  const d = [7.784695709041462e-3, 3.224671290700398e-1, 2.445134137142996, 3.754408661907416];
  const pLow = 0.02425;
  const pHigh = 1 - pLow;
  let q, r;
  if (clamped < pLow) {
    q = Math.sqrt(-2 * Math.log(clamped));
    return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
      ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
  }
  if (clamped <= pHigh) {
    q = clamped - 0.5;
    r = q * q;
    return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q /
      (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1);
  }
  q = Math.sqrt(-2 * Math.log(1 - clamped));
  return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
    ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
}

function computeModel(input) {
  const rps = clampNum(input.rps, 0.1, 10000000, 1270);
  const p50Ms = clampNum(input.p50Ms, 0.05, 60000, 2.4);
  const p95Ms = clampNum(input.p95Ms, p50Ms * 1.05, 120000, Math.max(6.0, p50Ms * 2.5));
  const fanout = Math.round(clampNum(input.fanout, 1, 500, 4));
  const workerConcurrency = Math.round(clampNum(input.workerConcurrency, 1, 100000, 64));
  const workerRssMb = clampNum(input.workerRssMb, 4, 524288, 74);
  const headroomPct = clampNum(input.headroomPct, 0, 200, 30);
  const uslAlpha = clampNum(input.uslAlpha, 0, 0.99, 0.03);
  const uslBeta = clampNum(input.uslBeta, 0, 0.5, 0.0008);
  const uslMaxN = Math.round(clampNum(input.uslMaxN, 4, 512, 64));

  // Log-normal fit from p50 and p95: ln(X) ~ N(mu, sigma^2)
  const mu = Math.log(p50Ms);
  const sigma = Math.max(0.01, (Math.log(p95Ms) - mu) / 1.6448536269514722);
  const meanMs = Math.exp(mu + 0.5 * sigma * sigma);
  const singleP99Ms = Math.exp(mu + 2.3263478740408408 * sigma);

  // Fan-out tail latency: max of k independent calls => P(max <= x) = F(x)^k
  // For target quantile q, single-call quantile is q^(1/k)
  const fanoutP50Ms = Math.exp(mu + normInv(Math.pow(0.5, 1 / fanout)) * sigma);
  const fanoutP95Ms = Math.exp(mu + normInv(Math.pow(0.95, 1 / fanout)) * sigma);
  const fanoutP99Ms = Math.exp(mu + normInv(Math.pow(0.99, 1 / fanout)) * sigma);
  const probSlowCallPct = (1 - Math.pow(0.95, fanout)) * 100;
  const tailAmplification = fanoutP99Ms / singleP99Ms;

  // Little's Law: L = lambda * W
  const effectiveMeanSec = (meanMs / 1000) * (fanout > 1 ? fanoutP50Ms / p50Ms : 1);
  const inflightConcurrency = rps * effectiveMeanSec;
  const minWorkers = Math.max(1, Math.ceil(inflightConcurrency / workerConcurrency));
  const recommendedWorkers = Math.max(1, Math.ceil(minWorkers * (1 + headroomPct / 100)));
  const totalRssGb = (recommendedWorkers * workerRssMb) / 1024;
  const maxClusterRps = (recommendedWorkers * workerConcurrency) / Math.max(0.0001, effectiveMeanSec);
  const utilizationPct = (rps / maxClusterRps) * 100;

  // Universal Scalability Law (USL)
  const singleThreadRps = rps / Math.max(1, recommendedWorkers);
  const uslPeakN = uslBeta > 0 ? Math.sqrt((1 - uslAlpha) / uslBeta) : uslMaxN;
  const uslEval = (n) => (singleThreadRps * n) / (1 + uslAlpha * (n - 1) + uslBeta * n * (n - 1));
  const uslPeakRps = uslEval(Math.max(1, uslPeakN));
  const points = 12;
  const uslCurve = [];
  for (let i = 0; i < points; i++) {
    const n = Math.max(1, Math.round(1 + ((uslMaxN - 1) * i) / (points - 1)));
    uslCurve.push({
      n,
      rps: Number(uslEval(n).toFixed(2)),
      linearRps: Number((singleThreadRps * n).toFixed(2))
    });
  }

  return {
    inputs: { rps, p50Ms, p95Ms, fanout, workerConcurrency, workerRssMb, headroomPct, uslAlpha, uslBeta, uslMaxN },
    littlesLaw: {
      meanMs: Number(meanMs.toFixed(2)),
      inflightConcurrency: Number(inflightConcurrency.toFixed(2)),
      minWorkers,
      recommendedWorkers,
      totalRssGb: Number(totalRssGb.toFixed(2)),
      maxClusterRps: Number(maxClusterRps.toFixed(1)),
      utilizationPct: Number(utilizationPct.toFixed(1))
    },
    fanoutTail: {
      singleP99Ms: Number(singleP99Ms.toFixed(2)),
      fanoutP50Ms: Number(fanoutP50Ms.toFixed(2)),
      fanoutP95Ms: Number(fanoutP95Ms.toFixed(2)),
      fanoutP99Ms: Number(fanoutP99Ms.toFixed(2)),
      probSlowCallPct: Number(probSlowCallPct.toFixed(1)),
      tailAmplification: Number(tailAmplification.toFixed(2))
    },
    usl: {
      peakN: Number(uslPeakN.toFixed(1)),
      peakRps: Number(uslPeakRps.toFixed(1)),
      retrograde: uslMaxN > uslPeakN,
      curve: uslCurve
    }
  };
}

const HTML_PAGE = `<!DOCTYPE html>
<html lang="en" data-theme="dark">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>TailCalc — Latency, Throughput &amp; Capacity Calculator</title>
<style>
:root {
  --bg: #0b0f17;
  --surface: #121826;
  --surface-2: #1a2234;
  --border: #263147;
  --text: #e6edf7;
  --muted: #8fa1bf;
  --accent: #38bdf8;
  --accent-2: #818cf8;
  --good: #34d399;
  --warn: #fbbf24;
  --bad: #f87171;
  --radius: 12px;
}
[data-theme="light"] {
  --bg: #f4f7fb;
  --surface: #ffffff;
  --surface-2: #eef3fa;
  --border: #d5dfec;
  --text: #0f172a;
  --muted: #475569;
  --accent: #0284c7;
  --accent-2: #4f46e5;
  --good: #059669;
  --warn: #d97706;
  --bad: #dc2626;
}
*, *::before, *::after { box-sizing: border-box; }
html, body {
  margin: 0;
  padding: 0;
  max-width: 100%;
  overflow-x: hidden;
  background: var(--bg);
  color: var(--text);
  font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
  line-height: 1.5;
}
.wrap {
  width: 100%;
  max-width: 1120px;
  margin: 0 auto;
  padding: 18px 14px 48px;
}
header {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  margin-bottom: 18px;
  padding-bottom: 14px;
  border-bottom: 1px solid var(--border);
}
.brand h1 {
  margin: 0;
  font-size: 1.35rem;
  letter-spacing: -0.02em;
}
.brand p {
  margin: 4px 0 0;
  font-size: 0.88rem;
  color: var(--muted);
}
.actions {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
}
button {
  cursor: pointer;
  font: inherit;
  font-size: 0.85rem;
  font-weight: 600;
  border-radius: 8px;
  border: 1px solid var(--border);
  background: var(--surface-2);
  color: var(--text);
  padding: 8px 12px;
  transition: border-color 0.15s, background 0.15s;
}
button:hover { border-color: var(--accent); }
button.primary {
  background: var(--accent);
  color: #06131f;
  border-color: var(--accent);
}
.presets {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  margin-bottom: 16px;
}
.preset-btn {
  font-size: 0.8rem;
  padding: 6px 10px;
}
.grid {
  display: grid;
  grid-template-columns: 1fr;
  gap: 16px;
}
@media (min-width: 860px) {
  .grid { grid-template-columns: 360px 1fr; }
}
.card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 16px;
  min-width: 0;
}
.card h2 {
  margin: 0 0 12px;
  font-size: 1rem;
  display: flex;
  align-items: center;
  justify-content: space-between;
}
.form-grid {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 10px;
}
.field {
  display: flex;
  flex-direction: column;
  gap: 4px;
  min-width: 0;
}
.field label {
  font-size: 0.76rem;
  color: var(--muted);
  font-weight: 600;
}
.field input {
  width: 100%;
  min-width: 0;
  padding: 8px 10px;
  border-radius: 8px;
  border: 1px solid var(--border);
  background: var(--surface-2);
  color: var(--text);
  font-size: 0.9rem;
}
.field input:focus {
  outline: 2px solid var(--accent);
  outline-offset: 1px;
}
.kpis {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 10px;
  margin-bottom: 16px;
}
@media (min-width: 600px) {
  .kpis { grid-template-columns: repeat(4, minmax(0, 1fr)); }
}
.kpi {
  background: var(--surface-2);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 10px 12px;
  min-width: 0;
}
.kpi .label {
  font-size: 0.74rem;
  color: var(--muted);
  display: block;
}
.kpi .val {
  font-size: 1.15rem;
  font-weight: 700;
  margin-top: 2px;
  display: block;
  word-break: break-word;
}
.good { color: var(--good); }
.warn { color: var(--warn); }
.bad { color: var(--bad); }
.subgrid {
  display: grid;
  grid-template-columns: 1fr;
  gap: 16px;
}
@media (min-width: 640px) {
  .subgrid { grid-template-columns: 1fr 1fr; }
}
.metric-list {
  list-style: none;
  margin: 0;
  padding: 0;
}
.metric-list li {
  display: flex;
  justify-content: space-between;
  gap: 8px;
  padding: 7px 0;
  border-bottom: 1px solid var(--border);
  font-size: 0.86rem;
}
.metric-list li:last-child { border-bottom: none; }
.metric-list span:first-child { color: var(--muted); }
.metric-list span:last-child { font-weight: 600; text-align: right; }
.chart-wrap {
  width: 100%;
  overflow: hidden;
  margin-top: 8px;
}
svg.usl-svg {
  width: 100%;
  height: auto;
  display: block;
}
.status-bar {
  font-size: 0.78rem;
  color: var(--muted);
  margin-top: 10px;
}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div class="brand">
      <h1>TailCalc</h1>
      <p>Little's Law, Fan-out Tail Latency &amp; Universal Scalability Law Calculator</p>
    </div>
    <div class="actions">
      <button id="themeBtn" type="button">Light Mode</button>
      <button id="calcBtn" class="primary" type="button">Recalculate</button>
    </div>
  </header>

  <div class="presets" id="presetsBar"></div>

  <div class="grid">
    <section class="card">
      <h2>Workload &amp; Cluster Inputs</h2>
      <div class="form-grid">
        <div class="field"><label for="rps">Target RPS</label><input id="rps" type="number" step="any" value="1270"></div>
        <div class="field"><label for="fanout">Fan-out Calls (k)</label><input id="fanout" type="number" step="1" value="4"></div>
        <div class="field"><label for="p50Ms">Single-Hop p50 (ms)</label><input id="p50Ms" type="number" step="any" value="2.4"></div>
        <div class="field"><label for="p95Ms">Single-Hop p95 (ms)</label><input id="p95Ms" type="number" step="any" value="6.0"></div>
        <div class="field"><label for="workerConcurrency">Concurrency / Worker</label><input id="workerConcurrency" type="number" step="1" value="64"></div>
        <div class="field"><label for="workerRssMb">RSS / Worker (MB)</label><input id="workerRssMb" type="number" step="any" value="74"></div>
        <div class="field"><label for="headroomPct">Headroom (%)</label><input id="headroomPct" type="number" step="any" value="30"></div>
        <div class="field"><label for="uslMaxN">USL Max Nodes (N)</label><input id="uslMaxN" type="number" step="1" value="64"></div>
        <div class="field"><label for="uslAlpha">USL Contention (&alpha;)</label><input id="uslAlpha" type="number" step="0.005" value="0.03"></div>
        <div class="field"><label for="uslBeta">USL Coherency (&beta;)</label><input id="uslBeta" type="number" step="0.0002" value="0.0008"></div>
      </div>
      <div class="status-bar" id="statusBar">Ready</div>
    </section>

    <section class="card">
      <h2>Computed Performance Model</h2>
      <div class="kpis">
        <div class="kpi"><span class="label">In-Flight Concurrency</span><span class="val" id="kpiInflight">-</span></div>
        <div class="kpi"><span class="label">Recommended Workers</span><span class="val" id="kpiWorkers">-</span></div>
        <div class="kpi"><span class="label">Fan-out p99</span><span class="val" id="kpiP99">-</span></div>
        <div class="kpi"><span class="label">Total Cluster RSS</span><span class="val" id="kpiRss">-</span></div>
      </div>

      <div class="subgrid">
        <div>
          <h2>Little's Law &amp; Capacity</h2>
          <ul class="metric-list" id="littlesList"></ul>
        </div>
        <div>
          <h2>Fan-out Tail Amplification</h2>
          <ul class="metric-list" id="fanoutList"></ul>
        </div>
      </div>

      <div style="margin-top:16px;">
        <h2>Universal Scalability Law (USL) Curve <span id="uslPeakBadge" style="font-size:0.78rem;color:var(--muted);"></span></h2>
        <div class="chart-wrap" id="uslChart"></div>
      </div>
    </section>
  </div>
</div>
<script>
const fields = ['rps','fanout','p50Ms','p95Ms','workerConcurrency','workerRssMb','headroomPct','uslMaxN','uslAlpha','uslBeta'];
const el = (id) => document.getElementById(id);

function getPayload() {
  const out = {};
  for (const f of fields) out[f] = Number(el(f).value);
  return out;
}

function renderChart(usl) {
  const curve = usl.curve;
  const w = 560, h = 190, padL = 48, padR = 16, padT = 16, padB = 28;
  const maxN = curve[curve.length - 1].n;
  const maxRps = Math.max(...curve.map(p => Math.max(p.rps, p.linearRps * 0.6)), 1);
  const x = (n) => padL + ((n - 1) / Math.max(1, maxN - 1)) * (w - padL - padR);
  const y = (r) => h - padB - (r / maxRps) * (h - padT - padB);

  const uslPath = curve.map((p, i) => (i === 0 ? 'M' : 'L') + x(p.n).toFixed(1) + ',' + y(p.rps).toFixed(1)).join(' ');
  const linPath = curve.map((p, i) => (i === 0 ? 'M' : 'L') + x(p.n).toFixed(1) + ',' + Math.max(padT, y(p.linearRps)).toFixed(1)).join(' ');

  el('uslChart').innerHTML = '<svg class="usl-svg" viewBox="0 0 ' + w + ' ' + h + '" role="img" aria-label="USL throughput curve">' +
    '<line x1="' + padL + '" y1="' + (h - padB) + '" x2="' + (w - padR) + '" y2="' + (h - padB) + '" stroke="var(--border)" />' +
    '<line x1="' + padL + '" y1="' + padT + '" x2="' + padL + '" y2="' + (h - padB) + '" stroke="var(--border)" />' +
    '<path d="' + linPath + '" fill="none" stroke="var(--muted)" stroke-dasharray="4 4" stroke-width="1.5" opacity="0.6" />' +
    '<path d="' + uslPath + '" fill="none" stroke="var(--accent)" stroke-width="2.5" />' +
    curve.map(p => '<circle cx="' + x(p.n).toFixed(1) + '" cy="' + y(p.rps).toFixed(1) + '" r="3" fill="var(--accent-2)" />').join('') +
    '<text x="' + padL + '" y="' + (h - 6) + '" fill="var(--muted)" font-size="10">N=1</text>' +
    '<text x="' + (w - padR - 36) + '" y="' + (h - 6) + '" fill="var(--muted)" font-size="10">N=' + maxN + '</text>' +
    '<text x="6" y="' + (padT + 8) + '" fill="var(--muted)" font-size="10">' + Math.round(maxRps) + '</text>' +
    '</svg>';
}

function renderResult(data) {
  const l = data.littlesLaw;
  const f = data.fanoutTail;
  const u = data.usl;
  el('kpiInflight').textContent = l.inflightConcurrency.toLocaleString();
  el('kpiWorkers').textContent = l.recommendedWorkers + 'x';
  el('kpiP99').textContent = f.fanoutP99Ms + ' ms';
  el('kpiP99').className = 'val ' + (f.tailAmplification > 2.0 ? 'warn' : 'good');
  el('kpiRss').textContent = l.totalRssGb + ' GB';

  el('littlesList').innerHTML =
    '<li><span>Fitted Mean Latency</span><span>' + l.meanMs + ' ms</span></li>' +
    '<li><span>Min Workers (0% headroom)</span><span>' + l.minWorkers + '</span></li>' +
    '<li><span>Cluster Saturation RPS</span><span>' + l.maxClusterRps.toLocaleString() + '</span></li>' +
    '<li><span>Target Utilization</span><span>' + l.utilizationPct + '%</span></li>';

  el('fanoutList').innerHTML =
    '<li><span>Single-Hop p99</span><span>' + f.singleP99Ms + ' ms</span></li>' +
    '<li><span>Fan-out p50 / p95</span><span>' + f.fanoutP50Ms + ' / ' + f.fanoutP95Ms + ' ms</span></li>' +
    '<li><span>P(&ge;1 slow call &gt; p95)</span><span>' + f.probSlowCallPct + '%</span></li>' +
    '<li><span>Tail Amplification</span><span>' + f.tailAmplification + 'x</span></li>';

  el('uslPeakBadge').textContent = 'Peak N=' + u.peakN + ' (' + u.peakRps.toLocaleString() + ' RPS)' + (u.retrograde ? ' · Retrograde past peak' : '');
  renderChart(u);
}

async function runCalc() {
  const t0 = performance.now();
  el('statusBar').textContent = 'Computing via /api/calc...';
  try {
    const res = await fetch('/api/calc', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(getPayload())
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || 'Calculation failed');
    renderResult(data);
    const ms = Math.round(performance.now() - t0);
    el('statusBar').textContent = 'Computed via /api/calc in ' + ms + ' ms';
  } catch (err) {
    el('statusBar').textContent = 'Error: ' + err.message;
  }
}

async function loadPresets() {
  try {
    const res = await fetch('/api/presets');
    const { presets } = await res.json();
    const bar = el('presetsBar');
    bar.innerHTML = '';
    for (const p of presets) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'preset-btn';
      btn.textContent = p.name;
      btn.addEventListener('click', () => {
        for (const f of fields) if (p[f] !== undefined) el(f).value = p[f];
        runCalc();
      });
      bar.appendChild(btn);
    }
  } catch (_) {}
}

el('calcBtn').addEventListener('click', runCalc);
for (const f of fields) el(f).addEventListener('change', runCalc);
el('themeBtn').addEventListener('click', () => {
  const root = document.documentElement;
  const next = root.getAttribute('data-theme') === 'dark' ? 'light' : 'dark';
  root.setAttribute('data-theme', next);
  el('themeBtn').textContent = next === 'dark' ? 'Light Mode' : 'Dark Mode';
});

loadPresets();
runCalc();
</script>
</body>
</html>`;

export default {
  async fetch(request) {
    const url = new URL(request.url);
    const { pathname } = url;

    if (request.method === 'GET' && pathname === '/health') {
      return jsonResponse({ ok: true });
    }

    if (request.method === 'GET' && pathname === '/api/presets') {
      return jsonResponse({ presets: PRESETS });
    }

    if (request.method === 'POST' && pathname === '/api/calc') {
      let body;
      try {
        body = await request.json();
      } catch {
        return jsonResponse({ error: 'Invalid JSON payload' }, 400);
      }
      if (!body || typeof body !== 'object') {
        return jsonResponse({ error: 'Expected JSON object' }, 400);
      }
      return jsonResponse(computeModel(body));
    }

    if (request.method === 'GET' && pathname === '/') {
      return htmlResponse(HTML_PAGE);
    }

    return jsonResponse({ error: 'Not found' }, 404);
  }
};