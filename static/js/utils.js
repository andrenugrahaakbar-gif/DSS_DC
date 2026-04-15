// static/js/utils.js

const DC_COLORS = {
  DC1: '#185FA5', DC2: '#3B6D11', DC3: '#854F0B', DC4: '#534AB7'
};
const DC_LIGHT  = {
  DC1: '#E6F1FB', DC2: '#EAF3DE', DC3: '#FAEEDA', DC4: '#EEEDFE'
};

function fmt(n, dec=1) {
  if (n == null || isNaN(n)) return '—';
  return Number(n).toLocaleString('id-ID', { maximumFractionDigits: dec });
}

function fmtPct(n, dec=1) {
  if (n == null || isNaN(n)) return '—';
  return Number(n).toFixed(dec) + '%';
}

function diffBadge(val, reverse=false) {
  const num = parseFloat(val);
  if (isNaN(num)) return `<span>${val}</span>`;
  const positive = reverse ? num < 0 : num > 0;
  const cls = positive ? 'diff-positive' : 'diff-negative';
  const sign = num > 0 ? '+' : '';
  return `<span class="${cls}">${sign}${fmt(num)}%</span>`;
}

function utilBadge(util) {
  const u = parseFloat(util);
  if (u > 1.0)  return `<span class="badge badge-red">${fmtPct(u*100)} OL</span>`;
  if (u > 0.8)  return `<span class="badge badge-amber">${fmtPct(u*100)} Hi</span>`;
  if (u > 0.6)  return `<span class="badge badge-green">${fmtPct(u*100)} OK</span>`;
  return `<span class="badge badge-blue">${fmtPct(u*100)} Low</span>`;
}

function progressBar(pct, color='blue') {
  const w = Math.min(100, Math.max(0, pct));
  const c = pct > 100 ? 'red' : pct > 80 ? 'amber' : color;
  return `<div class="progress-wrap">
    <div class="progress-bar"><div class="progress-fill ${c}" style="width:${w}%"></div></div>
    <span style="font-size:11px;color:var(--c-muted);min-width:36px">${fmtPct(pct,0)}</span>
  </div>`;
}

function dcTag(dcId, city) {
  return `<span class="dc-tag">
    <span class="dc-dot dc-${dcId}"></span>${city || dcId}
  </span>`;
}

function showLoader(el) {
  el.innerHTML = `<div class="loader"><div class="spinner"></div>Memproses...</div>`;
}

function showEmpty(el, msg='Belum ada data. Jalankan optimizer terlebih dahulu.') {
  el.innerHTML = `<div class="empty-state">
    <div class="icon">&#9711;</div>
    <div>${msg}</div>
  </div>`;
}

// Shared state: hasil optimizer tersimpan di sessionStorage
function saveResults(data) {
  sessionStorage.setItem('dss_results', JSON.stringify(data));
}
function loadResults() {
  const raw = sessionStorage.getItem('dss_results');
  return raw ? JSON.parse(raw) : null;
}
function saveParams(p) {
  sessionStorage.setItem('dss_params', JSON.stringify(p));
}
function loadParams() {
  const raw = sessionStorage.getItem('dss_params');
  return raw ? JSON.parse(raw) : null;
}