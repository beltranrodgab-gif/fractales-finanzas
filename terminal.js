/* Shared code for index.html and history.html: formatting, CSV loading, tables with green/red rows and flashing
   changes, a small SVG chart kit, clock and function keys. */
const START = 100000, BRANCH = 'claude/gifted-galileo-tms08q';
const RAW = `https://raw.githubusercontent.com/beltranrodgab-gif/fractales-finanzas/${BRANCH}/`;
const REPO = `https://github.com/beltranrodgab-gif/fractales-finanzas/blob/${BRANCH}/`;
const C = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const num = (s) => { const v = typeof s === 'number' ? s : parseFloat(s); return isFinite(v) ? v : NaN; };
const usd = (x, d = 2) => isFinite(x) ? (x < 0 ? '-' : '') + '$' + Math.abs(x).toLocaleString('en-US', {maximumFractionDigits: d, minimumFractionDigits: d}) : '—';
const susd = (x, d = 2) => isFinite(x) ? (x > 0 ? '+' : '') + usd(x, d) : '—';
const pct = (x, d = 2) => isFinite(x) ? (x > 0 ? '+' : '') + (x * 100).toFixed(d) + '%' : '—';
const cls = (x) => x > 0 ? 'up' : x < 0 ? 'down' : '';
const $ = (id) => document.getElementById(id);
const local = (t) => /\.[A-Z]+$/.test(t || '');
const px = (v, r) => v === '' || v == null || !isFinite(num(v)) ? '' : local(r.ticker) ? num(v).toLocaleString('en-US', {maximumFractionDigits: 2}) : usd(num(v));
const days = (a, b) => Math.round((Date.parse(b) - Date.parse(a)) / 864e5);

/* values that change between refreshes flash green (up) or red (down) */
const PREV = new Map();
function flash(el, key, value) {
  if (!el || !isFinite(value)) return;
  const old = PREV.get(key); PREV.set(key, value);
  if (old === undefined || old === value) return;
  el.classList.remove('flash-up', 'flash-down'); void el.offsetWidth;
  el.classList.add(value > old ? 'flash-up' : 'flash-down');
}
function set(id, text, value, colorBy) {
  const e = $(id); if (!e) return;
  e.textContent = text;
  if (colorBy !== undefined) { e.classList.remove('up', 'down'); const c = cls(colorBy); if (c) e.classList.add(c); }
  if (value !== undefined) flash(e, id, value);
}

function parseCSV(text) {
  const rows = []; let row = [], cell = '', q = false;
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if (q) { if (c === '"') { if (text[i + 1] === '"') { cell += '"'; i++; } else q = false; } else cell += c; }
    else if (c === '"') q = true;
    else if (c === ',') { row.push(cell); cell = ''; }
    else if (c === '\n' || c === '\r') { if (c === '\r' && text[i + 1] === '\n') i++; row.push(cell); cell = ''; if (row.length > 1 || row[0] !== '') rows.push(row); row = []; }
    else cell += c;
  }
  if (cell !== '' || row.length) { row.push(cell); rows.push(row); }
  if (!rows.length) return [];
  const head = rows[0];
  return rows.slice(1).map((r) => Object.fromEntries(head.map((h, i) => [h, r[i] ?? ''])));
}
async function getText(path) {   // freshest copy first (GitHub's file server), then the website's own copy
  for (const base of [RAW, '']) {
    try { const r = await fetch(base + path + (base ? '' : '?t=' + Date.now()), {cache: 'no-store'}); if (r.ok) return await r.text(); } catch (e) {}
  }
  return null;
}
const load = async (p) => { const t = await getText(p); return t ? parseCSV(t) : []; };
const loadJSON = async (p) => { const t = await getText(p); try { return t ? JSON.parse(t) : null; } catch (e) { return null; } };

function table(el, rows, cols, emptyMsg, rowClass) {
  el.replaceChildren();
  if (!rows.length) { const td = document.createElement('td'); td.className = 'empty'; td.textContent = emptyMsg; el.appendChild(document.createElement('tr')).appendChild(td); return; }
  const tr = el.appendChild(document.createElement('thead')).appendChild(document.createElement('tr'));
  cols.forEach(([, label, n]) => { const th = document.createElement('th'); th.textContent = label; if (n) th.className = 'n'; tr.appendChild(th); });
  const tb = el.appendChild(document.createElement('tbody'));
  rows.forEach((r, ri) => {
    const row = tb.appendChild(document.createElement('tr'));
    if (rowClass) { const c = rowClass(r); if (c) row.className = c; }
    cols.forEach(([key, label, n, f, flashKey]) => {
      const td = row.appendChild(document.createElement('td'));
      const v = typeof key === 'function' ? key(r) : r[key];
      const out = f ? f(v, r) : v;
      if (out instanceof Node) td.appendChild(out);
      else if (out && typeof out === 'object') { td.textContent = out.text; if (out.cls) td.className = out.cls; }
      else td.textContent = out ?? '';
      if (n) td.classList.add('n');
      if (flashKey) flash(td, el.id + '|' + flashKey(r) + '|' + label, num(v));
    });
  });
}

/* ---------- tiny SVG chart kit ---------- */
const NS = 'http://www.w3.org/2000/svg';
function frame(box) {
  box.replaceChildren();
  const svg = document.createElementNS(NS, 'svg'); svg.setAttribute('role', 'img'); box.appendChild(svg);
  const tip = document.createElement('div'); tip.className = 'tip'; box.appendChild(tip);
  const W = box.clientWidth, H = box.clientHeight; svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
  const el = (n, a) => { const e = document.createElementNS(NS, n); for (const k in a) e.setAttribute(k, a[k]); svg.appendChild(e); return e; };
  return {svg, tip, W, H, el};
}
function noData(box, msg) {
  const {el, W, H, svg} = frame(box); svg.setAttribute('aria-label', msg);
  const t = el('text', {x: W / 2, y: H / 2, 'text-anchor': 'middle'}); t.textContent = msg; t.style.fill = C('--amber');
}
function axes(f, lo, hi, fmt, m) {
  const y = (v) => m.t + (hi - v) / (hi - lo || 1) * (f.H - m.t - m.b);
  for (let i = 0; i <= 4; i++) {
    const v = lo + (hi - lo) * i / 4;
    f.el('line', {x1: m.l, x2: f.W - m.r, y1: y(v), y2: y(v), stroke: '#1f1f1f'});
    const t = f.el('text', {x: m.l - 6, y: y(v) + 4, 'text-anchor': 'end'}); t.textContent = fmt(v);
  }
  return y;
}
function showTip(f, x, y, text) {
  f.tip.style.display = 'block'; f.tip.textContent = text;
  const r = f.svg.getBoundingClientRect(), sx = r.width / f.W;
  f.tip.style.left = Math.min(Math.max(x * sx - f.tip.offsetWidth / 2, 0), r.width - f.tip.offsetWidth) + 'px';
  f.tip.style.top = Math.max(y * sx - 34, 0) + 'px';
}
function xLabels(f, pts, x, m) {
  const n = Math.min(Math.max(Math.floor((f.W - m.l - m.r) / 95), 2), pts.length);
  for (let i = 0; i < n; i++) {
    const d = pts[Math.round(i * (pts.length - 1) / Math.max(n - 1, 1))];
    const t = f.el('text', {x: x(d), y: f.H - 6, 'text-anchor': n === 1 ? 'middle' : i === 0 ? 'start' : i === n - 1 ? 'end' : 'middle'}); t.textContent = d.label;
  }
}
function margin(f, labels) {
  const probe = f.el('text', {x: -999, y: -999}); let w = 0;
  labels.forEach((s) => { probe.textContent = s; w = Math.max(w, probe.getComputedTextLength()); }); probe.remove(); return Math.ceil(w) + 12;
}
function lineChart(box, series, {fmt = (v) => v.toFixed(2), ref, lo, hi, label, tipFmt} = {}) {
  const all = series.flatMap((s) => s.pts).filter((p) => isFinite(p.v));
  if (all.length < 2) return noData(box, all.length ? 'ONE POINT SO FAR — NEEDS TWO' : 'NO DATA YET');
  const f = frame(box); f.svg.setAttribute('aria-label', label || 'chart');
  const vs = all.map((p) => p.v).concat(ref !== undefined ? [ref] : []);
  let L = lo ?? Math.min(...vs), Hh = hi ?? Math.max(...vs); const pad = (Hh - L) * 0.08 || Math.abs(Hh) * 0.01 || 1; if (lo === undefined) L -= pad; if (hi === undefined) Hh += pad;
  const m = {l: margin(f, [fmt(L), fmt(Hh)]), r: 10, t: 8, b: 22};
  const xs = all.map((p) => p.x), x0 = Math.min(...xs), x1 = Math.max(...xs);
  const x = (p) => m.l + (p.x - x0) / (x1 - x0 || 1) * (f.W - m.l - m.r);
  const y = axes(f, L, Hh, fmt, m);
  if (ref !== undefined) f.el('line', {x1: m.l, x2: f.W - m.r, y1: y(ref), y2: y(ref), stroke: C('--dim'), 'stroke-dasharray': '4 4'});
  series.forEach((s) => {
    const P = s.pts.filter((p) => isFinite(p.v)); if (!P.length) return;
    let d = ''; P.forEach((p, i) => { d += i ? (s.step ? `H${x(p)}V${y(p.v)}` : `L${x(p)},${y(p.v)}`) : `M${x(p)},${y(p.v)}`; });
    if (s.area !== undefined) f.el('path', {d: d + `L${x(P[P.length - 1])},${y(s.area)}L${x(P[0])},${y(s.area)}Z`, fill: s.color, opacity: 0.18});
    f.el('path', {d, fill: 'none', stroke: s.color, 'stroke-width': 2});
  });
  xLabels(f, series[0].pts, x, m);
  const dot = f.el('circle', {r: 4, fill: C('--yellow'), visibility: 'hidden'});
  f.svg.onpointermove = (e) => {
    const r = f.svg.getBoundingClientRect(), mx = (e.clientX - r.left) * f.W / r.width;
    let best = series[0].pts[0]; for (const p of series[0].pts) if (Math.abs(x(p) - mx) < Math.abs(x(best) - mx)) best = p;
    dot.setAttribute('cx', x(best)); dot.setAttribute('cy', y(best.v)); dot.setAttribute('visibility', 'visible');
    showTip(f, x(best), y(best.v), tipFmt ? tipFmt(best) : `${best.label}  ${fmt(best.v)}`);
  };
  f.svg.onpointerleave = () => { f.tip.style.display = 'none'; dot.setAttribute('visibility', 'hidden'); };
}
function barChart(box, bars, {fmt = (v) => v.toFixed(2), label, horizontal = false, xlab = true} = {}) {
  bars = bars.filter((b) => isFinite(b.v));
  if (!bars.length) return noData(box, 'NO DATA YET');
  const f = frame(box); f.svg.setAttribute('aria-label', label || 'bars');
  const col = (b) => b.color || (b.v >= 0 ? C('--up') : C('--down'));
  const lo = Math.min(0, ...bars.map((b) => b.v)), hi = Math.max(0, ...bars.map((b) => b.v));
  if (horizontal) {
    const m = {l: margin(f, bars.map((b) => b.label)), r: 74, t: 4, b: 4}, bh = (f.H - m.t - m.b) / bars.length;
    const x = (v) => m.l + (v - lo) / (hi - lo || 1) * (f.W - m.l - m.r);
    f.el('line', {x1: x(0), x2: x(0), y1: m.t, y2: f.H - m.b, stroke: C('--dim')});
    bars.forEach((b, i) => {
      const yy = m.t + i * bh, r = f.el('rect', {x: Math.min(x(0), x(b.v)), y: yy + bh * 0.18, width: Math.max(Math.abs(x(b.v) - x(0)), 1), height: bh * 0.64, fill: col(b)});
      const t = f.el('text', {x: m.l - 6, y: yy + bh / 2 + 4, 'text-anchor': 'end'}); t.textContent = b.label;
      const tv = f.el('text', {x: Math.max(x(b.v), x(0)) + 4, y: yy + bh / 2 + 4}); tv.textContent = fmt(b.v); tv.style.fill = col(b);
      r.onpointermove = () => showTip(f, x(b.v), yy, b.tip || `${b.label}  ${fmt(b.v)}`); r.onpointerleave = () => (f.tip.style.display = 'none');
    });
    return;
  }
  const m = {l: margin(f, [fmt(lo), fmt(hi)]), r: 8, t: 8, b: xlab ? 22 : 8};
  const y = axes(f, lo, hi, fmt, m), bw = (f.W - m.l - m.r) / bars.length;
  f.el('line', {x1: m.l, x2: f.W - m.r, y1: y(0), y2: y(0), stroke: C('--dim')});
  bars.forEach((b, i) => {
    const xx = m.l + i * bw, r = f.el('rect', {x: xx + bw * 0.12, width: Math.max(bw * 0.76, 1), y: Math.min(y(0), y(b.v)), height: Math.max(Math.abs(y(b.v) - y(0)), 1), fill: col(b)});
    r.onpointermove = () => showTip(f, xx + bw / 2, y(b.v), b.tip || `${b.label}  ${fmt(b.v)}`); r.onpointerleave = () => (f.tip.style.display = 'none');
  });
  if (xlab) xLabels(f, bars.map((b, i) => ({...b, i})), (d) => m.l + d.i * bw + bw / 2, m);
}


/* clock, function keys and the <GO> command line (LIVE, HIST, TRADES, YEARS, MONTHS…) */
const PAGES = {LIVE: 'index.html', ACCT: 'index.html#overview', POS: 'index.html#positions', MKT: 'index.html#markets', PERF: 'index.html#performance', ORD: 'index.html#orders', RISK: 'index.html#risk', REP: 'index.html#reports', HIST: 'history.html', BT: 'history.html',
  TRADES: 'history.html#trades', YEARS: 'history.html#years', MONTHS: 'history.html#months', SLEEVES: 'history.html#sleeves', HELP: 'history.html#help'};
function startClock(liveAge) {
  const tick = () => {
    const d = new Date(), ny = d.toLocaleTimeString('en-US', {timeZone: 'America/New_York', hour12: false});
    const c = document.getElementById('clock'); if (c) c.textContent = `NY ${ny} · UTC ${d.toISOString().slice(11, 19)} · ${d.toISOString().slice(0, 10)}`;
    const l = document.getElementById('live');
    if (l && liveAge) { const age = liveAge(); l.textContent = age === null ? '● CONNECTING' : `● LIVE · data checked ${age}s ago`; l.classList.toggle('stale', age === null || age > 180); }
  };
  setInterval(tick, 1000); tick();
  const f = document.getElementById('cmd');
  if (f) f.addEventListener('submit', (e) => {
    e.preventDefault(); const v = f.querySelector('input').value.trim().toUpperCase().replace(/\s*<?GO>?$/, '');
    if (PAGES[v]) location.href = PAGES[v]; else { f.querySelector('input').value = ''; f.querySelector('input').placeholder = 'UNKNOWN — TRY LIVE, HIST, TRADES'; }
  });
  addEventListener('keydown', (e) => { const k = {F1: 'LIVE', F2: 'HIST', F3: 'TRADES', F4: 'YEARS'}[e.key]; if (k) { e.preventDefault(); location.href = PAGES[k]; } });
}

/* labelled tabs: each section lists the tabs it belongs to in data-tab; the open tab is kept in the link (#trades …) */
function setupTabs(onChange) {
  const bar = document.getElementById('tabs'); if (!bar) return;
  const names = [...bar.querySelectorAll('button')].map((b) => b.dataset.t);
  const show = (t) => {
    if (!names.includes(t)) t = names[0];
    bar.querySelectorAll('button').forEach((b) => b.classList.toggle('on', b.dataset.t === t));
    document.querySelectorAll('section.p[data-tab]').forEach((s) => s.classList.toggle('off', !s.dataset.tab.split(' ').includes(t)));
    if (location.hash.slice(1) !== t) history.replaceState(null, '', '#' + t);
    onChange && onChange(t);
  };
  bar.addEventListener('click', (e) => { const b = e.target.closest('button'); if (b) show(b.dataset.t); });
  addEventListener('hashchange', () => show(location.hash.slice(1)));
  addEventListener('keydown', (e) => { if (e.target.tagName === 'INPUT') return; const i = Number(e.key); if (i >= 1 && i <= names.length) show(names[i - 1]); });
  show(location.hash.slice(1));
}
