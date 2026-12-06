// Page logic: the stage controls, the twelve-graphs explorer, the leakage audit, and the numbers computed from the tables.
import { Stage3D, NET_IDS, divRamp } from './graph3d.js';

const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const MINUS = '−';
const f = (x, dp = 3) => (x < 0 && Math.abs(x) >= 0.5 * 10 ** -dp ? MINUS : '') + Math.abs(x).toFixed(dp);
const fs = (x, dp = 2) => (x >= 0 ? '+' : MINUS) + Math.abs(x).toFixed(dp);
const pct = (x, dp = 1) => (x * 100).toFixed(dp) + '%';
const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;
const NS = 'http://www.w3.org/2000/svg';
const el = (tag, attrs = {}, parent) => { const e = document.createElementNS(NS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); if (parent) parent.appendChild(e); return e; };
const normPdf = (x) => Math.exp(-0.5 * x * x) / Math.sqrt(2 * Math.PI);
const erf = (x) => { const s = Math.sign(x); x = Math.abs(x); const t = 1 / (1 + 0.3275911 * x); const y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x); return s * y; };
const Phi = (x) => 0.5 * (1 + erf(x / Math.SQRT2));

const [stageData, cons, paper] = await Promise.all(['data/stage.json', 'data/constructions.json', 'data/paper.json'].map((u) => fetch(u).then((r) => r.json())));
const NETNAME = Object.fromEntries(stageData.networks.map((n) => [n.id, n.name]));

/* ======================================================================== the stage */
const viewer = $('#viewer'), canvas = $('#gl');
const ctl = { load: 0, group: 'high', ampT: 0, lens: 'net' };
const ampOf = (t) => Math.pow(10, t);
let stage = null;

// network key and diverging legend
$('#netkey').innerHTML = NET_IDS.map((id) => `<span><i style="--c:var(--n-${id})"></i>${id}</span>`).join('') + '<span><i class="ring"></i>working-memory region</span>';
{
  const ramp = divRamp(), c = $('#dbar').getContext('2d'), w = $('#dbar').width;
  for (let x = 0; x < w; x++) { const [r, g, b] = ramp(((x / (w - 1)) * 2 - 1) * 0.35); c.fillStyle = `rgb(${r * 255 | 0},${g * 255 | 0},${b * 255 | 0})`; c.fillRect(x, 0, 1, 10); }
}

function zRaw(group, kind, key, load) {
  const a = stageData.z[group]['0bk'][kind][key], b = stageData.z[group]['2bk'][kind][key];
  return { m: (1 - load) * a.m + load * b.m, a, b };
}
const qAt = (g, load) => (1 - load) * stageData.graph.Q[g]['0bk'].m + load * stageData.graph.Q[g]['2bk'].m;

const dqh = stageData.dQ.high, dql = stageData.dQ.low, dq0 = cons.rows.find((r) => r.original).dq;
$('#dqnote').textContent = `From 0-back to 2-back, Q changes by ${f(dqh, 4)} in the high-efficiency group and ${f(dql, 4)} in the low-efficiency group; the groups do not differ (p = ${dq0.p.toFixed(2)}).`;
function refreshReadout() {
  const l = ctl.load;
  const lab = l < 0.02 ? '0-back' : l > 0.98 ? '2-back' : `${Math.round(l * 100)}% of the way to 2-back`;
  $('#loadv').textContent = lab;
  const amp = ampOf(ctl.ampT);
  $('#ampv').textContent = amp < 1.04 ? '×1, true scale' : `×${amp < 10 ? amp.toFixed(1) : Math.round(amp)}, not to scale`;
  const at = l < 0.02 ? '0\u2011back' : l > 0.98 ? '2\u2011back' : 'between the loads (morph)';
  $('#dqh').textContent = f(qAt('high', l), 4); $('#dql').textContent = f(qAt('low', l), 4);
  $('#dqh').nextElementSibling.textContent = `Q, high-efficiency group, ${at}`;
  $('#dql').nextElementSibling.textContent = `Q, low-efficiency group, ${at}`;
}

function describe(h) {
  if (!h) return 'Hover a cluster, a ribbon or a dot to read its numbers. Drag a cluster to pull on the springs; let go and it settles back.';
  const g = ctl.group === 'low' ? 'low' : 'high';
  const pair = (kind, key) => {
    const H = zRaw('high', kind, key, 0), L = zRaw('low', kind, key, 0);
    return `high ${H.a.m.toFixed(3)} to ${H.b.m.toFixed(3)}, low ${L.a.m.toFixed(3)} to ${L.b.m.toFixed(3)} (0-back to 2-back).`;
  };
  if (h.kind === 'hub') {
    const id = NET_IDS[h.i], n = stageData.networks[h.i];
    return `${NETNAME[id]} (${id}), ${n.parcels.length} parcels. Mean connectivity inside the network, Fisher-z: ${pair('within', id)}${h.dragging ? ' Pulling on it.' : ''}`;
  }
  if (h.kind === 'edge') {
    const [a, b] = stageData.pairs[h.k];
    return `${a} and ${b}, mean connectivity between the two networks, Fisher-z: ${pair('between', a + '_' + b)}`;
  }
  const c = stage.primary, p = c.parcels[h.i], net = stageData.networks[p.net];
  if (!p.roi) return `${p.label}, ${NETNAME[net.id]}. One of the 30 graph parcels, but not one of the 14 working-memory regions, so there is no activation comparison.`;
  const r = stageData.rois.find((x) => x.id === p.roi), merged = (p.roi === 'mPFC' || p.roi === 'PCC') ? ' (left and right parcels share this region)' : '';
  return `${p.label}, ${NETNAME[net.id]}. Working-memory region ${r.label}${merged}. Group effect, high minus low efficiency: d = ${r.d0s} at 0-back, ${r.d2s} at 2-back${r.pattern ? ', the precise-activation pattern' : ''}.`;
}
function tipText(h) {
  if (!h) return '';
  if (h.kind === 'hub') return `${NET_IDS[h.i]} · ${NETNAME[NET_IDS[h.i]]}`;
  if (h.kind === 'edge') return stageData.pairs[h.k].join(' – ');
  return stage.primary.parcels[h.i].label;
}
const tip = $('#tip'), touch = $('#touch');
function onHover(h, pt) {
  touch.textContent = describe(h);
  if (h && pt && !h.dragging) { tip.hidden = false; tip.textContent = tipText(h); tip.style.left = Math.min(pt.x + 14, viewer.clientWidth - 200) + 'px'; tip.style.top = Math.max(8, pt.y - 34) + 'px'; } else tip.hidden = true;
}

function pushState(instant = false) {
  if (stage) stage.setState({ load: ctl.load, group: ctl.group, amp: ampOf(ctl.ampT), lens: ctl.lens }, instant);
  refreshReadout();
}
$('#load').addEventListener('input', (e) => { ctl.load = +e.target.value; pushState(); });
$('#amp').addEventListener('input', (e) => { ctl.ampT = +e.target.value; pushState(); });
function seg(id, key, cb) {
  $$('button', $(id)).forEach((b) => b.addEventListener('click', () => { $$('button', $(id)).forEach((x) => x.setAttribute('aria-pressed', x === b ? 'true' : 'false')); ctl[key] = b.dataset.v; cb && cb(); pushState(); }));
}
seg('#group', 'group');
seg('#lens', 'lens', () => { $('#dlegend').hidden = ctl.lens !== 'act'; });
const spinBtn = $('#spin');
function setSpin(paused) { if (stage) stage.setPaused(paused); spinBtn.setAttribute('aria-pressed', paused ? 'true' : 'false'); spinBtn.textContent = paused ? 'Resume rotation' : 'Pause rotation'; }
spinBtn.addEventListener('click', () => setSpin(spinBtn.getAttribute('aria-pressed') !== 'true'));
$('#resetview').addEventListener('click', () => stage && stage.resetView());
$('#settle').addEventListener('click', () => stage && stage.shake());

try {
  stage = new Stage3D(viewer, canvas, stageData, { onHover, reduced });
  $('#loading').remove();
} catch (err) {
  console.warn('WebGL unavailable, showing a still image', err);
  viewer.classList.add('nogl'); const im = $('#still'); im.src = 'assets/stage-still.jpg'; im.hidden = false; $('#loading').textContent = 'WebGL is not available, so this is a still image. The numbers on the right still work.';
  $('#spin').hidden = $('#resetview').hidden = $('#settle').hidden = true;
}
setSpin(reduced);
refreshReadout();

// the numbers table
{
  const cell = (g, c, kind, key) => { const x = stageData.z[g][c][kind][key]; return `${x.m.toFixed(3)} <span style="opacity:.6">(${(x.sd / 10).toFixed(3)})</span>`; };
  let h = '<thead><tr><th>Connectivity</th><th>High, 0-back</th><th>High, 2-back</th><th>Low, 0-back</th><th>Low, 2-back</th></tr></thead><tbody>';
  NET_IDS.forEach((n) => { h += `<tr><th>${n} inside</th>` + [['high', '0bk'], ['high', '2bk'], ['low', '0bk'], ['low', '2bk']].map(([g, c]) => `<td>${cell(g, c, 'within', n)}</td>`).join('') + '</tr>'; });
  stageData.pairs.forEach(([a, b]) => { h += `<tr><th>${a} and ${b}</th>` + [['high', '0bk'], ['high', '2bk'], ['low', '0bk'], ['low', '2bk']].map(([g, c]) => `<td>${cell(g, c, 'between', a + '_' + b)}</td>`).join('') + '</tr>'; });
  const Q = stageData.graph.Q;
  h += '<tr><th>Modularity Q</th>' + [['high', '0bk'], ['high', '2bk'], ['low', '0bk'], ['low', '2bk']].map(([g, c]) => `<td>${f(Q[g][c].m, 4)} <span style="opacity:.6">(${(Q[g][c].sd / 10).toFixed(4)})</span></td>`).join('') + '</tr></tbody>';
  $('#numtable').innerHTML = h;
}

/* ======================================================================== twelve graphs */
const rowsData = cons.rows;
const LO = -0.4, HI = 0.8, pos = (v) => ((Math.min(HI, Math.max(LO, v)) - LO) / (HI - LO)) * 100;
const zeroPct = pos(0);
let sel = rowsData.findIndex((r) => r.original);
const frows = $('#frows');
rowsData.forEach((r, i) => {
  const b = document.createElement('button'); b.type = 'button'; b.className = 'frow'; b.setAttribute('role', 'radio'); b.dataset.i = i; b.style.setProperty('--zero', zeroPct + '%');
  const track = (m, cls) => `<span class="track ${cls}" style="--zero:${zeroPct}%"><span class="ci" style="left:${pos(m.ci[0])}%;width:${pos(m.ci[1]) - pos(m.ci[0])}%"></span><span class="dot${m.p < 0.05 ? ' sig' : ''}" style="left:${pos(m.d)}%"></span></span>`;
  b.innerHTML = `<span class="fl"><span class="ftag">${r.label.replace('>', '&gt;')}${r.original ? ' (original)' : ''}</span><small>${r.family}</small></span>${track(r.qrun, 't1')}${track(r.dq, 't2')}`;
  b.addEventListener('click', () => select(i)); frows.appendChild(b);
});
frows.addEventListener('keydown', (e) => {
  if (!['ArrowDown', 'ArrowUp', 'ArrowLeft', 'ArrowRight'].includes(e.key)) return; e.preventDefault();
  select((sel + (e.key === 'ArrowDown' || e.key === 'ArrowRight' ? 1 : rowsData.length - 1)) % rowsData.length, true);
});
for (const id of ['ax1', 'ax2']) { const a = $('#' + id); [-0.2, 0, 0.2, 0.4, 0.6].forEach((v) => { const s = document.createElement('span'); s.style.left = pos(v) + '%'; s.textContent = v === 0 ? '0' : (v < 0 ? MINUS : '') + Math.abs(v).toFixed(1); a.appendChild(s); }); }

function bells(d) {
  const svg = $('#bells'); svg.innerHTML = '';
  const x0 = -3.4, x1 = 3.4 + Math.max(0, d), W = 320, H = 150, base = 108, top = 12;
  const X = (x) => 10 + ((x - x0) / (x1 - x0)) * (W - 20), Y = (y) => base - y / 0.4 * (base - top);
  const curve = (mu) => { let p = ''; for (let i = 0; i <= 80; i++) { const x = x0 + (i / 80) * (x1 - x0); p += (i ? 'L' : 'M') + X(x).toFixed(1) + ' ' + Y(normPdf(x - mu)).toFixed(1); } return p; };
  el('path', { d: curve(d) + `L${X(x1)} ${base}L${X(x0)} ${base}Z`, class: 'gh' }, svg);
  el('path', { d: curve(0), class: 'gl' }, svg);
  el('line', { x1: 10, x2: W - 10, y1: base, y2: base, class: 'gz' }, svg);
  el('line', { x1: X(0), x2: X(0), y1: top + 10, y2: base, class: 'gz' }, svg);
  el('line', { x1: X(d), x2: X(d), y1: top + 10, y2: base, class: 'gz' }, svg);
  const t1 = el('text', { x: X(0), y: base + 14, 'text-anchor': 'middle' }, svg); t1.textContent = 'low efficiency';
  const t2 = el('text', { x: X(d), y: base + 28, 'text-anchor': 'middle' }, svg); t2.textContent = 'high efficiency';
}
const dfmt = (m) => `${f(m.d, 2)} (p = ${m.p < 0.001 ? '< 0.001' : m.p.toFixed(m.p < 0.1 ? 3 : 2)})`;
function select(i, focus) {
  sel = i; const r = rowsData[i];
  $$('.frow', frows).forEach((b, k) => { b.setAttribute('aria-checked', k === i ? 'true' : 'false'); b.tabIndex = k === i ? 0 : -1; if (focus && k === i) b.focus(); });
  $('#fname').textContent = r.label + (r.original ? ' (original analysis)' : '');
  $('#fdesc').textContent = r.desc;
  bells(r.qrun.d);
  const acc = Phi(Math.abs(r.qrun.d) / 2), ovl = 2 * Phi(-Math.abs(r.qrun.d) / 2);
  $('#bellnote').innerHTML = `Illustration, not the participants’ data: two bell curves of equal width whose centres lie d = ${f(r.qrun.d, 2)} standard deviations apart. They overlap by ${Math.round(ovl * 100)}%, and the best guess from this one number alone is right ${Math.round(acc * 100)}% of the time (Φ(d/2); chance is 50%).`;
  $('#fnums').innerHTML = `<dt>Whole-run Q gap</dt><dd>d = ${dfmt(r.qrun)}</dd><dt>Mean of 0- and 2-back Q</dt><dd>d = ${dfmt(r.qcond)}</dd><dt>Group difference in ΔQ</dt><dd>d = ${dfmt(r.dq)}</dd><dt>Mean change 0- to 2-back</dt><dd>high ${f(r.dq.mean_high, 4)}, low ${f(r.dq.mean_low, 4)}</dd>`;
}
select(sel);
frows.querySelector('.frow[aria-checked="true"]').tabIndex = 0;

// statements computed from the table
{
  const n = rowsData.length, stable = rowsData.filter((r) => r.dq.p >= 0.05).length, same = rowsData.filter((r) => r.qrun.d > 0).length, sigGap = rowsData.filter((r) => r.qrun.p < 0.05).length;
  const dens = rowsData.filter((r) => r.family === 'Matched density'), dmax = Math.max(...dens.map((r) => r.qrun.d));
  const lis = [
    [`${stable} of ${n}`, `constructions where the two groups do not differ in the change of modularity under load (p ≥ 0.05). The exception is ${rowsData.filter((r) => r.dq.p < 0.05).map((r) => r.label).join(', ')} (p = ${rowsData.find((r) => r.dq.p < 0.05).dq.p.toFixed(2)}).`],
    [`${same} of ${n}`, 'constructions where the whole-run gap points the same way, with the high-efficiency group above the low-efficiency group.'],
    [`${sigGap} of ${n}`, `constructions where that gap reaches p < 0.05 without correction: ${rowsData.filter((r) => r.qrun.p < 0.05).map((r) => r.label).join(', ')}.`],
    [`d ≤ ${dmax.toFixed(2)}`, `largest whole-run gap among the ${dens.length} graphs with matched density.`],
  ];
  $('#computed').innerHTML = lis.map(([b, t]) => `<li><b>${b}</b>${t}</li>`).join('');
  $('#v-stab').textContent = `${stable} of ${n}`; $('#v-gap').textContent = `${sigGap} of ${n}`;
}

/* ======================================================================== leakage audit */
const on = { brain: true, ies: false, beh: false };
const rep = Object.fromEntries(paper.leakage.map((r) => [r.id, r]));
const nullLR = paper.classifiers.find((c) => c.name === 'Logistic Regression');
const AX0 = 0.4, AX1 = 1.0, GX0 = 40, GX1 = 610, gx = (v) => GX0 + ((v - AX0) / (AX1 - AX0)) * (GX1 - GX0);
const gauge = $('#gauge');
const gsvg = el('svg', { viewBox: '0 0 640 250', 'aria-hidden': 'true' }, gauge);
const BT = 34, BB = 206;       // top and bottom of the null band
el('rect', { x: gx(nullLR.null_mean - 2 * nullLR.null_sd), y: BT, width: gx(nullLR.null_mean + 2 * nullLR.null_sd) - gx(nullLR.null_mean - 2 * nullLR.null_sd), height: BB - BT, class: 'nullband2' }, gsvg);
el('rect', { x: gx(nullLR.null_mean - nullLR.null_sd), y: BT, width: gx(nullLR.null_mean + nullLR.null_sd) - gx(nullLR.null_mean - nullLR.null_sd), height: BB - BT, class: 'nullband' }, gsvg);
el('line', { x1: gx(0.5), x2: gx(0.5), y1: BT - 8, y2: BB + 4, class: 'chance' }, gsvg);
el('line', { x1: GX0, x2: GX1, y1: BB + 4, y2: BB + 4, class: 'axis' }, gsvg);
[0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0].forEach((v) => { const t = el('text', { x: gx(v), y: BB + 22, 'text-anchor': 'middle' }, gsvg); t.textContent = Math.round(v * 100) + '%'; });
[['brain only', 0.515, 'middle'], ['IES alone', 0.83, 'end'], ['all 98', 0.875, 'start']].forEach(([t, v, a]) => { const e = el('text', { x: gx(v) + (a === 'end' ? 4 : a === 'start' ? -4 : 0), y: 16, 'text-anchor': a, class: 'ghost-label' }, gsvg); e.textContent = t; });
const MODELS = [{ k: 'lr', name: 'Logistic regression', y: 98, c: 'var(--h-brain)' }, { k: 'gbm', name: 'Gradient boosting', y: 168, c: 'var(--h-llm)' }];
const marks = {};
MODELS.forEach((m) => {
  const g = el('g', {}, gsvg);
  el('text', { x: GX0 + 2, y: m.y - 24, class: 'rowlab' }, g).textContent = m.name;
  paper.leakage.forEach((r) => { el('line', { x1: gx(r[m.k]), x2: gx(r[m.k]), y1: m.y - 16, y2: m.y + 16, stroke: 'currentColor', 'stroke-width': 1.5, class: 'ghost', style: 'color:var(--slide-ink)' }, g); });
  const bar = el('rect', { x: gx(0.5), y: m.y - 11, width: 0, height: 22, rx: 3, fill: m.c }, g);
  const dot = el('circle', { cx: gx(0.5), cy: m.y, r: 12, fill: m.c, stroke: 'var(--slide)', 'stroke-width': 3 }, g);
  marks[m.k] = { bar, dot, v: 0.5 };
});

function tween(m, to) {
  const from = m.v; if (reduced || Math.abs(from - to) < 1e-4) { setMark(m, to); return; }
  const t0 = performance.now(), dur = 520; cancelAnimationFrame(m.raf);
  const stepf = (now) => { const u = Math.min(1, (now - t0) / dur), e = 1 - Math.pow(1 - u, 3); setMark(m, from + (to - from) * e); if (u < 1) m.raf = requestAnimationFrame(stepf); };
  m.raf = requestAnimationFrame(stepf);
}
function setMark(m, v) { m.v = v; const x = gx(v), x0 = gx(0.5); m.bar.setAttribute('x', Math.min(x, x0)); m.bar.setAttribute('width', Math.abs(x - x0)); m.dot.setAttribute('cx', x); m.dot.style.opacity = 1; }

function leakKey() {
  const { brain, ies, beh } = on;
  if (brain && !ies && !beh) return 'brain';
  if (!brain && ies && !beh) return 'ies';
  if (brain && ies && beh) return 'all';
  return null;
}
function renderLeak() {
  $$('#feat button').forEach((b) => b.setAttribute('aria-pressed', on[b.dataset.f] ? 'true' : 'false'));
  const k = leakKey(), box = $('#gnums');
  if (k) {
    const r = rep[k];
    tween(marks.lr, r.lr); tween(marks.gbm, r.gbm);
    box.innerHTML = `<div><b>${pct(r.lr)}</b>logistic regression</div><div><b>${pct(r.gbm)}</b>gradient boosting</div><div class="un"><b>${r.label}</b>5-fold stratified cross-validation, N = 200</div>`;
    $('#gnote').textContent = {
      brain: `Both models sit inside the band a model with no signal falls in (${nullLR.null_mean.toFixed(3)} ± ${nullLR.null_sd.toFixed(3)}). Nothing above chance.`,
      ies: 'One behavioural score, with no brain data at all, recovers the group 81 to 83% of the time. IES is inverse efficiency, reaction time divided by accuracy, and the label itself is built from the same behaviour.',
      all: `With the behavioural scores in, accuracy is ${pct(rep.all.lr)} and ${pct(rep.all.gbm)}. Take them out and it falls back to ${pct(rep.brain.lr)} and ${pct(rep.brain.gbm)}, so almost all of the accuracy comes from the variables that define the label.`,
    }[k];
  } else {
    [marks.lr, marks.gbm].forEach((m) => { cancelAnimationFrame(m.raf); m.v = 0.5; m.bar.setAttribute('width', 0); m.dot.style.opacity = 0.18; });
    const none = !on.brain && !on.ies && !on.beh;
    box.innerHTML = `<div class="un"><b>${none ? 'No features' : 'Not reported'}</b>${none ? 'nothing to classify' : 'the paper did not run this combination'}</div>`;
    $('#gnote').textContent = none ? 'Switch at least one feature group on.' : 'There is no number to show for this combination. The paper ran brain features only, IES alone, and all 98 features (brain plus all eight behavioural scores). The buttons below jump to those.';
  }
}
$$('#feat button').forEach((b) => b.addEventListener('click', () => { on[b.dataset.f] = !on[b.dataset.f]; renderLeak(); }));
$$('.presets [data-p]').forEach((b) => b.addEventListener('click', () => { const p = b.dataset.p; on.brain = p === 'brain' || p === 'all'; on.ies = p === 'ies' || p === 'all'; on.beh = p === 'all'; renderLeak(); }));
renderLeak();

// table of every model on brain features
{
  let h = '<thead><tr><th>Model</th><th class="num">Accuracy</th><th class="num">AUC</th><th class="num">Null, mean ± SD</th><th class="num">p</th><th class="num">p, FDR</th></tr></thead><tbody>';
  paper.classifiers.forEach((c) => { h += `<tr${c.name === 'Random Forest' ? ' class="hi"' : ''}><td>${c.name}</td><td class="num">${c.acc.toFixed(3)}</td><td class="num">${c.auc.toFixed(3)}</td><td class="num">${c.null_mean.toFixed(3)} ± ${c.null_sd.toFixed(3)}</td><td class="num">${c.p.toFixed(3)}</td><td class="num">${c.p_fdr.toFixed(2)}</td></tr>`; });
  paper.other_models.forEach((c) => { h += `<tr><td>${c.name}</td><td class="num">${c.acc.toFixed(3)}</td><td class="num">not reported</td><td class="num">not reported</td><td class="num">n.s.</td><td class="num">n.s.</td></tr>`; });
  $('#clftable').innerHTML = h + '</tbody>';
}
$('#agr').textContent = Math.round(paper.agreement_ies * 100) + '%';
function renderRho() { const r = +$('#rho').value; $('#rhov').textContent = r.toFixed(2); $('#rhoacc').textContent = Math.round((0.5 + Math.asin(r) / Math.PI) * 100) + '%'; }
$('#rho').addEventListener('input', renderRho); renderRho();

/* ======================================================================== found and not found */
{
  const b = paper.behaviour; $('#v-acc0').textContent = (b.acc[0] * 100).toFixed(1); $('#v-acc1').textContent = (b.acc[1] * 100).toFixed(1);
  $('#v-rt0').textContent = Math.round(b.rt[0]); $('#v-rt1').textContent = Math.round(b.rt[1]);
  const a = paper.activation; $('#v-binom').textContent = a.binom_p.toFixed(3); $('#v-perm').textContent = a.perm_p.toFixed(3);
  const pat = stageData.rois.filter((r) => r.d0 < 0 && r.d2 >= 0).length; $('#v-pat').textContent = `${pat} of ${stageData.rois.length}`;
  $('#v-r2e').textContent = f(paper.ridge.E.r2, 3); $('#v-r2i').textContent = f(paper.ridge.IES.r2, 3);
}
{
  const svg = $('#slope'), X0 = 70, X1 = 290, d2y = (d) => 18 + ((0.15 - d) / 0.55) * 140;
  [-0.4, -0.3, -0.2, -0.1, 0, 0.1].forEach((v) => { const t = el('text', { x: 40, y: d2y(v) + 3, 'text-anchor': 'end' }, svg); t.textContent = v === 0 ? '0' : (v < 0 ? MINUS : '+') + Math.abs(v).toFixed(1); if (v === 0) el('line', { x1: 46, x2: 330, y1: d2y(0), y2: d2y(0), class: 'zero' }, svg); });
  [['0-back', X0], ['2-back', X1]].forEach(([t, x]) => { const e = el('text', { x, y: 180, 'text-anchor': 'middle' }, svg); e.textContent = t; });
  const yl = el('text', { x: 6, y: 10 }, svg); yl.textContent = 'd, high minus low';
  const note = $('#slopenote'), base = note.innerHTML;
  [...stageData.rois].sort((a, b) => a.pattern - b.pattern).forEach((r) => {
    const g = el('g', { tabindex: 0, 'aria-label': `${r.label}: d = ${r.d0s} at 0-back, ${r.d2s} at 2-back${r.pattern ? ', precise-activation pattern' : ''}` }, svg);
    const ln = el('line', { x1: X0, y1: d2y(r.d0), x2: X1, y2: d2y(r.d2), class: 'ln' + (r.pattern ? ' pat' : '') }, g);
    el('circle', { cx: X0, cy: d2y(r.d0), r: 3, class: r.pattern ? 'pat-c' : '' }, g); el('circle', { cx: X1, cy: d2y(r.d2), r: 3, class: r.pattern ? 'pat-c' : '' }, g);
    el('line', { x1: X0, y1: d2y(r.d0), x2: X1, y2: d2y(r.d2), class: 'hit' }, g);
    const show = () => { ln.classList.add('on'); note.textContent = `${r.label}: d = ${r.d0s} at 0-back, ${r.d2s} at 2-back${r.pattern ? ' (precise-activation pattern)' : ''}.`; };
    const hide = () => { ln.classList.remove('on'); note.innerHTML = base; };
    g.addEventListener('pointerenter', show); g.addEventListener('pointerleave', hide); g.addEventListener('focus', show); g.addEventListener('blur', hide);
  });
}

/* ======================================================================== capture hooks */
window.__stage = stage;
window.__setTime = (t, W) => { if (stage) stage.setTime(t, W); };
window.__apply = (o) => {
  if ('load' in o) { ctl.load = o.load; $('#load').value = o.load; }
  if ('ampT' in o) { ctl.ampT = o.ampT; $('#amp').value = o.ampT; }
  if ('group' in o) { ctl.group = o.group; $$('#group button').forEach((x) => x.setAttribute('aria-pressed', x.dataset.v === o.group ? 'true' : 'false')); }
  if ('lens' in o) { ctl.lens = o.lens; $$('#lens button').forEach((x) => x.setAttribute('aria-pressed', x.dataset.v === o.lens ? 'true' : 'false')); $('#dlegend').hidden = o.lens !== 'act'; }
  pushState(!!o.instant);
};
document.documentElement.dataset.ready = '1';
