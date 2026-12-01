/* scikit-rom studio graphics: mesh / field rendering on a canvas and SVG charts with export. */
'use strict';

const Colormap = {
  // piecewise-linear "turbo"-like rainbow, as used in FEM post-processors
  stops: [[0, [48, 18, 59]], [0.1, [65, 69, 171]], [0.2, [70, 117, 237]], [0.3, [57, 162, 252]], [0.4, [27, 207, 212]],
    [0.5, [36, 236, 166]], [0.6, [97, 252, 108]], [0.7, [164, 252, 59]], [0.8, [218, 225, 52]], [0.9, [251, 165, 48]], [1, [210, 51, 11]]],
  rgb(t) {
    if (!isFinite(t)) return [200, 200, 200];
    t = Math.max(0, Math.min(1, t));
    const s = this.stops;
    for (let i = 1; i < s.length; i++) {
      if (t <= s[i][0]) {
        const a = s[i - 1], b = s[i], f = (t - a[0]) / (b[0] - a[0]);
        return [0, 1, 2].map((k) => Math.round(a[1][k] + f * (b[1][k] - a[1][k])));
      }
    }
    return s[s.length - 1][1];
  },
};

function fmt(v) {
  if (v === null || v === undefined || !isFinite(v)) return String(v);
  const a = Math.abs(v);
  if (a !== 0 && (a < 1e-3 || a >= 1e5)) return v.toExponential(3);
  return (+v.toPrecision(5)).toString();
}

class FieldView {
  constructor(host) {
    this.host = host;
    this.canvas = document.createElement('canvas');
    host.innerHTML = '';
    host.appendChild(this.canvas);
    this.overlay = document.createElement('div');
    this.overlay.className = 'overlay';
    host.appendChild(this.overlay);
    this.yaw = -0.6; this.pitch = 0.45; this.zoom = 1; this.pan = [0, 0];
    this.mesh = null; this.values = null; this.opts = {};
    let drag = null;
    this.canvas.addEventListener('mousedown', (e) => { drag = [e.clientX, e.clientY, e.shiftKey]; });
    window.addEventListener('mouseup', () => { drag = null; });
    window.addEventListener('mousemove', (e) => {
      if (!drag || !this.mesh) return;
      const dx = e.clientX - drag[0], dy = e.clientY - drag[1];
      drag[0] = e.clientX; drag[1] = e.clientY;
      if (this.mesh.dim === 3 && !drag[2]) { this.yaw += dx * 0.01; this.pitch = Math.max(-1.5, Math.min(1.5, this.pitch + dy * 0.01)); }
      else { this.pan[0] += dx; this.pan[1] += dy; }
      this.draw();
    });
    this.canvas.addEventListener('wheel', (e) => { e.preventDefault(); this.zoom *= e.deltaY < 0 ? 1.1 : 1 / 1.1; this.draw(); }, { passive: false });
    new ResizeObserver(() => this.draw()).observe(host);
  }

  set(mesh, values, opts) {
    const meshChanged = mesh !== this.mesh;
    this.stopPlay(); this.cmp = null;
    this.mesh = mesh; this.values = values; this.opts = opts || {};
    if (meshChanged) { this.zoom = 1; this.pan = [0, 0]; }
    this.draw();
  }

  resetView() { this.zoom = 1; this.pan = [0, 0]; this.yaw = -0.6; this.pitch = 0.45; this.draw(); }

  stopPlay() { if (this.timer) { clearInterval(this.timer); this.timer = null; } }

  // 1D comparison of one test run: full model (solid) and ROM (dashed) over the error |FOM - ROM| (own scale),
  // looping over the given time steps (a stationary run is a single frame).
  compare1d(mesh, data) {
    this.stopPlay();
    const meshChanged = mesh !== this.mesh;
    this.mesh = mesh; this.values = null; this.opts = { caption: data.caption }; this.cmp = data; this.cmpK = 0;
    if (meshChanged) { this.zoom = 1; this.pan = [0, 0]; }
    let lo = Infinity, hi = -Infinity, emax = 0;
    for (const set of [data.fom, data.rom]) for (const f of set) for (const v of f) { if (v < lo) lo = v; if (v > hi) hi = v; }
    for (const f of data.err) for (const v of f) if (v > emax) emax = v;
    Object.assign(data, { lo, hi, emax });
    const n = data.fom.length;
    if (n > 1) {
      let hold = 0;
      this.timer = setInterval(() => {
        if (!document.body.contains(this.canvas)) { this.stopPlay(); return; }
        if (this.cmpK === n - 1 && hold++ < 14) return;      // rest on the last step, then loop
        hold = 0; this.cmpK = (this.cmpK + 1) % n; this.draw();
      }, 85);
    }
    this.draw();
  }

  drawCompare1d(g, W, H) {
    const d = this.cmp, k = Math.min(this.cmpK, d.fom.length - 1);
    const P = this.mesh.points, idx = P.map((p, i) => i).sort((a, b) => P[a][0] - P[b][0]);
    const xmin = P[idx[0]][0], xmax = P[idx[idx.length - 1]][0];
    const pad = { l: 64, r: 20, t: 30 };
    const X = (x) => pad.l + (x - xmin) / ((xmax - xmin) || 1) * (W - pad.l - pad.r);
    const split = Math.round(H * 0.68);
    const span = (d.hi - d.lo) || 1;
    const Y = (v) => split - 14 - (v - d.lo) / span * (split - 14 - pad.t);
    const Ye = (v) => H - 30 - v / (d.emax || 1) * (H - 30 - split - 18);
    const path = (vals, Yf) => { g.beginPath(); idx.forEach((i, j) => { if (j === 0) g.moveTo(X(P[i][0]), Yf(vals[i])); else g.lineTo(X(P[i][0]), Yf(vals[i])); }); };
    g.strokeStyle = '#d5dbe1'; g.lineWidth = 1;
    g.strokeRect(pad.l, pad.t, W - pad.l - pad.r, split - 14 - pad.t);
    g.strokeRect(pad.l, split + 18, W - pad.l - pad.r, H - 30 - split - 18);
    g.strokeStyle = '#1f5fa8'; g.lineWidth = 2.6; path(d.fom[k], Y); g.stroke();
    g.strokeStyle = '#d0342c'; g.lineWidth = 2; g.setLineDash([8, 6]); path(d.rom[k], Y); g.stroke(); g.setLineDash([]);
    g.fillStyle = 'rgba(178,106,0,0.25)'; g.strokeStyle = '#b26a00'; g.lineWidth = 1.4;
    path(d.err[k], Ye); g.stroke();
    g.lineTo(X(xmax), Ye(0)); g.lineTo(X(xmin), Ye(0)); g.closePath(); g.fill();
    g.font = '12px Segoe UI, sans-serif'; g.fillStyle = '#1f2328';
    g.fillStyle = '#1f5fa8'; g.fillRect(pad.l + 10, pad.t + 12, 22, 3);
    g.fillStyle = '#1f2328'; g.fillText('Full model', pad.l + 38, pad.t + 17);
    g.strokeStyle = '#d0342c'; g.lineWidth = 2; g.setLineDash([6, 4]); g.beginPath(); g.moveTo(pad.l + 120, pad.t + 13); g.lineTo(pad.l + 142, pad.t + 13); g.stroke(); g.setLineDash([]);
    g.fillText(d.model, pad.l + 148, pad.t + 17);
    const stepTxt = d.nTime > 1 ? 'time step ' + d.steps[k] + ' / ' + (d.nTime - 1) : '';
    if (stepTxt) g.fillText(stepTxt, W - pad.r - g.measureText(stepTxt).width - 8, pad.t + 17);
    g.fillStyle = '#5f6b78'; g.font = '11px Segoe UI, sans-serif';
    g.fillText(fmt(d.hi), 4, pad.t + 8); g.fillText(fmt(d.lo), 4, split - 14);
    g.fillText('|FOM − ROM|', pad.l + 8, split + 32);
    g.fillText(fmt(d.emax), 4, split + 26); g.fillText('0', 4, H - 30);
    g.fillText(fmt(xmin), pad.l, H - 14); g.fillText(fmt(xmax), W - pad.r - 40, H - 14);
  }

  draw() {
    const c = this.canvas, host = this.host;
    const pageZoom = parseFloat(getComputedStyle(document.documentElement).zoom) || 1;   // Studio's text size
    const dpr = (window.devicePixelRatio || 1) * pageZoom;
    const W = host.clientWidth, H = host.clientHeight;
    if (!W || !H) return;
    c.width = Math.round(W * dpr); c.height = Math.round(H * dpr);
    c.style.width = '100%'; c.style.height = '100%'; c.style.display = 'block';   // fill the host, never size it
    const g = c.getContext('2d');
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.fillStyle = '#ffffff'; g.fillRect(0, 0, W, H);
    const m = this.mesh;
    this.overlay.textContent = this.opts.caption || '';
    if (!m) return;
    if (m.dim === 1 && this.cmp) return this.drawCompare1d(g, W, H);
    const vals = this.values;
    let lo = this.opts.min, hi = this.opts.max;
    if (vals && (lo === undefined || hi === undefined)) {
      lo = Infinity; hi = -Infinity;
      for (const v of vals) { if (v < lo) lo = v; if (v > hi) hi = v; }
    }
    const span = hi - lo || 1;
    const cbW = vals ? 96 : 0;
    if (m.dim === 1) return this.draw1d(g, W, H, vals, lo, hi);
    const P = m.points;
    // projection
    let proj;
    if (m.dim === 2) proj = P.map((p) => [p[0], p[1], 0]);
    else {
      const cx = (m.bbox[0][0] + m.bbox[0][1]) / 2, cy = (m.bbox[1][0] + m.bbox[1][1]) / 2, cz = (m.bbox[2][0] + m.bbox[2][1]) / 2;
      const cyw = Math.cos(this.yaw), syw = Math.sin(this.yaw), cp = Math.cos(this.pitch), sp = Math.sin(this.pitch);
      proj = P.map((p) => {
        const x = p[0] - cx, y = p[1] - cy, z = p[2] - cz;
        const x1 = cyw * x + syw * y, y1 = -syw * x + cyw * y;
        return [x1, cp * z - sp * y1, sp * z + cp * y1];
      });
    }
    let xmin = Infinity, xmax = -Infinity, ymin = Infinity, ymax = -Infinity;
    for (const p of proj) { if (p[0] < xmin) xmin = p[0]; if (p[0] > xmax) xmax = p[0]; if (p[1] < ymin) ymin = p[1]; if (p[1] > ymax) ymax = p[1]; }
    const pad = 24, aw = W - 2 * pad - cbW, ah = H - 2 * pad;
    const s = Math.min(aw / ((xmax - xmin) || 1), ah / ((ymax - ymin) || 1)) * this.zoom;
    const ox = pad + aw / 2 - s * (xmin + xmax) / 2 + this.pan[0], oy = pad + ah / 2 + s * (ymin + ymax) / 2 + this.pan[1];
    const X = (p) => ox + s * p[0], Y = (p) => oy - s * p[1];
    const polys = m.faces && m.faces.length ? m.faces : m.tris;     // true faces: quads stay quads
    let order = null;
    if (m.dim === 3) {
      order = polys.map((f, i) => { let z = 0; for (const v of f) z += proj[v][2]; return [i, z / f.length]; });
      order.sort((a, b) => a[1] - b[1]);
    }
    const nP = polys.length;
    const showEdges = this.opts.edges !== undefined ? this.opts.edges : !vals;
    const px = nP > 0 ? (s * Math.sqrt(((xmax - xmin) * (ymax - ymin)) / nP)) : 10;   // typical face size in pixels
    const edgeAlpha = Math.max(0, Math.min(0.55, (px - 2) / 10));               // fade edges out when faces get tiny
    for (let k = 0; k < nP; k++) {
      const fi = order ? order[k][0] : k, f = polys[fi];
      let col, sum = 0, hot = 0;
      if (vals) for (const v of f) { sum += vals[v]; if (vals[v] >= 1) hot++; }
      const isHot = this.opts.activeElems && m.face_elements && m.face_elements.length === polys.length ? this.opts.activeElems.has(m.face_elements[fi]) : hot === f.length;
      if (vals && this.opts.binary) col = isHot ? [214, 63, 49] : (m.dim === 3 ? [214, 224, 236] : [238, 242, 246]);
      else if (vals) col = Colormap.rgb((sum / f.length - lo) / span);
      else col = m.dim === 3 ? [214, 224, 236] : [232, 239, 247];
      if (m.dim === 3) {
        const a = proj[f[0]], b = proj[f[1]], cc = proj[f[2]];
        const ux = b[0] - a[0], uy = b[1] - a[1], uz = b[2] - a[2], vx = cc[0] - a[0], vy = cc[1] - a[1], vz = cc[2] - a[2];
        const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
        const nn = Math.hypot(nx, ny, nz) || 1;
        const sh = 0.5 + 0.5 * Math.abs((0.25 * nx + 0.45 * ny + 0.85 * nz) / nn);
        col = col.map((q) => Math.round(q * sh));
      }
      g.beginPath();
      f.forEach((v, j) => { const q = proj[v]; if (j) g.lineTo(X(q), Y(q)); else g.moveTo(X(q), Y(q)); });
      g.closePath();
      const cs = `rgb(${col[0]},${col[1]},${col[2]})`;
      g.fillStyle = cs; g.fill();
      if (showEdges && edgeAlpha > 0.02) { g.strokeStyle = vals ? `rgba(25,35,50,${edgeAlpha * 0.6})` : `rgba(60,75,95,${edgeAlpha + 0.25})`; g.lineWidth = 0.6; g.stroke(); }
      else { g.strokeStyle = cs; g.lineWidth = 0.6; g.stroke(); }
    }
    if (this.opts.highlight) {
      g.fillStyle = '#d0342c';
      for (const i of this.opts.highlight) { const p = proj[i]; g.fillRect(X(p) - 1.5, Y(p) - 1.5, 3, 3); }
    }
    if (vals && !this.opts.binary) this.colorbar(g, W, H, lo, hi);
  }

  draw1d(g, W, H, vals, lo, hi) {
    const P = this.mesh.points.map((p) => p[0]);
    const pad = { l: 64, r: 20, t: 20, b: 36 };
    let xmin = Infinity, xmax = -Infinity;
    for (const x of P) { if (x < xmin) xmin = x; if (x > xmax) xmax = x; }      // no spread: large meshes overflow the call stack
    const X = (x) => pad.l + (x - xmin) / ((xmax - xmin) || 1) * (W - pad.l - pad.r);
    g.strokeStyle = '#9aa4ae'; g.lineWidth = 1;
    g.strokeRect(pad.l, pad.t, W - pad.l - pad.r, H - pad.t - pad.b);
    g.fillStyle = '#5f6b78'; g.font = '11px Segoe UI, sans-serif';
    g.fillText(fmt(xmin), pad.l, H - pad.b + 14); g.fillText(fmt(xmax), W - pad.r - 40, H - pad.b + 14);
    if (vals && this.opts.binary && this.opts.activeList && this.mesh.cells) return this.stems1d(g, W, H, pad, X);
    if (!vals) {
      const y = (H - pad.b + pad.t) / 2;
      g.strokeStyle = '#1f5fa8'; g.beginPath(); g.moveTo(X(xmin), y); g.lineTo(X(xmax), y); g.stroke();
      const step = Math.max(1, Math.floor(P.length / 400));
      g.fillStyle = '#1f5fa8';
      for (let i = 0; i < P.length; i += step) g.fillRect(X(P[i]) - 0.5, y - 4, 1, 8);
      return;
    }
    const span = (hi - lo) || 1;
    const Y = (v) => H - pad.b - (v - lo) / span * (H - pad.t - pad.b);
    g.fillText(fmt(hi), 4, pad.t + 8); g.fillText(fmt(lo), 4, H - pad.b);
    const idx = P.map((x, i) => i).sort((a, b) => P[a] - P[b]);
    g.strokeStyle = '#1f5fa8'; g.lineWidth = 1.5; g.beginPath();
    idx.forEach((i, k) => { if (k === 0) g.moveTo(X(P[i]), Y(vals[i])); else g.lineTo(X(P[i]), Y(vals[i])); });
    g.stroke();
    if (this.opts.ref) {
      g.strokeStyle = '#d0342c'; g.setLineDash([5, 4]); g.beginPath();
      idx.forEach((i, k) => { const v = this.opts.ref[i]; if (k === 0) g.moveTo(X(P[i]), Y(v)); else g.lineTo(X(P[i]), Y(v)); });
      g.stroke(); g.setLineDash([]);
    }
  }

  // Hyper-reduction samples on a 1D mesh: one stem per sampled element at its midpoint. With weights that differ
  // (ECSW, ECM: summed over the element's quadrature points) the stem height is the weight; with equal weights
  // (GNAT's sampled rows) the stems rise to a snapshot of the solution, drawn underneath.
  stems1d(g, W, H, pad, X) {
    const P = this.mesh.points, C = this.mesh.cells, act = this.opts.activeList, w = this.opts.activeWeights;
    const u = this.opts.activeField;
    const base = H - pad.b - 10, top = pad.t + 22;
    const weighted = w && w.length === act.length && w.some((v) => v !== w[0]);
    let wmax = 0; if (weighted) for (const v of w) wmax = Math.max(wmax, Math.abs(v));
    let ulo = Infinity, uhi = -Infinity; if (u) for (const v of u) { if (v < ulo) ulo = v; if (v > uhi) uhi = v; }
    const onField = !weighted && u && uhi > ulo;
    const Yu = (v) => base - (v - ulo) / (uhi - ulo) * (base - top);
    const mid = (e) => { const c = C[e]; let x = 0, v = 0; for (const i of c) { x += P[i][0]; if (u) v += u[i]; } return [x / c.length, v / c.length]; };
    g.strokeStyle = '#9aa4ae'; g.lineWidth = 1.2;
    g.beginPath(); g.moveTo(pad.l, base); g.lineTo(W - pad.r, base); g.stroke();
    if (onField) {
      const idx = P.map((p, i) => i).sort((a, b) => P[a][0] - P[b][0]);
      g.strokeStyle = '#8fb3dc'; g.lineWidth = 2; g.beginPath();
      idx.forEach((i, k) => { if (k === 0) g.moveTo(X(P[i][0]), Yu(u[i])); else g.lineTo(X(P[i][0]), Yu(u[i])); });
      g.stroke();
    }
    act.forEach((e, k) => {
      const [x, v] = mid(e);
      const y = weighted ? base - Math.abs(w[k]) / (wmax || 1) * (base - top) : onField ? Yu(v) : base - 0.6 * (base - top);
      g.strokeStyle = 'rgba(208,52,44,0.75)'; g.lineWidth = 1.3; g.beginPath(); g.moveTo(X(x), base); g.lineTo(X(x), y); g.stroke();
      g.fillStyle = '#d0342c'; g.beginPath(); g.arc(X(x), y, 3.2, 0, 2 * Math.PI); g.fill();
    });
    g.fillStyle = '#5f6b78'; g.font = '11px Segoe UI, sans-serif';
    g.fillText(weighted ? 'stems: element weights (scaled to the largest)'
      : onField ? 'stems: ' + act.length + ' sampled elements, on a full-model snapshot (blue)' : 'stems: sampled elements', pad.l + 6, pad.t + 12);
  }

  colorbar(g, W, H, lo, hi) {
    const x = W - 86, y0 = 30, h = Math.min(260, H - 60);
    for (let i = 0; i < h; i++) {
      const c = Colormap.rgb(1 - i / h);
      g.fillStyle = `rgb(${c[0]},${c[1]},${c[2]})`; g.fillRect(x, y0 + i, 14, 1);
    }
    g.strokeStyle = '#7b8794'; g.strokeRect(x, y0, 14, h);
    g.fillStyle = '#1d2733'; g.font = '11px Segoe UI, sans-serif';
    for (let k = 0; k <= 4; k++) {
      const v = hi - (hi - lo) * k / 4;
      g.fillText(fmt(v), x + 18, y0 + h * k / 4 + 4);
    }
    if (this.opts.unit) g.fillText(this.opts.unit, x - 4, y0 - 10);
  }

  png(name) { download(this.canvas.toDataURL('image/png'), (name || 'field') + '.png'); }
}

function download(href, name) {
  const a = document.createElement('a'); a.href = href; a.download = name; document.body.appendChild(a); a.click(); a.remove();
}

/* ------------------------------------------------------------- SVG charts */
const SERIES_COLORS = ['#1f5fa8', '#d0342c', '#2e7d32', '#b26a00', '#6a3d9a', '#00838f', '#7b8794'];

function niceTicks(lo, hi, n) {
  const span = hi - lo || 1, step0 = span / n, mag = Math.pow(10, Math.floor(Math.log10(step0)));
  const step = [1, 2, 5, 10].map((k) => k * mag).find((s) => span / s <= n) || 10 * mag;
  const out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-9; v += step) out.push(+v.toPrecision(12));
  return out;
}

const Chart = {
  /* spec: {title, xlabel, ylabel, logy, series:[{name, x, y, color, dash, marker, kind:'line'|'scatter'|'bar'}], hlines:[{y, label}], width, height} */
  render(host, spec) {
    const box = document.createElement('div'); box.className = 'chart';
    const head = document.createElement('div'); head.className = 'ctitle';
    head.innerHTML = `<span>${spec.title || ''}</span><span class="spacer"></span>`;
    for (const [lab, fn] of [['SVG', () => this.exportSVG(svg, spec)], ['PNG', () => this.exportPNG(svg, spec)], ['CSV', () => this.exportCSV(spec)]]) {
      const b = document.createElement('button'); b.className = 'btn small'; b.textContent = lab; b.title = 'Export ' + lab; b.onclick = fn; head.appendChild(b);
    }
    box.appendChild(head);
    const W = spec.width || Math.max(360, (host.clientWidth || 600) - 24), H = spec.height || 260;
    const svg = this.svg(spec, W, H);
    box.appendChild(svg);
    host.appendChild(box);
    return box;
  },

  svg(spec, W, H) {
    const NS = 'http://www.w3.org/2000/svg';
    const el = (tag, attrs, text) => { const e = document.createElementNS(NS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); if (text !== undefined) e.textContent = text; return e; };
    const svg = el('svg', { width: W, height: H, viewBox: `0 0 ${W} ${H}`, 'font-family': 'Segoe UI, sans-serif', 'font-size': 11 });
    svg.appendChild(el('rect', { x: 0, y: 0, width: W, height: H, fill: '#fff' }));
    const pad = { l: 66, r: 14, t: 12, b: 40 };
    const tf = (v) => (spec.logy ? Math.log10(Math.max(v, 1e-300)) : v);
    let xs = [], ys = [];
    for (const s of spec.series) { s.x.forEach((v) => xs.push(+v)); s.y.forEach((v) => { if (isFinite(v) && (!spec.logy || v > 0)) ys.push(tf(+v)); }); }
    for (const h of spec.hlines || []) ys.push(tf(h.y));
    if (!xs.length) xs = [0, 1];
    if (!ys.length) ys = [0, 1];
    let x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
    if (spec.series.some((s) => s.kind === 'bar')) { x0 -= 0.5; x1 += 0.5; if (!spec.logy) y0 = Math.min(0, y0); }
    if (x0 === x1) { x0 -= 1; x1 += 1; }
    if (y0 === y1) { y0 -= 1; y1 += 1; }
    const yp = (y1 - y0) * 0.06; y0 -= spec.logy ? 0.2 : yp; y1 += spec.logy ? 0.2 : yp;
    const X = (v) => pad.l + (v - x0) / (x1 - x0) * (W - pad.l - pad.r);
    const Y = (v) => H - pad.b - (tf(v) - y0) / (y1 - y0) * (H - pad.t - pad.b);
    const Yt = (t) => H - pad.b - (t - y0) / (y1 - y0) * (H - pad.t - pad.b);
    svg.appendChild(el('rect', { x: pad.l, y: pad.t, width: W - pad.l - pad.r, height: H - pad.t - pad.b, fill: 'none', stroke: '#c9d1d9' }));
    const yt = spec.logy ? niceTicks(Math.ceil(y0), Math.floor(y1), 6).filter((t) => Number.isInteger(t)) : niceTicks(y0, y1, 5);
    for (const t of yt) {
      const yy = Yt(t);
      svg.appendChild(el('line', { x1: pad.l, x2: W - pad.r, y1: yy, y2: yy, stroke: '#eef1f4' }));
      svg.appendChild(el('text', { x: pad.l - 5, y: yy + 3.5, 'text-anchor': 'end', fill: '#5f6b78' }, spec.logy ? '1e' + t : fmt(t)));
    }
    for (const t of niceTicks(x0, x1, 7)) {
      const xx = X(t);
      svg.appendChild(el('line', { x1: xx, x2: xx, y1: H - pad.b, y2: H - pad.b + 4, stroke: '#9aa4ae' }));
      svg.appendChild(el('text', { x: xx, y: H - pad.b + 15, 'text-anchor': 'middle', fill: '#5f6b78' }, fmt(t)));
    }
    svg.appendChild(el('text', { x: (pad.l + W - pad.r) / 2, y: H - 6, 'text-anchor': 'middle', fill: '#1d2733' }, spec.xlabel || ''));
    const yl = el('text', { x: 12, y: (pad.t + H - pad.b) / 2, 'text-anchor': 'middle', fill: '#1d2733', transform: `rotate(-90 12 ${(pad.t + H - pad.b) / 2})` }, spec.ylabel || '');
    svg.appendChild(yl);
    for (const h of spec.hlines || []) {
      const yy = Y(h.y);
      svg.appendChild(el('line', { x1: pad.l, x2: W - pad.r, y1: yy, y2: yy, stroke: '#b26a00', 'stroke-dasharray': '5 4' }));
      svg.appendChild(el('text', { x: W - pad.r - 4, y: yy - 4, 'text-anchor': 'end', fill: '#b26a00' }, h.label || ''));
    }
    spec.series.forEach((s, si) => {
      const col = s.color || SERIES_COLORS[si % SERIES_COLORS.length];
      const pts = s.x.map((xv, i) => [xv, s.y[i]]).filter((p) => isFinite(p[1]) && (!spec.logy || p[1] > 0));
      if (s.kind === 'bar') {
        const nb = spec.series.filter((q) => q.kind === 'bar').length, bi = spec.series.filter((q) => q.kind === 'bar').indexOf(s);
        const bw = Math.max(1, (X(1) - X(0)) * 0.8 / nb);
        const base = spec.logy ? Y(Math.pow(10, y0)) : Y(0);
        for (const p of pts) { const yy = Y(p[1]); svg.appendChild(el('rect', { x: X(p[0]) - bw * nb / 2 + bi * bw, y: Math.min(yy, base), width: bw, height: Math.abs(base - yy), fill: col })); }
      } else {
        if (s.kind !== 'scatter' && pts.length > 1) {
          svg.appendChild(el('polyline', { points: pts.map((p) => X(p[0]).toFixed(1) + ',' + Y(p[1]).toFixed(1)).join(' '), fill: 'none', stroke: col, 'stroke-width': 1.6, 'stroke-dasharray': s.dash || '' }));
        }
        if (s.kind === 'scatter' || s.marker) for (const p of pts) svg.appendChild(el('circle', { cx: X(p[0]), cy: Y(p[1]), r: s.r || 3, fill: s.hollow ? '#fff' : col, stroke: col }));
      }
    });
    if (spec.series.length > 1 || spec.legend) {
      let lx = pad.l + 8;
      spec.series.forEach((s, si) => {
        const col = s.color || SERIES_COLORS[si % SERIES_COLORS.length];
        svg.appendChild(el('rect', { x: lx, y: pad.t + 6, width: 10, height: 10, fill: col }));
        const t = el('text', { x: lx + 14, y: pad.t + 15, fill: '#1d2733' }, s.name || '');
        svg.appendChild(t);
        lx += 24 + 6.5 * (s.name || '').length;
      });
    }
    return svg;
  },

  exportSVG(svg, spec) {
    const blob = new Blob([new XMLSerializer().serializeToString(svg)], { type: 'image/svg+xml' });
    download(URL.createObjectURL(blob), (spec.file || 'chart') + '.svg');
  },
  exportPNG(svg, spec) {
    const img = new Image(), W = +svg.getAttribute('width'), H = +svg.getAttribute('height');
    img.onload = () => {
      const c = document.createElement('canvas'); c.width = W * 2; c.height = H * 2;
      const g = c.getContext('2d'); g.scale(2, 2); g.drawImage(img, 0, 0);
      download(c.toDataURL('image/png'), (spec.file || 'chart') + '.png');
    };
    img.src = 'data:image/svg+xml;charset=utf-8,' + encodeURIComponent(new XMLSerializer().serializeToString(svg));
  },
  exportCSV(spec) {
    const rows = [];
    for (const s of spec.series) { rows.push(`# ${s.name || 'series'}`); rows.push(`${spec.xlabel || 'x'},${spec.ylabel || 'y'}`); s.x.forEach((x, i) => rows.push(`${x},${s.y[i]}`)); }
    download(URL.createObjectURL(new Blob([rows.join('\n')], { type: 'text/csv' })), (spec.file || 'chart') + '.csv');
  },
};

window.FieldView = FieldView;
window.Chart = Chart;
window.fmt = fmt;
window.download = download;
