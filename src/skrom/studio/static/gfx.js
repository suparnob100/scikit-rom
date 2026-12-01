/* Real graphics for the workbench: draws the scikit-fem mesh of the study and its fields
   (snapshots, POD modes, ROM, |FOM - ROM|, online query, hyper-reduction elements) with FieldView.
   The component writes what to show into data-key on #gfx-real; this module fetches and draws. */
'use strict';

window.GFX = {
  view: null, key: '', meshKey: '', mesh: null, busy: false, pending: null,

  async sync() {
    const host = document.getElementById('gfx-real');
    if (!host) return;
    const key = host.getAttribute('data-key') || '';
    if (!key || key === this.key) return;
    if (this.busy) { this.pending = key; return; }
    this.busy = true;
    this.key = key;
    try { await this.draw(host, JSON.parse(key)); } catch (e) { console.error(e); this.notice(host, 'This view could not be drawn: ' + (e && e.message ? e.message : e)); }
    this.busy = false;
    if (this.pending && this.pending !== this.key) { this.pending = null; this.sync(); }
  },

  async draw(host, g) {
    this.lastG = g;
    const caps = window.GFXCAPS || {};
    const url = '/api/study/' + g.study + '/view?v=' + encodeURIComponent(JSON.stringify(g));
    let why = caps.pyvista === false ? 'PyVista is not installed (missing ' + caps.missing.join(', ') + '). Basic canvas view shown; for the full 3D renderer run: ' + caps.install : '';
    if (g.dim >= 2 && !why) {            // PyVista / VTK scene rendered by the server (render.py)
      this.view = null;
      host.innerHTML = '';
      const wait = document.createElement('div');
      wait.textContent = 'Rendering with PyVista...';
      wait.style.cssText = 'position:absolute;left:12px;top:10px;font:12px Segoe UI;color:#5f6872';
      host.appendChild(wait);
      const r = await fetch(url).catch((e) => ({ ok: false, json: async () => ({ error: e.message }) }));
      if (!r.ok) { const j = await r.json().catch(() => ({})); why = (j.error || 'the PyVista view could not be rendered') + '. Basic canvas view shown.'; }
    }
    if (g.dim >= 2 && !why) {
      host.innerHTML = '';
      const note = document.createElement('div');
      note.textContent = 'Rendering with PyVista...';
      note.style.cssText = 'position:absolute;left:12px;top:10px;font:12px Segoe UI;color:#5f6872';
      const fr = document.createElement('iframe');
      fr.style.cssText = 'position:absolute;inset:0;width:100%;height:100%;border:0;background:#fff';
      const vq = encodeURIComponent(JSON.stringify(g));
      fr.onload = async () => {
        note.remove();
        const meta = await (await fetch('/api/study/' + g.study + '/viewmeta?v=' + vq)).json();
        if (meta && (meta.title || meta.scalar)) host.appendChild(this.overlay(meta));
      };
      fr.src = url;          // rendered and cached by the fetch above
      host.appendChild(fr); host.appendChild(note);
      this.frame = fr;
      return;
    }
    if (!this.view || !host.contains(this.view.canvas)) { host.innerHTML = ''; this.view = new FieldView(host); }
    this.notice(host, why);
    const mk = g.study + '|' + g.meshStamp;
    if (mk !== this.meshKey) {
      this.mesh = await (await fetch('/api/study/' + g.study + '/mesh')).json();
      this.meshKey = mk;
    }
    const m = this.mesh;
    if (!m) { this.view.set(null, null, { caption: 'Build the mesh (load_domain) to see it here.' }); return; }
    const info = m.mesh_class + ': ' + m.n_elements.toLocaleString() + ' elements, ' + m.n_vertices.toLocaleString() + ' vertices';
    if (g.kind === 'mesh') { this.view.set(m, null, { caption: info, edges: true }); return; }
    if (g.kind === 'side' && m.dim === 1 && g.source !== 'query') {   // 1D: full model and ROM overlaid, error below, played over time
      const get = async (kind) => {
        const s = new URLSearchParams({ method: g.method || '', kind, sample: g.sample || 0, frames: 60, npts: m.points.length });
        return (await fetch('/api/study/' + g.study + '/field?' + s)).json();
      };
      const [F, R, E] = await Promise.all([get('fomtest'), get(g.method ? 'hyper' : 'rom'), get(g.method ? 'herr' : 'err')]);
      const bad = [F, R, E].find((x) => x.error);
      if (bad) { this.view.set(m, null, { caption: bad.error, edges: true }); return; }
      const fr = (x) => x.frames || [x.value];
      this.view.compare1d(m, { fom: fr(F), rom: fr(R), err: fr(E), steps: F.time_indices || [0], nTime: F.n_time || 1,
        model: g.method ? g.method.toUpperCase() : 'Galerkin ROM', caption: g.caption || '' });
      return;
    }
    const fieldKind = g.kind === 'side' ? (g.method ? 'herr' : 'err') : g.kind;
    const q = new URLSearchParams({ method: g.method || '', kind: fieldKind, sample: g.sample || 0, time: g.time === undefined ? 'last' : g.time, comp: g.comp === undefined ? 'mag' : g.comp, npts: m.points.length, source: g.source || '' });
    const f = await (await fetch('/api/study/' + g.study + '/field?' + q)).json();
    if (f.error) { this.view.set(m, null, { caption: f.error, edges: true }); return; }
    const opts = { caption: (g.caption || '') + (g.kind === 'active' ? f.method.toUpperCase() + ': ' + f.n_active + ' of ' + m.n_elements + ' elements carry weights (vertices shown in red)' : ''),
      edges: g.kind === 'active' || m.n_elements < 4000, min: f.min, max: f.max };
    if (g.kind === 'active') {
      opts.binary = true; opts.activeElems = new Set(f.elements || []); opts.activeList = f.elements || []; opts.activeWeights = f.weights || null;
      if (m.dim === 1) {     // 1D stems: a snapshot underneath, so the samples show where the solution varies
        try {
          const s = new URLSearchParams({ kind: 'fom', sample: 0, time: 'last', comp: 'mag', npts: m.points.length });
          const u = await (await fetch('/api/study/' + g.study + '/field?' + s)).json();
          if (!u.error && u.value && u.value.length === m.points.length) opts.activeField = u.value;
        } catch (e) { /* stems without the snapshot */ }
      }
    }
    this.view.set(m, f.value, opts);
  },

  reset() {            // back to the default camera
    const host = document.getElementById('gfx-real');
    if (this.frame && host && host.contains(this.frame)) { const s = this.frame.src; this.frame.src = s; }
    else if (this.view) this.view.resetView();
  },

  notice(host, text) {
    let n = host.querySelector('.gfx-notice');
    if (!text) { if (n) n.remove(); return; }
    if (!n) { n = document.createElement('div'); n.className = 'gfx-notice'; n.setAttribute('role', 'status');
      n.style.cssText = 'position:absolute;right:8px;top:8px;max-width:60%;z-index:2;background:#fff8e1;color:#7a5200;border:1px solid #f0d58c;border-radius:6px;padding:5px 8px;font:12px/1.4 Segoe UI,sans-serif';
      host.appendChild(n); }
    n.textContent = text;
  },

  overlay(meta) {
    const box = document.createElement('div');
    box.style.cssText = 'position:absolute;inset:0;pointer-events:none;font:12px Segoe UI,sans-serif;color:#1f2328';
    if (meta.title) { const t = document.createElement('div'); t.textContent = meta.title; t.style.cssText = 'position:absolute;left:12px;top:8px;background:rgba(255,255,255,.8);padding:2px 6px;border-radius:4px'; box.appendChild(t); }
    if (meta.scalar && meta.clim) {
      const stops = meta.cmap === 'RdBu_r' ? ['#2166ac', '#92c5de', '#f7f7f7', '#f4a582', '#b2182b'] : ['#30123b', '#4662d7', '#36aaf9', '#1ae4b6', '#72fe5e', '#c7ef34', '#faba39', '#f66b19', '#ca2a04', '#7a0403'];
      const bar = document.createElement('div');
      bar.style.cssText = 'position:absolute;left:12px;bottom:10px;width:320px;background:rgba(255,255,255,.88);padding:6px 8px;border-radius:6px;box-shadow:0 0 0 1px #e3e7eb';
      const name = document.createElement('div'); name.textContent = meta.scalar; name.style.cssText = 'font-weight:600;font-size:11.5px;margin-bottom:3px';
      const grad = document.createElement('div'); grad.style.cssText = 'height:12px;border:1px solid #9aa4ae;background:linear-gradient(to right,' + stops.join(',') + ')';
      const lab = document.createElement('div'); lab.style.cssText = 'display:flex;justify-content:space-between;font:10.5px Consolas,monospace;margin-top:2px';
      const [a, b] = meta.clim; for (let k = 0; k <= 4; k++) { const s = document.createElement('span'); const v = a + (b - a) * k / 4; s.textContent = Math.abs(v) >= 1e4 || (Math.abs(v) < 1e-2 && v !== 0) ? v.toExponential(2) : (+v.toPrecision(3)).toString(); lab.appendChild(s); }
      bar.appendChild(name); bar.appendChild(grad); bar.appendChild(lab);
      box.appendChild(bar);
    }
    return box;
  },

  async png(name) {
    if (this.view) { this.view.png(name || 'graphics'); return (name || 'graphics') + '.png'; }
    if (this.frame && this.lastG) {        // PyVista view: the server renders the same scene off screen
      const r = await fetch('/api/study/' + this.lastG.study + '/viewpng?v=' + encodeURIComponent(JSON.stringify(this.lastG)));
      if (!r.ok) { const j = await r.json().catch(() => ({})); throw new Error(j.error || 'screenshot failed'); }
      window.STUDIO_UI.save(await r.blob(), (name || 'graphics') + '.png');
      return (name || 'graphics') + '.png';
    }
    throw new Error('nothing is rendered yet');
  },
};
