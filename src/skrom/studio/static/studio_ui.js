/* scikit-rom studio: the study picker (New / Open / welcome) and the chart exporter.

   STUDIO_UI.picker(mode)  mode 'new' | 'open' | 'welcome'. 'welcome' is the screen of an empty
                           workspace: it cannot be dismissed until a study exists.
   STUDIO_UI.exportChart(svg, name, fmt) -> Promise<filename>: downloads the chart as SVG or PNG and
                           resolves only after the file has been handed to the browser.
*/
window.STUDIO_UI = (function () {
  const css = `
  .sp-back { position: fixed; inset: 0; background: rgba(20, 28, 36, .42); display: flex; align-items: flex-start; justify-content: center; z-index: 1000; overflow: auto; padding: 48px 16px }
  .sp-dlg { background: #fff; border-radius: 10px; box-shadow: 0 12px 40px rgba(0,0,0,.22); width: min(860px, 100%); padding: 22px 24px; font: 14px/1.45 'Segoe UI', system-ui, sans-serif; color: #1f2328 }
  .sp-dlg h2 { font-size: 20px; margin: 0 0 4px } .sp-dlg h3 { font-size: 14px; margin: 18px 0 8px }
  .sp-sub { color: #5f6872; margin: 0 0 6px }
  .sp-tabs { display: flex; gap: 4px; border-bottom: 1px solid #d9dee4; margin: 14px 0 4px }
  .sp-tab { border: 0; background: none; padding: 7px 12px; font: inherit; color: #5f6872; cursor: pointer; border-bottom: 2px solid transparent }
  .sp-tab[aria-selected=true] { color: #1f5f8b; border-bottom-color: #1f5f8b; font-weight: 600 }
  .sp-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(240px, 1fr)); gap: 10px }
  .sp-card { text-align: left; border: 1px solid #d9dee4; border-radius: 8px; background: #fff; padding: 12px; cursor: pointer; font: inherit; color: inherit }
  .sp-card:hover { border-color: #8fb3cf } .sp-card[aria-pressed=true] { border-color: #1f5f8b; box-shadow: 0 0 0 2px #cfe0ee; background: #f5f9fc }
  .sp-card b { display: block; margin-bottom: 4px } .sp-card span { display: block; color: #5f6872; font-size: 12.5px }
  .sp-card code { font: 11.5px Consolas, monospace; color: #1f5f8b }
  .sp-row { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-top: 14px }
  .sp-row label { font-weight: 600 } .sp-row input { flex: 1 1 220px; padding: 7px 9px; border: 1px solid #b9c1ca; border-radius: 6px; font: 14px Consolas, monospace }
  .sp-err { color: #b42318; font-size: 12.5px; min-height: 18px; margin-top: 4px }
  .sp-btn { padding: 7px 16px; border-radius: 6px; border: 1px solid #b9c1ca; background: #fff; font: inherit; cursor: pointer }
  .sp-btn.pri { background: #1f5f8b; border-color: #1f5f8b; color: #fff; font-weight: 600 } .sp-btn:disabled { opacity: .55; cursor: default }
  .sp-list { border: 1px solid #d9dee4; border-radius: 8px; overflow: hidden }
  .sp-item { display: grid; grid-template-columns: minmax(0, 1.4fr) minmax(0, 1.6fr) auto; gap: 10px; align-items: center; width: 100%; text-align: left; border: 0; border-top: 1px solid #eef1f4; background: #fff; padding: 10px 12px; font: inherit; color: inherit; cursor: pointer }
  .sp-item:first-child { border-top: 0 } .sp-item:hover, .sp-item:focus { background: #f5f9fc; outline: none }
  .sp-item small { color: #5f6872 } .sp-stages { display: flex; gap: 4px; flex-wrap: wrap }
  .sp-st { font-size: 11.5px; padding: 1px 7px; border-radius: 10px; background: #eef1f4; color: #8b949e } .sp-st.on { background: #e8f5ec; color: #1a7f37 }
  .sp-filter { width: 100%; box-sizing: border-box; padding: 7px 9px; border: 1px solid #b9c1ca; border-radius: 6px; font: inherit; margin-bottom: 8px }
  .sp-foot { display: flex; justify-content: flex-end; gap: 8px; margin-top: 18px }
  .sp-empty { color: #5f6872; padding: 14px; text-align: center }`;
  let styled = false, open = null;
  const esc = (s) => String(s == null ? '' : s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

  function studies() {
    const P = window.PROBLEMS || {};
    return Object.keys(P).map((k) => {
      const S = (P[k] && P[k].stages) || {};
      const when = ['rom', 'hyper', 'basis', 'fom', 'mesh'].map((s) => S[s] && S[s].finished).filter(Boolean).sort().pop() || '';
      return { key: k, name: k.replace(/^problem_/, ''), desc: (P[k].description || P[k].problem_class || ''), cls: (P[k].mesh_class || '') + (P[k].element ? ', ' + P[k].element : ''),
        stages: [['mesh', 'mesh'], ['fom', 'snapshots'], ['basis', 'basis'], ['rom', 'ROM']].map((s) => ({ l: s[1], on: !!S[s[0]] })), when };
    }).sort((a, b) => (b.when || '').localeCompare(a.when || '') || a.name.localeCompare(b.name));
  }

  function close() { if (open) { open.remove(); open = null; } }

  function picker(mode, onOpen) {
    if (!styled) { const s = document.createElement('style'); s.textContent = css; document.head.appendChild(s); styled = true; }
    close();
    const T = window.STUDY_TEMPLATES || {}, keys = Object.keys(T), list = studies();
    const welcome = mode === 'welcome';
    const BLANK = keys.find((k) => T[k].blank);           // the blank study: not an example, offered next to the areas
    let tab = mode === 'open' ? 'open' : 'new', tpl = keys.find((k) => !T[k].blank), loc = '';
    const back = document.createElement('div');
    back.className = 'sp-back';
    back.innerHTML = `<div class="sp-dlg" role="dialog" aria-modal="true" aria-labelledby="sp-h"></div>`;
    const dlg = back.firstChild;
    document.body.appendChild(back);
    open = back;

    // examples by area: three boxes first, then the examples of the chosen area (the simple ones first)
    const AREAS = [['Thermal', 'Heat conduction and diffusion: stationary, transient, nonlinear, several materials.'],
      ['Solid', 'Elasticity, beams and bars, vibration and modes, buckling, hyperelasticity.'],
      ['Fluid', 'Flow: Stokes, viscous Burgers.'],
      ['Transport and reaction', 'Advection, diffusion and reaction of species, several materials.']];
    let area = null;
    const inArea = (a) => keys.filter((k) => !T[k].blank && (T[k].group || 'Other') === a)
      .sort((x, y) => !!T[x].example - !!T[y].example);
    const areas = () => AREAS.concat(keys.some((k) => !T[k].blank && !AREAS.some(([a]) => a === (T[k].group || 'Other'))) ? [['Other', 'Further examples.']] : []);
    if (!window.STUDY_EXAMPLES_LOADED) {
      window.STUDY_EXAMPLES_LOADED = fetch('/api/examples').then((r) => (r.ok ? r.json() : [])).then((list) => {
        for (const e of list) if (!T[e.key]) T[e.key] = Object.assign({ example: true }, e);
      }).catch(() => {});
    }
    window.STUDY_EXAMPLES_LOADED.then(() => {
      if (open !== back || tab !== 'new') return;
      const fresh = Object.keys(T).filter((k) => keys.indexOf(k) < 0);
      if (fresh.length) { keys.push(...fresh); draw(); }
    });
    const draw = () => {
      const exists =(n) => list.some((s) => s.name === n) || (window.STUDIO && window.STUDIO.studies && window.STUDIO.studies[n]);
      dlg.innerHTML = `
        <h2 id="sp-h">${welcome ? 'Welcome to scikit-rom studio' : tab === 'new' ? 'New study' : 'Open a study'}</h2>
        <p class="sp-sub">${welcome && tab === 'new' ? 'This workspace has no studies yet. A study is a scikit-rom problem folder (domain, parameters, weak forms, problem definition) that the studio writes and runs for you. Start blank, or from any example, and edit every part of it.'
          : tab === 'new' ? 'Start blank, or from any example, and change everything: mesh, unknowns, bilinear and linear forms, residual and Jacobian, boundary conditions, parameters. These are examples, not a list of the problems the studio can handle; any weak form you can write works.' : 'Studies in this workspace, most recently run first.'}</p>
        <div class="sp-tabs" role="tablist"><button class="sp-tab" role="tab" data-tab="new" aria-selected="${tab === 'new'}">New study</button><button class="sp-tab" role="tab" data-tab="open" aria-selected="${tab === 'open'}">Open (${list.length})</button></div>
        ${tab === 'new' && !area ? `
          ${BLANK ? `<button class="sp-card" data-blank="1" style="padding:16px;margin-top:14px;width:100%"><b style="font-size:16px">${esc(T[BLANK].label)}</b><span>${esc(T[BLANK].desc)}</span></button>` : ''}
          <h3>Examples</h3>
          <div class="sp-grid">${areas().map(([a, d]) => `<button class="sp-card" data-area="${esc(a)}" style="padding:16px"><b style="font-size:16px">${esc(a)}</b><span>${esc(d)}</span>
            <span style="margin-top:6px">${inArea(a).length} examples</span></button>`).join('')}</div>
          <div class="sp-foot">${welcome ? '' : '<button class="sp-btn" data-act="cancel">Cancel</button>'}</div>`
        : tab === 'new' ? `
          <div style="display:flex;align-items:center;gap:10px;margin-top:14px"><button class="sp-btn" data-act="areas" type="button">${area === BLANK ? '← Back' : '← All examples'}</button><h3 style="margin:0">${esc(area === BLANK ? T[BLANK].label : area)}</h3></div>
          ${area === BLANK ? `<p class="sp-sub" style="margin-top:10px">${esc(T[BLANK].desc)}</p>` : ''}
          <div class="sp-grid" style="margin-top:10px">${(area === BLANK ? [] : inArea(area)).map((k) => `<button class="sp-card" data-tpl="${k}" aria-pressed="${k === tpl}"${T[k].missing && T[k].missing.length ? ' disabled title="Needs ' + esc(T[k].missing.join(', ')) + ' from a scikit-rom source checkout"' : ''}><b>${esc(T[k].label)}</b><span>${esc(T[k].desc || '')}</span>
            <span style="margin-top:6px"><code>${esc((T[k].study.element || {}).name || '')}</code> &middot; ${esc((T[k].study.parameters || []).map((p) => p.name).join(', '))}${T[k].slow ? ' &middot; larger model, minutes per run' : ''}</span></button>`).join('')}</div>
          <div class="sp-row"><label for="sp-name">Study name</label><input id="sp-name" spellcheck="false" autocomplete="off" value="${esc(suggest(tpl, exists))}"></div>
          <div class="sp-row"><label for="sp-loc">Location</label><input id="sp-loc" spellcheck="false" autocomplete="off" value="${esc(loc)}" placeholder="${esc(window.WORKSPACE || '')}"><button class="sp-btn" data-act="browse" type="button">Browse…</button></div>
          <div class="sp-sub" id="sp-where" style="font-size:12.5px;margin-top:4px;overflow-wrap:anywhere"></div>
          <div class="sp-err" id="sp-err" role="alert"></div>
          <div class="sp-foot">${welcome ? '' : '<button class="sp-btn" data-act="cancel">Cancel</button>'}<button class="sp-btn pri" data-act="create">Create study</button></div>`
        : `<input class="sp-filter" id="sp-filter" placeholder="Filter by name" aria-label="Filter studies">
          <div class="sp-list" id="sp-list"></div>
          <h3>Open a problem folder from anywhere</h3>
          <div class="sp-row" style="margin-top:0"><input id="sp-of" spellcheck="false" autocomplete="off" placeholder="E:\\problem_my_study" aria-label="Problem folder path"><button class="sp-btn" data-act="ofbrowse" type="button">Browse…</button><button class="sp-btn pri" data-act="ofopen" type="button">Open folder</button></div>
          <div class="sp-err" id="sp-oferr" role="alert"></div>
          <div class="sp-foot">${welcome ? '' : '<button class="sp-btn" data-act="cancel">Cancel</button>'}</div>`}`;
      if (tab === 'new' && !area) {
        const blankCard = dlg.querySelector('[data-blank]');
        if (blankCard) blankCard.addEventListener('click', () => { area = BLANK; tpl = BLANK; draw(); });
        dlg.querySelectorAll('[data-area]').forEach((b) => b.addEventListener('click', () => {
          area = b.dataset.area; const ks = inArea(area); if (ks.indexOf(tpl) < 0) tpl = ks[0]; draw();
        }));
      } else if (tab === 'new') {
        dlg.querySelector('[data-act=areas]').addEventListener('click', () => { area = null; draw(); });
        const inp = dlg.querySelector('#sp-name'), err = dlg.querySelector('#sp-err'), go = dlg.querySelector('[data-act=create]');
        const locIn = dlg.querySelector('#sp-loc'), where = dlg.querySelector('#sp-where');
        const sep = (window.WORKSPACE || '').indexOf('\\') >= 0 ? '\\' : '/';
        const check = () => {
          const n = inp.value.trim();
          loc = locIn.value.trim();
          const msg = !n ? 'Enter a name.' : !/^[A-Za-z][A-Za-z0-9_]*$/.test(n) ? 'Use letters, digits and _, starting with a letter (it becomes the folder problem_' + esc(n) + ').' : exists(n) ? 'A study called ' + esc(n) + ' already exists.' : '';
          where.textContent = 'The problem folder will be ' + (loc || window.WORKSPACE || 'the workspace').replace(/[\\/]+$/, '') + sep + 'problem_' + (n || '…');
          err.textContent = msg; go.disabled = !!msg; return !msg;
        };
        inp.addEventListener('input', check);
        locIn.addEventListener('input', check);
        dlg.querySelector('[data-act=browse]').addEventListener('click', async (e) => {
          const b = e.currentTarget; b.disabled = true; b.textContent = 'Choose in the dialog…';
          try {
            const r = await fetch('/api/pick_folder', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ start: locIn.value.trim() }) });
            const j = await r.json();
            if (j.path) { locIn.value = j.path; check(); }
          } catch (x) { err.textContent = 'The folder dialog could not open; type the path instead.'; }
          b.disabled = false; b.textContent = 'Browse…';
        });
        inp.addEventListener('keydown', (e) => { if (e.key === 'Enter' && check()) go.click(); });
        dlg.querySelectorAll('[data-tpl]').forEach((b) => b.addEventListener('click', () => {
          const was = suggest(tpl, exists); tpl = b.dataset.tpl;
          const keep = inp.value.trim() && inp.value.trim() !== was ? inp.value : suggest(tpl, exists);
          draw(); dlg.querySelector('#sp-name').value = keep; dlg.querySelector('#sp-name').dispatchEvent(new Event('input'));
        }));
        go.addEventListener('click', async () => {
          if (!check()) return;
          const n = inp.value.trim();
          go.disabled = true; go.textContent = 'Writing the problem folder...';
          try {
            await window.STUDIO.create(n, tpl, locIn.value.trim());
            if (!(window.PROBLEMS || {})['problem_' + n]) throw new Error('the problem folder was not built; see Messages');
            close(); onOpen('problem_' + n, true);
          } catch (e) { err.textContent = 'Could not create the study: ' + e.message; go.disabled = false; go.textContent = 'Create study'; }
        });
        check();
        setTimeout(() => inp.focus(), 0);
      } else {
        const box = dlg.querySelector('#sp-list'), f = dlg.querySelector('#sp-filter');
        const fill = () => {
          const q = f.value.trim().toLowerCase(), rows = list.filter((s) => !q || s.name.toLowerCase().indexOf(q) >= 0);
          box.innerHTML = rows.length ? rows.map((s) => `<button class="sp-item" data-key="${esc(s.key)}"><span><b>${esc(s.name)}</b><br><small>${esc(s.cls)}</small></span>
            <span class="sp-stages">${s.stages.map((x) => `<span class="sp-st${x.on ? ' on' : ''}">${x.l}</span>`).join('')}</span><small>${esc(s.when ? s.when.slice(0, 16) : 'not run')}</small></button>`).join('')
            : '<div class="sp-empty">No study matches.</div>';
          box.querySelectorAll('[data-key]').forEach((b) => b.addEventListener('click', () => { close(); onOpen(b.dataset.key, false); }));
        };
        f.addEventListener('input', fill); fill();
        const ofIn = dlg.querySelector('#sp-of'), ofErr = dlg.querySelector('#sp-oferr');
        const post = async (url, body) => {
          const r = await fetch(url, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
          const j = await r.json().catch(() => ({}));
          if (!r.ok) throw new Error(j.error || r.statusText);
          return j;
        };
        const openFolder = async () => {
          const path = ofIn.value.trim();
          if (!path) { ofErr.textContent = 'Enter or browse to a problem_<name> folder.'; return; }
          ofErr.textContent = '';
          try {
            let j = await post('/api/open_folder', { path });
            if (j.conflict) {
              if (!window.confirm('A study called ' + j.name + ' already exists at\n' + j.current + '\n\nUse ' + path + ' for it instead? The other folder stays on disk, untouched.')) return;
              j = await post('/api/open_folder', { path, replace: true });
            }
            window.STUDIO.push('opened ' + j.folder, 'color: #1f5f8b');
            await window.STUDIO.loadStudies();
            await window.STUDIO.refresh();
            close(); onOpen('problem_' + j.name, false);
          } catch (e) { ofErr.textContent = 'Could not open the folder: ' + e.message; }
        };
        dlg.querySelector('[data-act=ofopen]').addEventListener('click', openFolder);
        ofIn.addEventListener('keydown', (e) => { if (e.key === 'Enter') openFolder(); });
        dlg.querySelector('[data-act=ofbrowse]').addEventListener('click', async (e) => {
          const b = e.currentTarget; b.disabled = true; b.textContent = 'Choose in the dialog…';
          try { const j = await post('/api/pick_folder', { start: ofIn.value.trim() }); if (j.path) { ofIn.value = j.path; await openFolder(); } }
          catch (x) { ofErr.textContent = 'The folder dialog could not open; type the path instead.'; }
          b.disabled = false; b.textContent = 'Browse…';
        });
        f.addEventListener('keydown', (e) => { if (e.key === 'Enter') { const b = box.querySelector('[data-key]'); if (b) b.click(); } });
        setTimeout(() => f.focus(), 0);
      }
      dlg.querySelectorAll('[data-tab]').forEach((b) => b.addEventListener('click', () => { tab = b.dataset.tab; draw(); }));
      dlg.querySelectorAll('[data-act=cancel]').forEach((b) => b.addEventListener('click', close));
    };
    back.addEventListener('keydown', (e) => { if (e.key === 'Escape' && !welcome) close(); });
    back.addEventListener('mousedown', (e) => { if (e.target === back && !welcome) close(); });
    draw();
  }

  function suggest(tpl, exists) {
    const base = (window.STUDY_TEMPLATES || {})[tpl] && window.STUDY_TEMPLATES[tpl].blank ? 'study' : tpl;
    for (let i = 1; i < 1000; i++) { const n = base + '_' + i; if (!exists(n)) return n; }
    return base + '_new';
  }

  function download(blob, name) {
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob); a.download = name;
    document.body.appendChild(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(a.href), 4000);
  }

  function exportChart(svg, name, fmt) {
    return new Promise((resolve, reject) => {
      if (!svg) return reject(new Error('this view has no chart to export'));
      const vb = svg.viewBox.baseVal, w = vb && vb.width ? vb.width : svg.clientWidth, h = vb && vb.height ? vb.height : svg.clientHeight;
      const c = svg.cloneNode(true);
      c.setAttribute('xmlns', 'http://www.w3.org/2000/svg'); c.setAttribute('width', w); c.setAttribute('height', h);
      const bg = document.createElementNS('http://www.w3.org/2000/svg', 'rect');
      c.insertBefore(bg, c.firstChild); bg.setAttribute('width', '100%'); bg.setAttribute('height', '100%'); bg.setAttribute('fill', '#ffffff');
      const text = '<?xml version="1.0" encoding="UTF-8"?>\n' + new XMLSerializer().serializeToString(c);
      if (fmt === 'svg') { download(new Blob([text], { type: 'image/svg+xml' }), name + '.svg'); return resolve(name + '.svg'); }
      const img = new Image(), scale = 3;
      img.onload = () => {
        const cv = document.createElement('canvas'); cv.width = w * scale; cv.height = h * scale;
        const g = cv.getContext('2d'); g.fillStyle = '#fff'; g.fillRect(0, 0, cv.width, cv.height); g.drawImage(img, 0, 0, cv.width, cv.height);
        cv.toBlob((b) => { if (!b) return reject(new Error('the browser could not encode the PNG')); download(b, name + '.png'); resolve(name + '.png'); }, 'image/png');
      };
      img.onerror = () => reject(new Error('the chart could not be rasterized'));
      img.src = 'data:image/svg+xml;charset=utf-8,' + encodeURIComponent(text);
    });
  }

  // Save as: a copy of `src` under a new name and location (the study and its problem-folder files, no results)
  function saveAs(src, onOpen) {
    if (!styled) { const s = document.createElement('style'); s.textContent = css; document.head.appendChild(s); styled = true; }
    close();
    const exists = (n) => studies().some((s) => s.name === n) || !!(window.STUDIO && window.STUDIO.studies && window.STUDIO.studies[n]);
    const base = src.replace(/_copy\d*$/, '') + '_copy';
    let sug = base;
    for (let i = 2; exists(sug); i++) sug = base + i;
    const back = document.createElement('div');
    back.className = 'sp-back';
    back.innerHTML = `<div class="sp-dlg" role="dialog" aria-modal="true" aria-labelledby="sp-h" style="width:min(640px,100%)">
      <h2 id="sp-h">Save study as</h2>
      <p class="sp-sub">Copies <b>${esc(src)}</b> and the files in its problem folder (meshes, edited code), then opens the copy. The original stays as it is. Results are not copied; run the stages again in the copy.</p>
      <div class="sp-row"><label for="sp-name">New name</label><input id="sp-name" spellcheck="false" autocomplete="off" value="${esc(sug)}"></div>
      <div class="sp-row"><label for="sp-loc">Location</label><input id="sp-loc" spellcheck="false" autocomplete="off" placeholder="${esc(window.WORKSPACE || '')}"><button class="sp-btn" data-act="browse" type="button">Browse…</button></div>
      <div class="sp-sub" id="sp-where" style="font-size:12.5px;margin-top:4px;overflow-wrap:anywhere"></div>
      <div class="sp-err" id="sp-err" role="alert"></div>
      <div class="sp-foot"><button class="sp-btn" data-act="cancel">Cancel</button><button class="sp-btn pri" data-act="save">Save copy</button></div></div>`;
    document.body.appendChild(back);
    open = back;
    const dlg = back.firstChild, inp = dlg.querySelector('#sp-name'), locIn = dlg.querySelector('#sp-loc');
    const where = dlg.querySelector('#sp-where'), err = dlg.querySelector('#sp-err'), go = dlg.querySelector('[data-act=save]');
    const sep = (window.WORKSPACE || '').indexOf('\\') >= 0 ? '\\' : '/';
    const check = () => {
      const n = inp.value.trim();
      const msg = !n ? 'Enter a name.' : !/^[A-Za-z][A-Za-z0-9_]*$/.test(n) ? 'Use letters, digits and _, starting with a letter.' : exists(n) ? 'A study called ' + n + ' already exists.' : '';
      where.textContent = 'The problem folder will be ' + (locIn.value.trim() || window.WORKSPACE || 'the workspace').replace(/[\\/]+$/, '') + sep + 'problem_' + (n || '…');
      err.textContent = msg; go.disabled = !!msg; return !msg;
    };
    inp.addEventListener('input', check);
    locIn.addEventListener('input', check);
    dlg.querySelector('[data-act=browse]').addEventListener('click', async (e) => {
      const b = e.currentTarget; b.disabled = true; b.textContent = 'Choose in the dialog…';
      try {
        const r = await fetch('/api/pick_folder', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ start: locIn.value.trim() }) });
        const j = await r.json();
        if (j.path) { locIn.value = j.path; check(); }
      } catch (x) { err.textContent = 'The folder dialog could not open; type the path instead.'; }
      b.disabled = false; b.textContent = 'Browse…';
    });
    go.addEventListener('click', async () => {
      if (!check()) return;
      const n = inp.value.trim(), S = window.STUDIO;
      go.disabled = true; go.textContent = 'Copying…';
      try {
        if (S.timers && S.timers[src]) { clearTimeout(S.timers[src]); S.timers[src] = null; await S.commit(src, false); }   // unsaved edits go into the copy
        const r = await fetch('/api/study/' + src + '/save_as', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ name: n, parent: locIn.value.trim() }) });
        const j = await r.json().catch(() => ({}));
        if (!r.ok) throw new Error(j.error || r.statusText);
        S.push('saved ' + src + ' as ' + n + ': ' + j.folder, 'color: #1f5f8b');
        await S.loadStudies();
        await S.refresh();
        if (!(window.PROBLEMS || {})['problem_' + n]) throw new Error('the copy was written but did not load; see Messages');
        close(); onOpen('problem_' + n, true);
      } catch (e) { err.textContent = 'Could not save the copy: ' + e.message; go.disabled = false; go.textContent = 'Save copy'; }
    });
    inp.addEventListener('keydown', (e) => { if (e.key === 'Enter') go.click(); });
    dlg.querySelector('[data-act=cancel]').addEventListener('click', close);
    back.addEventListener('keydown', (e) => { if (e.key === 'Escape') close(); });
    back.addEventListener('mousedown', (e) => { if (e.target === back) close(); });
    check();
    setTimeout(() => { inp.focus(); inp.select(); }, 0);
  }

  return { picker, saveAs, close, exportChart, save: download };
})();
