/* Bridge between the workbench and the scikit-rom studio server.
   - studies: the study JSON of every workspace study (edited by the problem panels)
   - edit(): change a study -> save -> write the scikit-rom problem folder -> rebuild its record
   - run(): run a stage (scikit-rom in the study's problem folder) as a background job,
     stream its output to the Messages tab, then reload the record. */
'use strict';

window.STUDIO = {
  log: [],
  runningByStudy: new Map(),
  get running() { return this.runningByStudy.values().next().value || null; },
  runningFor(study) { return this.runningByStudy.get(study) || ''; },
  studies: {},
  problems: {},
  ver: {},
  flags: {},
  timers: {},
  stamp(at) { return (at ? new Date(at * 1000) : new Date()).toTimeString().slice(0, 8); },
  // at: when the server received the line (epoch seconds); lines replayed after a reload keep their own time
  push(m, c, at) { this.log.push({ t: this.stamp(at), m, c: c || '' }); if (this.log.length > 3000) this.log.splice(0, this.log.length - 3000); this.redraw(); },
  redraw() { if (window.workbench) window.workbench.setState({ _tick: Date.now() }); },
  flag(name, msg) { this.flags[name] = msg; this.redraw(); },

  async loadStudies() {
    const list = await (await fetch('/api/studies')).json();
    for (const s of list) this.studies[s.name] = await (await fetch('/api/study/' + s.name)).json();
  },

  // the Python that runs the jobs (GET /api/python): current, name, environments, missing
  py: null,
  async loadPython() {
    if (this.pyLoading) return;
    this.pyLoading = true;
    try { this.py = await (await fetch('/api/python')).json(); } catch (e) { this.py = { error: e.message, environments: [] }; }
    this.pyLoading = false; this.redraw();
  },
  async choosePython(path, study) {
    this.push('Switching the Python for runs to ' + path + ' (checking its packages)...', 'color: #1f5f8b');
    const r = await fetch('/api/python', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ path }) });
    const j = await r.json();
    if (!r.ok) return this.push('Python not changed: ' + j.error, 'color: #b3261e');
    this.py = j;
    this.push('Runs now use ' + j.name + ' (' + j.current + ')' + (j.missing.length ? '; missing: ' + j.missing.join(', ') : '; all scikit-rom packages import')
      + (j.broken && Object.keys(j.broken).length ? ' (installed but failing to load: ' + Object.keys(j.broken).map((m) => m + ': ' + j.broken[m]).join('; ') + ')' : ''), j.missing.length ? 'color: #9a6700' : 'color: #1a7f37');
    if (study) await this.run(study, 'record', {}, true);
  },
  async install(study, module) {
    await this.run(study, 'install', { module });
    if (!this.failed[study + '/install']) for (const k in this.failed) if (k.indexOf(study + '/') === 0 && String(this.failed[k]).indexOf("'" + module + "'") >= 0) delete this.failed[k];
    await this.loadPython();
    await this.run(study, 'record', {}, true);
  },

  refreshRequest: 0,
  appliedRefresh: 0,
  async refresh() {
    const request = ++this.refreshRequest;
    const r = await fetch('/api/workbench');
    if (!r.ok) throw new Error('Could not refresh the workbench.');
    const wb = await r.json();
    if (request < this.appliedRefresh) return;
    this.appliedRefresh = request;
    for (const k in wb.PROBLEMS) window.PROBLEMS[k] = wb.PROBLEMS[k];
    if (wb.FOLDERS) window.STUDY_FOLDERS = wb.FOLDERS;
    this.redraw();
    this.heal(wb.PROBLEMS);
  },

  async activeJobs() {
    try {
      const r = await fetch('/api/jobs');
      const jobs = r.ok ? await r.json() : [];
      return Array.isArray(jobs) ? jobs : [];
    } catch (e) { return []; }
  },

  async follow(jobs) {
    jobs ??= await this.activeJobs();
    await Promise.all(jobs.map((job) =>
      this.run(job.study, job.stage, { method: job.method }, false, job.id)));
  },

  // records judged against an outdated physics fingerprint: rebuild each once per session, quietly
  healed: {},
  async heal(problems) {
    for (const k in problems) {
      const p = problems[k];
      if (!p || !p.needs_record || !p.study || this.healed[p.study] || this.runningFor(p.study)) continue;
      this.healed[p.study] = true;
      await this.run(p.study, 'record', {}, true);
    }
  },

  failed: {},
  history: {},
  future: {},
  snapshot(name) {
    const h = (this.history[name] = this.history[name] || []);
    const cur = JSON.stringify(this.studies[name]);
    if (h[h.length - 1] !== cur) h.push(cur);
    if (h.length > 100) h.shift();
    this.future[name] = [];
  },
  undo(name) {
    const h = this.history[name] || [];
    if (!h.length) return this.push('nothing to undo', 'color: #5f6872');
    (this.future[name] = this.future[name] || []).push(JSON.stringify(this.studies[name]));
    this.studies[name] = JSON.parse(h.pop());
    this.push('undo: study ' + name + ' restored to the previous edit', 'color: #5f6872');
    this.redraw(); clearTimeout(this.timers[name]); this.timers[name] = setTimeout(() => this.commit(name), 400);
  },
  redo(name) {
    const f = this.future[name] || [];
    if (!f.length) return this.push('nothing to redo', 'color: #5f6872');
    (this.history[name] = this.history[name] || []).push(JSON.stringify(this.studies[name]));
    this.studies[name] = JSON.parse(f.pop());
    this.push('redo: study ' + name, 'color: #5f6872');
    this.redraw(); clearTimeout(this.timers[name]); this.timers[name] = setTimeout(() => this.commit(name), 400);
  },
  edit(name, fn) {
    if (!this.pendingSnap || this.pendingSnap !== name) { this.snapshot(name); this.pendingSnap = name; clearTimeout(this.snapTimer); }
    this.snapTimer = setTimeout(() => { this.pendingSnap = null; }, 1500);   // typing within 1.5 s is one undo step
    fn();
    for (const k in this.failed) if (k.indexOf(name + '/') === 0 && k !== name + '/install') delete this.failed[k];   // an edited study has no stale failures
    this.ver[name] = (this.ver[name] || 0) + 1;
    this.flags[name] = '';
    this.redraw();
    clearTimeout(this.timers[name]);
    this.timers[name] = setTimeout(() => { this.timers[name] = null; this.commit(name); }, 900);
  },

  async commit(name, rebuild = true) {
    const retry = () => {
      clearTimeout(this.timers[name]);
      this.timers[name] = setTimeout(() => { this.timers[name] = null; this.commit(name, rebuild); }, 1000);
      return false;
    };
    if (this.runningFor(name)) return retry();
    try {
      const v0 = this.ver[name] || 0;
      const r = await fetch('/api/study/' + name, { method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(this.studies[name]) });
      const j = await r.json();
      if (!r.ok) throw new Error(j.error);
      // the local study object stays the source of truth: editor handlers hold references to it
      void v0;
      const g = await fetch('/api/study/' + name + '/generate', { method: 'POST' });
      const gj = await g.json();
      if (g.status === 409) return retry();
      if (!g.ok) throw new Error(gj.error);
      const v = await (await fetch('/api/study/' + name + '/validate', { method: 'POST' })).json();
      this.problems[name] = v.messages || [];
      await this.refresh();                       // show the regenerated code at once
      if (rebuild && !this.runningFor(name)) await this.run(name, 'record', {}, true);
      return true;
    } catch (e) {
      this.flag(name, 'Could not write the problem folder: ' + e.message);
      return false;
    }
  },

  async create(name, tpl, parent) {
    // the problem folder goes under `parent` (default: the workspace); set before the first write
    const r = await fetch('/api/study/' + name + '/location', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ parent: parent || '' }) });
    const j = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(j.error || r.statusText);
    if (j.folder) this.push('problem folder: ' + j.folder, 'color: #1f5f8b');
    if (window.STUDY_TEMPLATES[tpl].example && (window.STUDY_TEMPLATES[tpl].uploads || []).length) {   // its mesh files
      const f = await fetch('/api/study/' + name + '/example_files', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ example: tpl }) });
      const fj = await f.json().catch(() => ({}));
      if (!f.ok) throw new Error(fj.error || f.statusText);
      if ((fj.copied || []).length) this.push('copied ' + fj.copied.join(', ') + ' into the problem folder', 'color: #1f5f8b');
    }
    const st = JSON.parse(JSON.stringify(window.STUDY_TEMPLATES[tpl].study));
    st.name = name;
    if (!st.category && window.STUDY_TEMPLATES[tpl].group) st.category = window.STUDY_TEMPLATES[tpl].group;   // Study menu: "Thermal / ..."
    this.studies[name] = st;
    this.push(window.STUDY_TEMPLATES[tpl].blank ? 'new blank study ' + name : 'new study ' + name + ' from the example "' + window.STUDY_TEMPLATES[tpl].label + '"');
    await this.commit(name);
  },

  download(study, files) {
    const pick = files.filter((f) => /\.(zip|h5|npz|html|pdf|ipynb)$/.test(f)).slice(0, 3);
    for (const f of pick) {
      const a = document.createElement('a');
      a.href = '/api/study/' + study + '/file?path=' + encodeURIComponent(f.split('\\').join('/'));
      a.download = f.split('\\').join('/').split('/').pop();
      document.body.appendChild(a); a.click(); a.remove();
    }
    this.push('exported: ' + pick.join(', ') + ' (all files: problem_' + study + '/results)', 'color: #1f5f8b');
  },

  async upload(name, file) {
    if (!file) return;
    const response = await fetch('/api/study/' + name + '/upload?file=' + encodeURIComponent(file.name), { method: 'POST', body: await file.arrayBuffer() });
    if (!response.ok) {
      this.flag(name, (await response.json()).error || 'Could not upload the mesh.');
      return;
    }
    this.push('uploaded ' + file.name + ' to problem_' + name);
    this.edit(name, () => { this.studies[name].mesh.file = file.name; });
  },

  async run(study, stage, opts, quiet, attachJob) {
    if (!study) { this.push('This problem is not a studio study.', 'color: #b3261e'); return; }
    let attached = attachJob !== undefined;
    let jobId = attachJob;
    if (!quiet && !attached) {
      // the background record refresh after a save is short: wait for it rather than refusing
      for (let i = 0; i < 240 && / \/ record$/.test(this.runningFor(study)); i++) await new Promise((r) => setTimeout(r, 250));
    }
    if (this.runningFor(study)) {
      if (!quiet && !attached) this.push('Busy: ' + this.runningFor(study) + ' is still running.', 'color: #b26a00');
      return;
    }
    if (!quiet && !attached && this.timers[study]) {
      clearTimeout(this.timers[study]);
      this.timers[study] = null;
      if (!(await this.commit(study, false))) return;
    }
    if (this.runningFor(study)) return;
    this.runningByStudy.set(study, study + ' / ' + stage);
    let completed = false;
    // hyper-reduction failures are per method: a failed ECSW train must not show as a failed ECM train
    const failKey = () => study + '/' + stage + ((stage === 'hyper' || stage === 'evaluate_hyper') && opts && opts.method ? '/' + opts.method : '');
    if (attachJob !== undefined) this.push('↻ ' + stage + ' is running for ' + study + ' (started before this page loaded): following it; Stop is in the box at bottom right', 'color: #b26a00; font-weight: 600');
    else if (!quiet) this.push('▶ ' + stage + ' started for ' + study + (opts && Object.keys(opts).length ? '  ' + JSON.stringify(opts) : ''), 'color: #1f5f8b; font-weight: 600');
    try {
      if (!attached) {
        const r = await fetch('/api/study/' + study + '/run', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ stage, opts: opts || {} }) });
        const j = await r.json();
        jobId = j.job;
        if (!r.ok) {
          const live = /still running/.test(j.error || '') ? (await this.activeJobs()).find((x) => x.study === study) : null;
          if (!live) throw new Error(j.error || r.statusText);
          this.push('↻ ' + live.stage + ' is already running for ' + study + ': following it', 'color: #b26a00');
          stage = live.stage;
          opts = { method: live.method };
          attached = true;
          jobId = live.id;
          this.runningByStudy.set(study, study + ' / ' + stage);
        }
      }
      let since = 0;
      let hasProgress = false;
      if (!quiet) this.progress(jobId, study + ' / ' + stage, null);
      // one lost poll must not end the stage on the page while the job runs on: retry with backoff (about two
      // minutes) before giving up; a reload re-attaches to the running job in any case
      const poll = async () => {
        for (let tries = 0; ; tries++) {
          try {
            const r = await fetch('/api/job/' + jobId + '?since=' + since);
            if (r.status >= 500) throw new Error('HTTP ' + r.status);
            return await r.json();
          } catch (e) {
            if (tries >= 40) throw new Error('lost contact with the studio server (' + e.message + '). The stage may still be running: reload the page to follow it');
            if (tries === 2) this.push('… ' + stage + ': the studio server is slow to answer (' + e.message + '); still following the job', 'color: #5f6872');
            await new Promise((res) => setTimeout(res, Math.min(500 * (tries + 1), 3000)));
          }
        }
      };
      for (;;) {
        const s = await poll();
        since = s.n_lines;
        for (const [k, line] of s.lines.entries()) {
          const at = s.times ? s.times[k] : undefined;
          const pm = !quiet && /^\[(.+?)\] \[[=.]+\]\s+(\d+)% (\d+)\/(\d+) complete(?: \| (.*))?/.exec(line.trim());
          if (pm) {
            hasProgress = true;
            this.progress(jobId, study + ' / ' + stage, pm);
          }
          const bad = /Error|Traceback/.test(line);
          const warn = !bad && /Warning:/.test(line);
          if (line.trim() && (!quiet || bad || warn) && !/^\s*Iter|(?:step|correction) norm/.test(line)) this.push(line, bad ? 'color: #b3261e' : warn ? 'color: #9a6700; font-weight: 600' : '', at);
        }
        if (!quiet && !hasProgress && s.state === 'running' && s.n_lines) this.progress(jobId, study + ' / ' + stage, null, 'running');
        if (s.state !== 'running' && s.state !== 'queued' && s.state !== 'stopping') {
          if (s.state === 'done') {
            completed = true;
            if (!quiet) {
              this.progress(jobId, study + ' / ' + stage, null, 'done');
              const total = s.elapsed.toFixed(1) + ' s';
              let message = stage + ' done in ' + total;
              if (stage === 'hyper') {
                const method = s.result?.method?.toUpperCase() || 'Hyper-reduction';
                const fit = s.result?.train_seconds;
                const timing = Number.isFinite(fit) ? fit.toFixed(2) + ' s model fitting, ' : '';
                message = s.result?.reused
                  ? method + ' model reused: already trained on this basis, runs and options (' + total + '; use Train again to refit)'
                  : method + ' training complete (' + timing + total + ' total job time)';
              }
              this.push('■ ' + message, 'color: #1a7f37; font-weight: 600');
            }
            delete this.failed[failKey()];
            if (!attached && stage === 'export' && s.result && s.result.files) this.download(study, s.result.files);
          } else { this.push('■ ' + stage + ' ' + s.state + (s.error ? ': ' + s.error.error : ''), 'color: #b3261e; font-weight: 600');
            this.failed[failKey()] = (s.error && s.error.error) || s.state; }
          if (attached && stage === 'install') await this.loadPython();
          break;
        }
        await new Promise((res) => setTimeout(res, 500));
      }
    } catch (e) {
      this.push('■ ' + stage + ' failed: ' + e.message, 'color: #b3261e');
      this.failed[failKey()] = e.message;
    }
    if (!quiet && !completed && jobId !== undefined) this.progress(jobId, stage, null, 'remove');
    try {
      await this.refresh();
    } catch (e) {
      this.push(e.message, 'color: #b3261e');
    } finally {
      this.runningByStudy.delete(study);
      this.redraw();
    }
    this.heal(window.PROBLEMS);
  },

  /* Floating progress box for a running stage: label, bar, percent, the last finished sample, and Stop
     (POST /api/job/<id>/stop kills the worker and its child processes). state 'remove' dismisses the box for that job. */
  progress(job, stage, m, state) {
    let stack = document.getElementById('studio-progress');
    const id = 'studio-progress-' + job;
    let el = document.getElementById(id);
    const remove = () => {
      if (el) el.remove();
      if (stack && !stack.childElementCount) stack.remove();
    };
    if (state === 'remove') { remove(); return; }
    if (!stack) {
      stack = document.createElement('div');
      stack.id = 'studio-progress';
      stack.style.cssText = 'position:fixed;right:16px;bottom:16px;z-index:9998;width:min(420px,calc(100vw - 32px));'
        + 'max-height:65vh;overflow:auto;display:flex;flex-direction:column;gap:8px';
      document.body.appendChild(stack);
    }
    if (!el) {
      el = document.createElement('div'); el.id = id;
      el.style.cssText = 'padding:10px 12px;flex-shrink:0;'
        + 'border-radius:8px;font:13px/1.4 Segoe UI,sans-serif;background:#fff;color:#1f2328;border:1px solid #d0d7de;box-shadow:0 2px 12px rgba(0,0,0,.15)';
      el.innerHTML = '<div style="display:flex;gap:8px;align-items:center"><b class="t" style="flex:1"></b><span class="p"></span>'
        + '<button class="x" style="padding:2px 10px;border:1px solid #b3261e;color:#b3261e;background:#fff;border-radius:6px;cursor:pointer">Stop</button></div>'
        + '<div style="height:8px;background:#eaeef2;border-radius:4px;margin:6px 0;overflow:hidden"><div class="b" style="height:100%;width:0;background:#1f5f8b;transition:width .3s"></div></div>'
        + '<div class="d" style="font-size:12px;color:#5f6872;white-space:nowrap;overflow:hidden;text-overflow:ellipsis"></div>';
      stack.appendChild(el);
    }
    const btn = el.querySelector('.x');
    const done = state === 'done';
    if (el.dataset.job !== String(job) || done) {
      el.dataset.job = String(job);
      btn.disabled = false;
      btn.textContent = done ? 'Dismiss' : 'Stop';
    }
    btn.onclick = done ? remove : async () => {
      if (!confirm('Stop ' + stage + '? Samples already finished stay in ckpt/ and are reused next time.')) return;
      btn.disabled = true; btn.textContent = 'Stopping…';
      try { await fetch('/api/job/' + job + '/stop', { method: 'POST' }); } catch (e) { /* the poll loop reports the end */ }
    };
    el.querySelector('.t').textContent = stage + (m ? ' · ' + m[1] : '');
    el.querySelector('.p').textContent = done ? '100% complete' : m ? m[2] + '%  ' + m[3] + '/' + m[4] : state === 'running' ? 'Running…' : 'Starting…';
    el.querySelector('.b').style.width = (done ? 100 : m ? m[2] : 0) + '%';
    el.querySelector('.d').textContent = el.querySelector('.d').title = m?.[5] || '';
  },
};

/* Keep the page and the studio server in step with the code on disk. Every 15 s (and when the tab
   comes back into view) /api/version says whether the server's own Python changed since it started
   (then it needs a restart: buttons calling new endpoints would fail) and when the page files last
   changed (then the page needs a reload). A server without /api/version predates this check. */
(function () {
  let pageAt = null, shown = '';
  const bar = (key, html, btn, go, btn2, go2) => {
    let el = document.getElementById('studio-stale');
    if (!key) { shown = ''; if (el) el.remove(); return; }      // always closes: callers may have reset shown already
    if (shown === key) return;
    shown = key;
    if (!el) { el = document.createElement('div'); el.id = 'studio-stale'; document.body.appendChild(el); }
    el.style.cssText = 'position:fixed;left:50%;top:8px;transform:translateX(-50%);z-index:9999;max-width:min(760px,calc(100vw - 32px));'
      + 'display:flex;gap:10px;align-items:center;padding:8px 12px;border-radius:8px;font:13px/1.4 Segoe UI,sans-serif;'
      + 'background:#fff4e5;color:#7a4100;border:1px solid #f0c48a;box-shadow:0 2px 10px rgba(0,0,0,.12)';
    el.innerHTML = '<span style="flex:1;white-space:pre-line"></span>';
    el.firstChild.textContent = html;
    [[btn, go, true], [btn2, go2, false]].forEach(([label, fn, main]) => {
      if (!label) return;
      const b = document.createElement('button');
      b.textContent = label;
      b.style.cssText = 'border:1px solid #1f5f8b;background:' + (main ? '#1f5f8b' : '#fff') + ';color:' + (main ? '#fff' : '#1f5f8b')
        + ';font-weight:600;padding:5px 12px;border-radius:6px;cursor:pointer;white-space:nowrap';
      b.onclick = fn;
      el.appendChild(b);
    });
  };
  // a newer scikit-rom on GitHub (/api/update: the server checks every few hours): offered once per version;
  // Later hides it until the next version. Updating replaces the code on disk, then the studio restarts.
  let upd = null, updAt = 0;
  const later = (sha) => { try { localStorage.setItem('skrom-update-later', sha); } catch (e) { /* private mode */ } shown = ''; bar(''); };
  const doUpdate = async () => {
    bar('updating', 'Downloading and installing the latest scikit-rom...');
    let j = {};
    try { const r = await fetch('/api/update', { method: 'POST' }); j = await r.json(); if (!r.ok) throw new Error(j.error || r.status); }
    catch (e) { shown = ''; return bar('update-failed', 'The update did not finish: ' + e.message, 'Try again', doUpdate, 'Close', () => later(upd && upd.latest)); }
    upd = null; updAt = 0;
    bar('updated', (j.message || 'scikit-rom was updated.') + ' Restart the studio to use the new version (your studies are kept).', 'Restart studio', restart);
  };
  const updateBar = async () => {
    if (Date.now() - updAt > 10 * 60 * 1000) {
      updAt = Date.now();
      try { const r = await fetch('/api/update'); upd = r.ok ? await r.json() : null; } catch (e) { upd = null; }
    }
    let skip = '';
    try { skip = localStorage.getItem('skrom-update-later') || ''; } catch (e) { /* private mode */ }
    if (!upd || !upd.available || !upd.can_apply || upd.latest === skip) return bar('');
    const what = (upd.changes || []).slice(0, 3).join('; ');
    bar('update', 'A newer version of scikit-rom is available' + (what ? ': ' + what + ((upd.changes || []).length > 3 ? '; ...' : '') : '.')
      + (upd.method === 'zip' ? '\nUpdating replaces the scikit-rom files in its folder; your studies are kept.' : ''),
      'Update', doUpdate, 'Later', () => later(upd.latest));
  };
  // the Updates button: ask GitHub now (not the cached answer) and always say what was found
  const closeBar = () => { shown = ''; bar(''); };
  const checkNow = async () => {
    if (shown === 'restarting' || shown === 'updating') return;
    shown = '';
    bar('checking', 'Checking GitHub for a newer scikit-rom...');
    let j = null, err = '';
    try { const r = await fetch('/api/update?refresh=1'); j = await r.json(); if (!r.ok) err = j.error || String(r.status); }
    catch (e) { err = e.message; }
    if (!err && j && j.error) err = j.error;
    upd = err ? null : j; updAt = Date.now();
    shown = '';
    if (err) return bar('update-check', 'Could not check for updates: ' + err, 'Try again', checkNow, 'Close', closeBar);
    if (j.available && j.can_apply) {
      try { localStorage.removeItem('skrom-update-later'); } catch (e) { /* private mode */ }
      return updateBar();
    }
    if (j.available) return bar('update-check', 'A newer scikit-rom is available, but it cannot be installed from here. ' + (j.note || ''), 'Close', closeBar);
    bar('update-check', j.note || ('scikit-rom is up to date' + (j.current ? ' (' + j.current.slice(0, 7) + ').' : '.')), 'Close', closeBar);
  };
  window.STUDIO_UPDATE = { check: checkNow };
  const restart = async () => {
    bar('restarting', 'Restarting the studio server...');
    try {
      const r = await fetch('/api/restart', { method: 'POST' });
      const j = await r.json();
      if (!r.ok) { shown = ''; return bar('busy', 'Cannot restart now: ' + (j.error || r.status), 'Try again', restart); }
    } catch (e) { /* the server may already be going down */ }
    await new Promise((res) => setTimeout(res, 1500));
    for (let i = 0; i < 120; i++) {          // up to a minute for the new server to answer
      try { if ((await fetch('/api/version')).ok) return location.reload(); } catch (e) { /* not up yet */ }
      await new Promise((res) => setTimeout(res, 500));
    }
    bar('down', 'The studio server did not come back. Start it again (run_studio.bat), then reload this page.', 'Reload', () => location.reload());
  };
  const check = async () => {
    if (shown === 'restarting' || shown === 'updating' || shown === 'updated') return;
    let r;
    try { r = await fetch('/api/version'); } catch (e) { return bar('down', 'The studio server is not answering. Start it again (run_studio.bat), then reload.', 'Reload', () => location.reload()); }
    if (r.status === 404) return bar('old', 'This studio server is older than the studio code: some buttons (Folder, Clear) will not work. Close the studio window and start it again (run_studio.bat).');
    const v = await r.json();
    if (pageAt === null) pageAt = v.page;
    if (v.changed && v.changed.length) return bar('restart', 'The studio code changed after this server started (' + v.changed.slice(0, 4).join(', ') + (v.changed.length > 4 ? ', ...' : '') + '). Restart it so every button uses the new code.', 'Restart studio', restart);
    if (v.page > pageAt + 0.5) return bar('reload', 'The studio page was updated. Reload to use it (your study is saved).', 'Reload', () => location.reload());
    if (shown === 'update-failed' || shown === 'update-check' || shown === 'checking') return;
    updateBar();
  };
  setTimeout(check, 1500);
  setInterval(() => { if (!document.hidden) check(); }, 15000);
  document.addEventListener('visibilitychange', () => { if (!document.hidden) check(); });
})();
