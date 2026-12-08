class Component extends DCLogic {
  renderVals() {
    const st = Object.assign({ phys: 'problem_star_heat', pfile: 'domain', sk: {}, stage: 0, tol: 6, mode: 2, method: 'none', p1: 0.45, p2: 0.6, sampler: 'Sobol', snap: 7, tab: 'msg', mapAll: false, view: 'field', comp: 'mag', clipAx: '', clipPos: 50, computed: '', fn: 'h0', tested: false, rtab: 'report', rview: 'error', qview: 'field', trun: 3, escale: 'log', dist: 'rain', fmt: 'png', savedPlot: '', savedGfx: '',
      split: 'random', trainPct: 60, valPct: 20, msel: 'tol', bplot: 'sv', splot: 'space', gTgt: 4, gRuns: 18, gInd: 'resid', est: 'off', oplot: 'est',
      att: { h0: true, h1: true, mesh: false, samp: false, ind: false, snapchk: false, basis: false, h2: true, err: true } }, this.state || {});
    const A = this.props.accent ?? '#1f5f8b';
    const PY = '#6f42c1';
    const set = (o) => this.setState(Object.assign({}, st, o));
    const lerp = (p, a, b) => a + p * (b - a);

    const CAT = { heat_transfer: 'Heat transfer', computational_mechanics: 'Computational mechanics', reaction_diffusion: 'Reaction-diffusion', transport: 'Transport' };
    const fmtv = (v) => (v === 0 ? '0' : Math.abs(v) >= 1e4 || Math.abs(v) < 1e-2 ? v.toExponential(2) : String(+v.toPrecision(3)));
    const mkPhys = (key, P) => {
      const vec = P.element.indexOf('ElementVector') === 0 || (P.fields || []).length > 1;   // a vector, or named unknowns (ux, uy, p)
      const params = P.param_names.map((n, i) => { const r = P.param_range[i] || [0, 1], w = Math.abs(r[1] - r[0]);
        return { l: n, min: r[0], max: r[1], unit: '', d: w >= 100 ? 0 : w >= 1 ? 2 : 3 }; });
      while (params.length < 2) params.push({ l: params.length ? '(single-parameter problem)' : '(no parameters)', min: 0, max: 0, unit: '', d: 0, none: true });
      const nx = P.grid?.[0] || P.frames?.[0]?.[0]?.length || 160;
      const ny = P.grid?.[1] || (P.plot === 'spacetime' ? P.frames?.[0]?.length : null) || 1;
      const ar = P.plot === 'grid' ? ny / nx : P.plot === 'spacetime' ? 0.55 : 40 / 600;
      const W = ar > 320 / 600 ? Math.round(320 / ar) : 600, Hh = Math.max(24, Math.round(W * ar));
      const nf = P.frames ? P.frames.length : 0;
      const look = (arr, u, v) => { if (!arr) return NaN; const row = ny > 1 ? arr[Math.min(ny - 1, Math.max(0, Math.floor((1 - v) * ny)))] : arr;
        const x = row[Math.min(nx - 1, Math.max(0, Math.floor(u * nx)))]; return x < 0 ? NaN : x / 250; };
      const fns = P.functions.map((f) => ({ name: f.name, sig: f.sig, slot: f.file + (f.kind === 'function' ? '' : ' (' + f.kind + ')'), file: f.file, kind: f.kind, code: f.code }));
      return { key, P, label: (CAT[P.category] || P.category) + ' / ' + P.name, file: P.rel, ex: P.name, main: P.name, vector: vec,
        field: vec ? '|u| (magnitude)' : 'u', unit: '', perRun: P.transient ? (P.snapshot_shape[1] ? P.snapshot_shape[1] + ' time steps' : 'one per time step') : '1',
        geom: { W, H: Hh, nx, ny, hole: false }, fields: [], studies: [P.solver], bcs: [], bcTypes: [], params, children: P.boundaries,
        plots: ['Snapshot from ROM_data'], ticks: [4, 3, 2, 1, 0].map((k) => fmtv(P.vmin + (P.vmax - P.vmin) * k / 4)),
        frame: (a) => (nf ? P.frames[Math.min(nf - 1, Math.max(0, Math.round(a * (nf - 1))))] : null),
        f: (u, v, a) => look(nf ? P.frames[Math.min(nf - 1, Math.max(0, Math.round(a * (nf - 1))))] : null, u, v),
        mode: (k, u, v) => (P.modes && P.modes.length ? look(P.modes[(k - 1) % P.modes.length], u, v) : NaN),
        shownIdx: (run) => { const st_ = P.shown_test || []; let b = 0; st_.forEach((j, k) => { if (Math.abs(j - (run - 1)) < Math.abs(st_[b] - (run - 1))) b = k; }); return b; },
        queryAt: (u, v) => look(P.query_frame && P.query_frame[0], u, v),
        fomAt: (k, u, v) => look(P.frames && P.frames[k], u, v), romAt: (k, u, v) => look(P.rom_frames && P.rom_frames[k], u, v), hypAt: (frames, k, u, v) => look(frames[k], u, v), errAt: (k, u, v) => look(P.err_frames && P.err_frames[k], u, v),
        d: null, dv: () => fmtv(P.vmax), extra: ['Dofs (basis.N)', String(P.n_dofs)], hooks: fns,
        schema: P.files['problem_def.py'] || '' };
    };
    const PHYS = {};
    Object.keys(PROBLEMS).forEach((k) => { PHYS[k] = mkPhys(k, PROBLEMS[k]); });
    // the selected study, or the first one in the workspace (the default key may not exist here)
    const physKey = PHYS[st.phys] ? st.phys : Object.keys(PHYS)[0];
    const ph = PHYS[physKey];
    const PB = ph.P;
    const STG = PB.stages || {}, CFG = PB.config || {};
    const methodResults = Object.assign({}, STG.hyper ? { [STG.hyper.method]: STG.hyper } : {}, STG.hyper_by || {});
    const trainedMethods = STG.hyper_trained || {};
    const trainedFor = (method) => STG.hyper_trained ? trainedMethods[method] :
      methodResults[method]?.trained_model ? methodResults[method] : null;
    const samplingFor = (method) => trainedFor(method) || methodResults[method];
    if (!(this.state && 'tol' in this.state) && CFG.rom && CFG.rom.tolerance) st.tol = Math.round(-Math.log10(CFG.rom.tolerance));
    const isTr = PB.transient;
    const SD0 = PB.study && window.STUDIO && window.STUDIO.studies[PB.study];
    const SG = (SD0 && SD0.sampling && SD0.sampling.greedy) || {};
    const greedy = SD0 ? ((SD0.sampling || {}).strategy === 'greedy') : st.sampler === 'Greedy';
    if (SD0) {                                    // the panels show what the study file says, never a second copy
      if (SG.tol > 0) st.gTgt = Math.round(-Math.log10(SG.tol));
      if (SG.max_iter > 0) st.gRuns = SG.max_iter;
      if (SG.pool > 0) st.gPool = SG.pool;
      if (SG.modes_per_step > 0) st.gBatch = SG.modes_per_step;
      if (SD0.rom && SD0.rom.selection) st.msel = SD0.rom.selection;
      if (SD0.rom && Number(SD0.rom.tolerance) > 0) st.tol = Math.round(-Math.log10(Number(SD0.rom.tolerance)));
    }
    const editGreedy = (k, v) => { if (SD0) window.STUDIO.edit(PB.study, () => { SD0.sampling = SD0.sampling || {}; SD0.sampling.greedy = Object.assign({}, SD0.sampling.greedy, { [k]: v }); }); };
    const physOpts = Object.keys(PHYS).map((k) => ({ id: k, label: PHYS[k].label }));
    const setPhys = (e) => set({ phys: e.target.value, computed: '', tested: false, fn: 'h0', savedPlot: '', savedGfx: '', sk: {}, method: 'none', onlineMethod: 'none', p1: 0.5, p2: 0.5 });

    const IDS = ['problem', 'snap', 'basis', 'hyper', 'online', 'results', 'hooks'];
    const id = IDS[st.stage];
    const noHR = st.method === 'none';
    const ICON = {
      geo: 'M4 18 L12 4 L20 18 Z', mesh: 'M3 3h18v18H3z M3 12h18 M12 3v18 M3 3l18 18', phys: 'M12 3c3 4 5 6 5 10a5 5 0 0 1-10 0c0-4 2-6 5-10z',
      param: 'M4 7h16 M4 17h16 M9 4v6 M15 14v6', run: 'M7 4l12 8-12 8z', db: 'M4 6c0-2 16-2 16 0v12c0 2-16 2-16 0z M4 6c0 2 16 2 16 0 M4 12c0 2 16 2 16 0',
      stack: 'M12 3l9 5-9 5-9-5z M3 13l9 5 9-5', grid: 'M4 4h6v6H4z M14 4h6v6h-6z M4 14h6v6H4z M14 14h6v6h-6z', dots: 'M6 6h.01 M12 9h.01 M18 6h.01 M8 15h.01 M16 17h.01',
      chart: 'M4 20V4 M4 20h16 M8 16l4-5 3 3 5-7', table: 'M3 5h18v14H3z M3 10h18 M9 5v14', export: 'M12 3v12 M7 8l5-5 5 5 M5 21h14',
      slider: 'M4 8h10 M18 8h2 M4 16h2 M10 16h10 M16 6v4 M8 14v4', sweep: 'M3 12c3-8 6-8 9 0s6 8 9 0', folder: 'M3 6h6l2 2h10v11H3z',
      study: 'M9 3h6 M10 3v6l-5 9h14l-5-9V3', result: 'M4 20V10 M10 20V4 M16 20v-7', plus: 'M12 5v14 M5 12h14', check: 'M5 12l4 4 10-10',
      py: 'M8 8l-4 4 4 4 M16 8l4 4-4 4 M14 5l-4 14', hook: 'M12 3v10a4 4 0 1 1-4-4', bc: 'M4 4v16 M4 8l-2 2 M4 13l-2 2 M4 18l-2 2 M8 12h12'
    };

    const PH = { pre: 'Preprocessing', solve: 'Solve', post: 'Postprocessing', dev: 'Developer' };
    const stepDefs = [['1', 'Geometry and physics', 'pre'], ['2', 'Snapshots', 'solve'], ['3', 'Basis', 'solve'], ['4', 'Hyper-reduction (optional)', 'solve'], ['5', 'Online query', 'solve'], ['6', 'Results', 'post'], ['fx', 'Python functions', 'dev']];
    const STEP_HELP = ['Define the problem: mesh, parameters, properties and weak forms (the problem folder).',
      'Solve the full model at sampled parameters (fixed sample or greedy). These snapshots train the ROM.',
      'Compress the snapshots into a few POD modes.', 'Optional: assemble the reduced system on a few elements or points (ECSW, ECM, DEIM, GNAT).',
      'Solve the ROM at new parameter values.', 'Evaluate the ROM against the full model on held-out test runs.',
      'The Python functions of the problem files and the hook points scikit-rom calls.'];
    const PHASE_HELP = { pre: 'Stage 1: the problem definition.', solve: 'Stages 2–5: snapshots, basis, hyper-reduction and online query.', post: 'Stage 6: ROM accuracy and speed-up.', dev: 'Python functions and hooks.' };
    const curPhase = stepDefs[st.stage][2];
    const steps = stepDefs.map((d, i) => {
      const skip = i === 3 && noHR, on = i === st.stage, done = !skip && !!([STG.mesh, STG.fom, STG.basis, samplingFor(st.method), STG.query, noHR ? STG.rom : methodResults[st.method]][i]), first = i === 0 || stepDefs[i - 1][2] !== d[2], py = d[2] === 'dev';
      return { n: skip ? '-' : d[0], name: d[1], help: STEP_HELP[i], go: () => set({ stage: i }), showPhase: first, sep: first && i > 0, phase: PH[d[2]],
        phaseStyle: 'font-size: 11.5px; font-weight: 600; color: ' + (d[2] === curPhase ? A : '#8b949e') + '; margin-right: 4px; white-space: nowrap',
        style: 'border: 1px solid ' + (on ? '#d9dee4' : 'transparent') + '; background: ' + (on ? '#eef1f4' : 'none') + '; padding: 5px 9px; border-radius: 6px; display: flex; align-items: center; gap: 6px; color: ' + (on ? '#1f2328' : '#5f6872') + '; white-space: nowrap; flex: none',
        nStyle: 'min-width: 20px; height: 20px; padding: 0 3px; box-sizing: border-box; border-radius: ' + (py ? '5px' : '50%') + '; display: inline-grid; place-items: center; font-size: 12px; font-weight: 600; background: ' + (py ? PY : done ? '#1a7f37' : '#eef1f4') + '; color: ' + (py || done ? '#fff' : '#5f6872') };
    });
    const firstOf = { pre: 0, solve: 1, post: 5, dev: 6 };
    const phaseTabs = ['pre', 'solve', 'post', 'dev'].map((p) => ({ name: PH[p], help: PHASE_HELP[p], go: () => set({ stage: firstOf[p] }),
      style: 'border: 0; background: none; padding: 7px 14px; cursor: pointer; font-size: 13px; border-bottom: 2px solid ' + (p === curPhase ? A : 'transparent') + '; color: ' + (p === curPhase ? '#1f2328' : '#5f6872') + '; font-weight: ' + (p === curPhase ? '600' : '400') }));

    const M = [
      { id: 'none', name: 'None (Galerkin only)', desc: 'Assemble over the full mesh and project to the reduced basis.' },
      { id: 'ecsw', name: 'ECSW', desc: 'Energy-conserving sampling and weighting with positive element weights.' },
      { id: 'ecm', name: 'ECM', desc: 'Empirical cubature with positive quadrature weights.' },
      { id: 'deim', name: 'DEIM / S-OPT', desc: 'Interpolates the nonlinear term at selected DOFs.' },
      { id: 'gnat', name: 'GNAT', desc: 'Gappy-POD least-squares fit of the sampled residual and Jacobian.' }
    ];
    M.forEach((m) => { if (m.id !== 'none' && !PB.hyper_implemented[m.id]) { m.na = true; m.name += ' (not in this problem)';
      m.desc = PB.name + '/problem_def.py does not implement hyper_rom_solver_' + m.id + ', so scikit-rom cannot run it for this problem. ' + m.desc; } });
    const cur = M.find((m) => m.id === st.method) || M[0];
    const queryMethod = M.find((m) => m.id === st.onlineMethod && !m.na && (m.id === 'none' || trainedFor(m.id)))?.id || 'none';
    const queryModelName = (queryMethod === 'none' ? 'Galerkin' : queryMethod.toUpperCase()) + ' ROM';
    // worker._residual_indicator exists only for linear stationary problems (equation type "linear")
    const residOK = SD0 && SD0.equation ? SD0.equation.type === 'linear' : ['linear', 'skfem solve (condense)'].includes(PB.solver);
    const queryEstimator = queryMethod !== 'none' ? 'off' : !residOK && ['resid', 'both'].includes(st.est) ? 'off' : st.est;
    const evaluationLabel = (m) => 'Evaluate ' + (m.id === 'none' ? 'Galerkin' : m.id.toUpperCase()) + ' ROM';
    const resultAction = evaluationLabel(cur);
    const evaluationBlocker = (m) => {
      if (!PB.study) return 'Open a study to evaluate a ROM.';
      if (m.na) return m.id.toUpperCase() + ' is unavailable for this study.';
      if (!STG.fom) return 'Generate full-model snapshots before evaluating a ROM.';
      if (!(STG.split || STG.fom).test_mask?.some(Boolean)) return 'Set aside held-out test runs before evaluating a ROM.';
      if (!STG.basis) return 'Compute the reduced basis before evaluating a ROM.';
      if (m.id !== 'none' && !trainedFor(m.id)) return 'Train ' + m.id.toUpperCase() + ' in Hyper-reduction before evaluating it.';
      return window.STUDIO?.runningFor?.(PB.study) ? 'Evaluation is available when the current job finishes.' : '';
    };
    const evaluationNote = id === 'results' ? evaluationBlocker(cur) : '';
    const evaluate = (m) => {
      if (evaluationBlocker(m)) return;
      const galerkin = m.id === 'none';
      window.STUDIO.run(PB.study, galerkin ? 'rom' : 'evaluate_hyper', galerkin ? {} : { method: m.id });
      set({ method: m.id, tab: 'msg', savedPlot: '', savedGfx: '' });
    };
    const canBenchmarkSampling = PB.boundary_cubature && ['ecsw', 'ecm'].includes(cur.id);

    const H = ph.hooks;
    const byFile = (f) => H.find((h) => h.file === f && (f !== 'domain.py' || h.name === 'domain_'));
    const HP = [['after_mesh', 'After the mesh is built', 'pre', 0, 'mesh, basis, problem'], ['after_snapshot', 'After each snapshot', 'solve', 1, 'index, param, solution, seconds, problem'],
      ['after_basis', 'After the basis is built', 'solve', 2, 'V, singular_values, n_modes'], ['after_hyperreduction', 'After hyper-reduction training', 'solve', 3, 'method, data'],
      ['after_online', 'After an online query', 'solve', 4, 'param, solution, seconds'], ['after_results', 'After Evaluate ROM', 'post', 5, 'metrics, rom'],
      ['derived_quantities', 'Derived quantities, FOM vs ROM (Evaluate ROM, online query)', 'post', 5, 'u, domain, mu -> {name: scalar or array}']];
    const hpOf = (n) => HP.find((h) => h[0] === n);
    const F = H.map((h, i) => { const hp = hpOf(h.name);
      return Object.assign({}, h, { id: 'h' + i, phase: hp ? hp[2] : h.file === 'params.py' ? 'solve' : 'pre', stage: hp ? hp[3] : h.file === 'params.py' ? 1 : 0, slot: hp ? hp[1] + ' (hook)' : h.slot }); });
    const NOFN = { id: 'h0', name: '(no Python functions)', sig: '', slot: '', file: '', kind: '', phase: 'pre', stage: 0, code: '# No Python functions were found in the problem files yet.' };
    const fnOf = (fid) => F.find((f) => f.id === fid);
    const curFn = fnOf(st.fn) || F[0] || NOFN;
    const HOOKSRC = (window.STUDIO && window.STUDIO.studies[PB.study] && window.STUDIO.studies[PB.study].hooks) || '';
    const hookDefs = (HOOKSRC.match(/^def\s+(after_\w+|derived_quantities)\b/gm) || []).map((s) => s.replace(/^def\s+/, ''));
    const hookOn = (n) => hookDefs.indexOf(n) >= 0;
    const slots = HP.filter((h) => h[3] === st.stage).map((h) => { const on = hookOn(h[0]);
      return { name: h[1], fn: on ? h[0] + '(' + h[4] + ')' : 'not defined (' + h[0] + ')', fnStyle: 'font-family: Consolas, monospace; font-size: 12px; overflow-wrap: anywhere; color: ' + (on ? PY : '#8b949e'),
        btn: on ? 'Edit' : 'Add', go: () => set({ stage: 0, pfile: 'solver', tab: 'code' }) }; });

    const ACT = { load_domain: 'mesh', 'Run all': 'fom', Resume: 'fom', 'Run full model': 'fom', 'Recompute all': 'fom', 'Compute SVD': 'basis', Train: 'hyper', Solve: 'query', Sweep: 'sweep', 'Verify sweep': 'sweep', 'Learning curve': 'learn', Check: 'check', 'HTML report': 'export', VTU: 'export', 'All runs': 'export', Notebook: 'export', HDF5: 'export', ParaView: 'export', NPZ: 'export', 'Evaluate ROM': 'rom', 'Apply split': 'split', 'Run greedy': 'greedy' };
    const queryColumns = ph.params.filter((q) => !q.none);
    const defaultPoint = queryColumns.map((q) => String(+lerp(0.5, q.min, q.max).toPrecision(12)));
    const querySchema = JSON.stringify(queryColumns.map((q) => q.l));
    const storedTable = st.queryTables?.[physKey];
    const queryTable = storedTable?.schema === querySchema ? storedTable : { schema: querySchema, rows: [defaultPoint], selected: 0, notice: '' };
    const updateQueryTable = (change) => {
      const tables = this.state?.queryTables || {};
      const latest = tables[physKey];
      this.setState({ queryTables: { ...tables, [physKey]: { ...(latest?.schema === querySchema ? latest : queryTable), ...change } } });
    };
    const numericCell = (value) => /^[+-]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?$/i.test(value.trim()) && Number.isFinite(Number(value));
    const validPoint = (row) => Array.isArray(row) && row.length === queryColumns.length && row.every((v) => numericCell(String(v ?? '')));
    const queryFomFlags = queryTable.rows.map((_, i) => !!queryTable.fomRows?.[i]);
    const activePoint = queryTable.rows[queryTable.selected];
    const queryMu = () => (validPoint(activePoint) ? activePoint : defaultPoint).map(Number);
    const queryInputError = (batch) => batch && !queryTable.rows.every(validPoint) ? 'Enter a number in every cell before solving the table.'
      : !validPoint(activePoint) ? 'Enter a number in every cell of the selected row.' : '';
    const runOnline = (name) => {
      const stage = ACT[name], error = queryInputError(name === 'Solve');
      if (error) return updateQueryTable({ notice: error });
      window.STUDIO.run(PB.study, stage, stageOpts(stage, name));
      set({ tab: 'msg' });
    };
    const splitMethod = { random: 'random', strat: 'stratified', extrap: 'extrapolation', time: 'ordered', kfold: 'random' };
    const SD = PB.study && window.STUDIO && window.STUDIO.studies[PB.study];
    const RUN = (SD && SD.run) || CFG.run || {}, ROMC = (SD && SD.rom) || CFG.rom || {};
    if (SD && Number(ROMC.tolerance) > 0) st.tol = Math.max(2, Math.min(14, Math.round(-Math.log10(Number(ROMC.tolerance)))));
    const EC_TOL = Number(st.ecTol) > 0 && Number(st.ecTol) < 1 ? Number(st.ecTol) : 1e-4;
    // first or second order in time; nonlinear second order only with damping (an undamped study dissipates nothing,
    // so the energy budget has nothing to converge on)
    const ecDamped = (d) => !!(d && (Number(d.mass) || Number(d.stiffness)));
    const ecOK = !!(SD && SD.equation && (SD.equation.type === 'dynamic' || SD.equation.type === 'transient'
      || (SD.equation.type === 'nonlinear_dynamic' && ecDamped(SD.equation.damping))));
    if (st.msel === 'ec' && !ecOK) st.msel = 'tol';
    if (st.bplot === 'ec' && !ecOK) st.bplot = 'sv';
    // training points table (Snapshots > 1, listed points): the cells as typed are a draft; the study keeps the last
    // complete list (sampling.points), so params.py, the checks and the parameter plot always see valid numbers
    const listBase = JSON.stringify((SD && SD.sampling && SD.sampling.points) || []);
    // the stored list as table cells, one per parameter: a list saved before the parameters changed (one added or
    // removed) has rows of another width; those rows are shown to be filled in again, never drawn as they are
    const draftOf = () => {
      const raw = JSON.parse(listBase), stored = Array.isArray(raw) ? raw : [];
      const rows = stored.map((r) => Array.isArray(r) && r.length === queryColumns.length ? r.map((v) => v == null ? '' : String(v)) : queryColumns.map(() => ''));
      const kept = rows.map(validPoint), off = kept.map((ok, i) => ok ? 0 : i + 1).filter(Boolean);
      return { study: PB.study, base: listBase, schema: querySchema, rows, kept, kbase: JSON.stringify(rows.filter(validPoint).map((r) => r.map(Number))),
        notice: off.length ? (off.length === 1 ? 'Row ' + off[0] + ' does' : 'Rows ' + off.slice(0, 8).join(', ') + ' do') + ' not have one number per parameter ('
          + queryColumns.map((q) => q.l).join(', ') + '). Fill in the empty cells or remove the row(s).' : '' };
    };
    const trainDraft = st.trainDraft && st.trainDraft.study === PB.study && st.trainDraft.base === listBase && st.trainDraft.schema === querySchema
      ? st.trainDraft : draftOf();
    // complete rows go to the study; a row being retyped keeps its last complete value, a new row waits until complete
    const prevByRow = (d) => { const base = JSON.parse(d.kbase || d.base); let n = 0; return (d.kept || []).map((on) => on ? base[n++] ?? null : null); };
    const commitTrain = (rows, notice, prev = prevByRow(trainDraft)) => {
      const open = rows.map((r, i) => validPoint(r) ? 0 : i + 1).filter(Boolean);
      const kept = rows.map((r, i) => validPoint(r) || prev[i] != null);      // rows that are in the study's list
      const pts = rows.map((r, i) => validPoint(r) ? r.map(Number) : prev[i]).filter((r) => r != null);
      if (!pts.length) return set({ trainDraft: Object.assign({}, trainDraft, { rows, notice: 'Enter at least one complete row: the runs keep the last complete list until then.' }) });
      const base = JSON.stringify(pts);
      if (SD && base !== listBase) window.STUDIO.edit(PB.study, () => { SD.sampling = SD.sampling || {}; SD.sampling.points = pts; });
      set({ trainDraft: { study: PB.study, base, schema: querySchema, rows, kept,
        notice: open.length ? (open.length === 1 ? 'Row ' + open[0] + ' is' : 'Rows ' + open.join(', ') + ' are') + ' not complete: ' + (open.every((i) => kept[i - 1]) ? 'the runs keep the last complete values' : 'a new row joins the runs') + ' until every cell has a number.' : notice || '' } });
    };
    const SMPd = (SD && SD.sampling) || {};
    // listed points (Snapshots > 1: table or CSV) replace the sampler for the fixed sample only; greedy never reads them.
    // They are always one pool cut by the shares below (codegen.normalize sets the split design), so the
    // training / validation / test counts shown here are the ones the runs get
    const useList = !!SMPd.use_points && !greedy, LISTED = useList ? (SMPd.points || []) : null;
    const isSplitD = SMPd.design === 'split' || useList;
    const SPLS = Object.assign({ train: 0.6, val: 0.2, test: 0.2, method: 'random' }, SMPd.split || {});
    // [train, val, test] runs of n as skrom.workflow.train_val_test_split counts them (a share above zero keeps a run)
    const splitCounts = (n, val, test) => { let v = Math.round(n * val), t = Math.round(n * test);
      if (test > 0 && !t && n - v >= 2) t = 1; if (val > 0 && !v && n - t >= 2) v = 1; return [n - v - t, v, t]; };
    const perSet = useList ? Math.max(1, LISTED.length) : Math.max(1, parseInt(RUN.n_snapshots, 10) || 16);
    const planned = useList ? perSet : isSplitD ? Math.max(3, parseInt(RUN.n_runs, 10) || 2 * perSet) : 2 * perSet;
    const runArg = useList ? perSet : isSplitD ? planned : perSet;          // what parameters(N) is called with
    if (isSplitD) { st.trainPct = Math.round(SPLS.train * 100); st.valPct = Math.round(SPLS.val * 100);
      st.split = { random: 'random', stratified: 'strat', extrapolation: 'extrap' }[SPLS.method] || 'random'; }
    const editSplit = (ch) => { if (SD) window.STUDIO.edit(PB.study, () => { SD.sampling = SD.sampling || {}; SD.sampling.design = 'split';
      const o = Object.assign({}, SPLS, SD.sampling.split || {}, ch), r2 = (x) => Math.round(x * 100) / 100;   // the share just moved wins
      if (o.train + o.val > 0.95) { if ('val' in ch) o.train = r2(0.95 - o.val); else o.val = r2(0.95 - o.train); }
      o.test = Math.round((1 - o.train - o.val) * 100) / 100; SD.sampling.split = o; }); };
    // the sampler buttons show and set the study's sampler (params.py); Greedy is the separate residual_greedy mode
    const SMPL = { generate_sobol: 'Sobol', generate_lhs: 'Latin hyp.', python: 'Python', generate_gaussian_samples: 'Gaussian' };
    if (SD) st.sampler = SMPL[(SD.sampling || {}).sampler || 'generate_sobol'] || 'Sobol';
    const setStrategy = (g) => { if (SD) window.STUDIO.edit(PB.study, () => { SD.sampling = SD.sampling || {}; SD.sampling.strategy = g ? 'greedy' : 'fixed'; }); set({ splot: g ? 'greedy' : 'space' }); };
    const setSampler = (n) => { if (!SD) return set({ sampler: n });
      const v = { Sobol: 'generate_sobol', 'Latin hyp.': 'generate_lhs', Gaussian: 'generate_gaussian_samples', Python: 'python' }[n];
      window.STUDIO.edit(PB.study, () => { SD.sampling = SD.sampling || {}; SD.sampling.sampler = v; }); set({ sampler: n }); };
    const TGT = Number(st.tgt) > 0 ? Number(st.tgt) : 1e-3, tgtTxt = TGT.toExponential(0).replace('e-', 'e-');
    const setTgt = (e) => { const v = Number(e.target.value); if (v > 0 && v < 1) set({ tgt: v }); else set({ _t: Date.now() }); };   // parameters(): N_snap training + N_snap test samples
    const stageOpts = (stage, name) => stage === 'fom' ? { n_snapshots: runArg, force: name === 'Recompute all', parallel: !!RUN.parallel, workers: RUN.workers || null, mode: RUN.mode || 'auto' }
      : stage === 'basis' ? { tolerance: SD && Number(ROMC.tolerance) > 0 ? Number(ROMC.tolerance) : Math.pow(10, -st.tol), centering: ROMC.reference || 'mean', extra_modes: st.msel === 'n' ? 0 : (ROMC.extra_modes || 0), algorithm: ROMC.algorithm || 'svd',
        inner_product: ROMC.inner_product || 'euclidean', selection: { tol: 'tol', n: 'n', val: 'val', elbow: '1se', ec: 'energy' }[st.msel] || 'tol', energy_tol: EC_TOL,
        n_modes: st.msel === 'n' ? Math.max(1, parseInt(ROMC.n_modes, 10) || 1) : null }
      : stage === 'learn' ? { tolerance: Math.pow(10, -st.tol) }
      : stage === 'export' ? (name === 'HTML report' ? { kind: 'report', sweep: !!(STG.sweep && st.rpSweep), fields: st.rpFields !== false } : { kind: { VTU: 'vtk', 'All runs': 'paraview', ParaView: 'query', NPZ: 'query_npz', Notebook: 'notebook', HDF5: 'hdf5' }[name] })
      : stage === 'hyper' ? Object.assign({ method: st.method }, (((SD && SD.hyper) || CFG.hyper || {})[st.method]) || {})
      : stage === 'split' ? { method: splitMethod[st.split] || 'random', val_fraction: st.valPct / 100, test_fraction: Math.max(0.05, (100 - st.trainPct - st.valPct) / 100), seed: Number(SMPd.train_seed) || 0 }
      : stage === 'greedy' ? { workers: SG.workers ?? (RUN.parallel ? RUN.workers : null), sampler: SMPd.sampler || 'generate_sobol', seed: Number(SMPd.train_seed) || 0, fresh_pool: SG.fresh_pool !== false,
        n_test: SG.n_test !== undefined ? Math.max(0, parseInt(SG.n_test, 10) || 0) : 4,
        tol: Math.pow(10, -st.gTgt), max_iter: gRuns, n_candidates: Math.max(4, parseInt(st.gPool, 10) || 2 * N), modes_per_step: Math.max(1, parseInt(st.gBatch, 10) || 1) }
      : stage === 'query' ? { points: queryTable.rows.map((r) => r.map(Number)), preview: queryTable.selected, verify_rows: queryFomFlags, method: queryMethod, estimator: queryEstimator }
      : stage === 'sweep' ? { mu: queryMu(), index: 0, n: 15, verify: name === 'Verify sweep', method: queryMethod, estimator: queryEstimator } : {};
    const act = (name, go) => (name === 'Train' && (noHR || cur.na) ? () => { window.STUDIO.push(cur.na ? cur.id.toUpperCase() + ' is not implemented in this problem; pick another method.' : 'Pick a hyper-reduction method first (ECSW, ECM, DEIM or GNAT).', 'color: #9a6700'); set({ tab: 'msg' }); } : ['query', 'sweep'].includes(ACT[name]) ? () => runOnline(name) : ACT[name] ? () => { window.STUDIO.run(PB.study, ACT[name], stageOpts(ACT[name], name)); set({ tab: 'msg' }); } : go);
    const rb = (name, icon, on, go) => ({ name, icon: ICON[icon], ic: on ? '#fff' : (icon === 'py' || icon === 'hook' ? PY : A), go: act(name, go) || (() => window.STUDIO.push(name + ' has no action here.', 'color: #9a6700')),
      style: 'display: flex; flex-direction: column; align-items: center; gap: 2px; min-width: 62px; padding: 4px 6px; border-radius: 6px; font-size: 12px; cursor: pointer; border: 1px solid ' + (on ? A : 'transparent') + '; background: ' + (on ? A : 'transparent') + '; color: ' + (on ? '#fff' : '#1f2328') });
    const DATA = PB.data || {};
    // a POST to the studio server; failures go to Messages, scrolled into view, and an outdated server says so
    const apiPost = (path, body, label, ok) => {
      const fail = (m) => { window.STUDIO.push(label + ': ' + m, 'color: #b3261e'); set({ tab: 'msg' });
        setTimeout(() => { const s = [...document.querySelectorAll('section span')].filter((x) => x.textContent.indexOf(label + ':') === 0).pop(); if (s) s.scrollIntoView({ block: 'center', behavior: 'smooth' }); }, 150); };
      fetch('/api/study/' + PB.study + path, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body || {}) })
        .then((r) => r.json().catch(() => ({ error: 'HTTP ' + r.status })).then((j) => ({ s: r.status, j })))
        .then(({ s, j }) => s === 404 && j.error === 'unknown endpoint'
          ? fail('this studio server is older than this button. Close the studio and start it again (run_studio.bat).')
          : j.error ? fail(j.error) : ok(j))
        .catch((e) => fail(e.message)); };
    const clearData = (what, question) => { if (!window.confirm(question)) return;
      apiPost('/clear', { what }, 'Clear failed', (j) => {
        window.STUDIO.push('removed: ' + (j.removed.length ? j.removed.join(', ') : 'nothing to remove'), 'color: #1f5f8b');
        window.STUDIO.run(PB.study, 'record', {}, true); }); set({ tab: 'msg' }); };
    const editHooks = () => set({ stage: 0, pfile: 'solver', tab: 'code' });
    const checkHooks = () => { window.STUDIO.run(PB.study, 'check', {}); set({ tab: 'msg', tested: true }); };
    const hookNames = hookDefs;
    const pyGroup = { name: 'Python', items: [rb('Hooks', 'hook', false, () => set({ stage: 6 })), rb('Edit hooks', 'py', false, () => editHooks())] };
    // the problem files in build order (problem_def.py reads the others): toolbar, panel tabs and model tree all use it
    const PFILES = [['domain', 'domain.py', 'mesh', 'domain.py'], ['params', 'params.py', 'param', 'params.py'], ['properties', 'properties.py', 'stack', 'properties.py'],
      ['forms', 'Weak forms & boundary integrals', 'phys', 'Weak forms'], ['solver', 'problem_def.py', 'study', 'problem_def'], ['hyper', 'hyper-reduction solvers', 'grid', 'hyper solvers']];
    const R = {
      problem: [{ name: 'Problem folder', items: [rb('Open', 'folder', false, () => window.STUDIO_UI.picker('open', pickStudy)), rb('New study', 'plus', false, () => window.STUDIO_UI.picker('new', pickStudy))] },
        { name: 'Files', items: PFILES.map((x) => rb(x[3], x[2], st.pfile === x[0], () => set({ pfile: x[0] }))) },
        { name: 'scikit-fem', items: [rb('Check', 'check'), rb('load_domain', 'run', false, () => set({ computed: 'load_domain', tab: 'msg' })), rb('Mesh view', 'grid', st.view === 'mesh', () => set({ view: st.view === 'mesh' ? 'field' : 'mesh' }))] }, pyGroup],
      snap: [{ name: 'Full model', items: greedy ? [rb('Run greedy', 'run')] : [rb('Run full model', 'run'), rb('Recompute all', 'sweep')] }, { name: 'ParaView', items: [rb('All runs', 'export')] }].concat(isSplitD ? [] : [{ name: 'Sets', items: [rb('Apply split', 'grid')] }]).concat([pyGroup]),
      basis: [{ name: 'POD', items: [rb('Compute SVD', 'run'), rb('Learning curve', 'chart')] }, { name: 'Show', items: [rb('Modes', 'stack', st.view === 'field', () => set({ view: 'field' })), rb('Mesh', 'mesh', st.view === 'mesh', () => set({ view: 'mesh' }))] }, pyGroup],
      hyper: [{ name: 'Method', items: M.map((m) => ({ ...rb(m.name.split(' ')[0], 'grid', m.id === st.method, () => { if (!m.na) set({ method: m.id }); }), disabled: !!m.na, title: m.na ? m.desc : m.name })) },
        // Train reuses a model already trained on the same basis, runs and options (studio/hyper_cache); this forces a new fit
        { name: 'Model', items: [{ ...rb('Train again', 'run', false, () => {
          if (noHR || cur.na) return;
          window.STUDIO.run(PB.study, 'hyper', Object.assign(stageOpts('hyper', 'Train'), { retrain: true })); set({ tab: 'msg' });
        }), disabled: noHR || !!cur.na, title: 'Train always reuses a stored model fitted on the same basis, runs and options. This fits it again.' }] }, pyGroup],
      online: [{ name: 'Query', items: [rb('Solve', 'run'), rb('Sweep', 'sweep')] }, { name: 'Error', items: [rb('Verify sweep', 'check')] }, { name: 'Export', items: [rb('ParaView', 'export'), rb('NPZ', 'export')] }, pyGroup],
      results: [
        { name: 'Evaluate', items: M.filter((method) => !method.na).map((method) => {
          const name = evaluationLabel(method), blocker = evaluationBlocker(method);
          return { ...rb(name, 'run', method.id === st.method, () => evaluate(method)), disabled: !!blocker, title: blocker || name };
        }) },
        ...(canBenchmarkSampling ? [{ name: 'Timing', items: [{
          ...rb('Benchmark sampling', 'sweep', false, () => {
            if (evaluationBlocker(cur)) return;
            window.STUDIO.run(PB.study, 'benchmark_sampling', { method: cur.id });
            set({ tab: 'msg' });
          }),
          disabled: !!evaluationNote, title: evaluationNote || 'Time full and sampled quadrature three times per held-out point',
        }] }] : []),
        { name: 'ROM quality', items: [['report', 'Report', 'table'], ['parity', 'Parity', 'chart'], ['dist', 'Error dist.', 'chart'], ['speed', 'Speed-up', 'chart'], ['param', 'Per param', 'result']].concat(isTr ? [['time', 'Over time', 'sweep']] : []).concat([['cmp', 'Compare', 'table'], ['exp', 'Experiments', 'table']]).map((r) => rb(r[1], r[2], st.rtab === r[0], () => set({ rtab: r[0] }))) },
        { name: 'Export', items: [rb('HTML report', 'export'), rb('VTU', 'export'), rb('All runs', 'export'), rb('HDF5', 'db'), rb('Notebook', 'export')] }
      ],
      hooks: [{ name: 'Hooks', items: [rb('Edit hooks', 'py', false, () => editHooks()), rb('Check hooks', 'run', false, () => checkHooks())] }]
    };
    // Hover help and Search & Help (studio_help.js): what each ribbon command does, per stage, so a label
    // used on two stages (All runs, Notebook, Solve) gets the right text. The live title, when set, is shown first.
    const RHELP = {
      problem: { Open: 'Open another study, or register an existing studio problem folder.', 'New study': 'Create a new study from a template or a validation case.',
        'domain.py': 'Mesh and boundaries: load_domain() builds the scikit-fem mesh and basis.', 'params.py': 'The parameters μ: names, ranges and the sampler.',
        'properties.py': 'Material properties and coefficients, possibly depending on μ.', 'Weak forms': 'Bilinear and linear forms (skfem BilinearForm / LinearForm) and boundary integrals.',
        problem_def: 'problem_def.py: the problem class scikit-rom builds, its full-order solver and its hooks.', 'hyper solvers': 'hyper_rom_solver_ecsw / _ecm / _deim / _gnat of this problem.',
        Check: 'Quick end-to-end check: import the problem, build the domain, assemble every form at the parameter midpoint and, for a linear study, solve once.',
        load_domain: 'Build the mesh with load_domain() and show it with its boundaries.', 'Mesh view': 'Switch between the mesh and the solution field.' },
      snap: { 'Run full model': 'Solve the full model at every planned run not stored yet. Stored runs are loaded, not solved again.',
        'Recompute all': 'Solve the full model again at every run and replace the stored snapshots.',
        'Run greedy': 'skrom.workflow.residual_greedy: solve the full model where the residual error estimate is worst, until the target is met.',
        'All runs': 'Write every stored full-model run as ParaView files (results/).', 'Apply split': 'Assign the stored runs to training, validation and test with the chosen strategy.' },
      basis: { 'Compute SVD': 'POD: the SVD of the training snapshots gives the reduced basis.',
        'Learning curve': 'skrom.workflow.learning_curve: validation projection error as the training set grows. Needs validation runs.',
        Modes: 'Show the POD modes on the mesh.', Mesh: 'Show the mesh.' },
      hyper: { None: 'No hyper-reduction: assemble on the full mesh and project (Galerkin ROM).', ECSW: 'Energy-conserving sampling and weighting: a few elements with positive weights.',
        ECM: 'Empirical cubature: a few quadrature points with positive weights.', DEIM: 'DEIM / S-OPT: interpolate the nonlinear term at selected DOFs.',
        GNAT: 'Gappy-POD least-squares fit of the sampled residual and Jacobian.', 'Train again': 'Fit the method again, ignoring a stored fit on the same basis, runs and options.' },
      online: { Solve: 'Solve the reduced model at every row of the query table and save each result.',
        Sweep: 'Sweep the first parameter across its range through the selected row: ROM solutions, timings and the chosen error indicators.',
        'Verify sweep': 'Sweep, and also solve the full model at each point for the true error.',
        ParaView: 'Write the selected query result as ParaView files (results/).', NPZ: 'Write the selected query result as a NumPy .npz file (results/).' },
      results: { 'Benchmark sampling': 'Time full and sampled quadrature three times per held-out point.',
        Report: 'Accuracy report of the ROM on the test runs.', Parity: 'ROM against full model on the test runs; exact values lie on the diagonal.',
        'Error dist.': 'Distribution of the relative ROM error over the test runs.', 'Speed-up': 'Full-model time over ROM time, per test run.',
        'Per param': 'Relative ROM error against each parameter.', 'Over time': 'ROM error over the time steps.',
        Compare: 'Methods evaluated on the current basis and test set, side by side.', Experiments: 'Every ROM evaluation of this study.',
        'HTML report': 'skrom.workflow.export_report: a standalone HTML report with the plots.', VTU: 'Write the full, reduced and error fields of the test runs for ParaView.',
        'All runs': 'Write every stored full-model run as ParaView files (results/).', HDF5: 'Write the snapshots (and current ROM solutions) to results/*.h5.',
        Notebook: 'Write a Jupyter notebook that repeats this study with scikit-rom.' },
      hooks: { 'Edit hooks': 'Open problem_def.py to add or edit the after_* hook functions.', 'Check hooks': 'Build the problem and list which hooks are registered.' }
    };
    const COMMON_HELP = { Hooks: 'The hook points scikit-rom calls during a run (skrom.workflow.hooks).', 'Edit hooks': RHELP.hooks['Edit hooks'] };
    const helpOf = (sid, name) => RHELP[sid][name] || COMMON_HELP[name] || (/^Evaluate (\w+) ROM$/.test(name) ? 'Run the ' + name.split(' ')[1] + ' ROM on the held-out test runs and compare it with the full model.' : '');
    // copies: pyGroup and its buttons are shared by several stages, and each copy needs its own stage id
    Object.keys(R).forEach((sid) => { R[sid] = R[sid].map((g) => ({ ...g, items: g.items.map((b) => ({ ...b, help: helpOf(sid, b.name), hid: sid + ':' + g.name + ':' + b.name })) })); });
    window.STUDIO_HELP_INDEX = { commands: Object.keys(R).flatMap((sid) => R[sid].flatMap((g) => g.items.map((b) => ({ name: b.name, group: g.name, help: b.help || b.title || '', stage: IDS.indexOf(sid), hid: b.hid })))) };

    const FOM_ = STG.fom;
    const pfLabel = (PFILES.find((x) => x[0] === st.pfile) || PFILES[0])[1];
    const nodeSel = [pfLabel, 'Snapshots', 'Reduced basis', 'Hyper-reduction (optional)', 'Parameter query', '-', 'Python functions'];
    const node = (name, icon, lvl, stage, state, head, fn, rt) => {
      const on = stage === st.stage && !fn && (rt ? st.rtab === rt : name === nodeSel[st.stage]), py = state === 'py';
      return { name, help: 'In ' + stepDefs[stage][1] + '. Click to show it in Settings.', head: head || '', icon: ICON[icon], ic: on ? '#fff' : py ? PY : A, go: () => set(fn ? { stage: 6, fn } : rt ? { stage, rtab: rt } : { stage }),
        pad: 'width: ' + lvl * 14 + 'px; flex: none',
        style: 'width: 100%; display: flex; align-items: center; gap: 6px; padding: 4px 6px; border: 0; border-radius: 4px; font-size: 13px; cursor: pointer; background: ' + (on ? A : 'transparent') + '; color: ' + (on ? '#fff' : py ? PY : '#1f2328'),
        dot: 'width: 8px; height: 8px; flex: none; border-radius: ' + (py ? '2px' : '50%') + '; background: ' + (state === 'ok' ? '#1a7f37' : state === 'stale' ? '#e8b339' : py ? PY : 'transparent') };
    };
    const pnode = (pf, lvl) => { const x = PFILES.find((y) => y[0] === pf); const n = node(x[1], x[2], lvl, 0, ''); n.go = () => set({ stage: 0, pfile: pf }); return n; };
    const tree = [node(PB.rel, 'folder', 0, 0, STG.mesh ? 'ok' : '', 'Preprocessing'), pnode('domain', 1)];
    PB.boundaries.forEach((c) => { const n = node('boundary: ' + c, 'bc', 2, 0, ''); n.go = () => set({ stage: 0, pfile: 'domain' }); tree.push(n); });
    tree.push(pnode('params', 1));
    if (PB.files['properties.py']) tree.push(pnode('properties', 1));
    tree.push(pnode('forms', 1), pnode('solver', 1));
    tree.push(pnode('hyper', 1), node('ROM_data/ (' + PB.n_samples + ' snapshots)', 'db', 1, 1, FOM_ ? 'ok' : ''),
      node('Offline', 'study', 1, 1, '', 'Solve'), node('Snapshots', 'dots', 2, 1, FOM_ ? 'ok' : ''));
    if (greedy) tree.push(node('Greedy sampling', 'sweep', 3, 1, STG.greedy ? 'ok' : ''));
    tree.push(node('Reduced basis', 'stack', 2, 2, STG.basis ? 'ok' : ''), node('Hyper-reduction (optional)', 'grid', 2, 3, !noHR && samplingFor(st.method) ? 'ok' : ''),
      node('Online', 'study', 1, 4), node('Parameter query', 'slider', 2, 4, STG.query ? 'ok' : ''),
      node('Results', 'result', 1, 5, '', 'Postprocessing'), node('ROM quality evaluation', 'check', 2, 5, (noHR ? STG.rom : methodResults[st.method]) ? 'ok' : ''),
      node('Accuracy report', 'table', 3, 5, '', '', null, 'report'), node('Parity plot', 'chart', 3, 5, '', '', null, 'parity'), node('Error distribution', 'chart', 3, 5, '', '', null, 'dist'),
      node('Speed-up distribution', 'chart', 3, 5, '', '', null, 'speed'), node(isTr ? 'Error by parameter and step' : 'Error by test run', 'chart', 3, 5, '', '', null, 'param'));
    if (isTr) tree.push(node('Error over time', 'sweep', 3, 5, '', '', null, 'time'));
    tree.push(node('Method comparison', 'table', 3, 5, '', '', null, 'cmp'), node('Experiments', 'table', 3, 5, '', '', null, 'exp'));

    const seg = (on, wrap = false) => 'flex: 1 0 auto; border: 1px solid ' + (on ? A : '#c4cbd3') + '; border-radius: 6px; padding: 5px 10px; cursor: pointer; background: ' + (on ? A : '#fff') + '; color: ' + (on ? '#fff' : '#1f2328') +
      (wrap ? '; min-width: 0; white-space: normal; overflow-wrap: anywhere; line-height: 1.25' : '; white-space: nowrap');
    const setUseList = (on) => { if (!SD) return;
      window.STUDIO.edit(PB.study, () => { SD.sampling = SD.sampling || {}; SD.sampling.use_points = on;
        if (on) SD.sampling.design = 'split';                    // the listed points are cut by the shares of step 1
        if (on && !(SD.sampling.points || []).length) {         // start from the planned points (or the box centre), then edit
          const P0 = PLAN && !PLAN.error && PLAN.params ? PLAN.params : [queryColumns.map((q) => +lerp(0.5, q.min, q.max).toPrecision(12))];
          SD.sampling.points = P0.map((r) => r.map((v) => +Number(v).toPrecision(12))); } }); };
    const samplers = ['Sobol', 'Latin hyp.', 'Gaussian', 'Python'].map((name) => ({ name: name === 'Python' ? 'Python (my_sampler)' : name === 'Latin hyp.' ? 'Latin hypercube' : name, style: seg(st.sampler === name && !useList),
      go: () => { if (useList) setUseList(false); setSampler(name); } }))
      .concat(greedy ? [] : [{ name: 'Listed points (table / CSV)', style: seg(useList), go: () => setUseList(true) }]);
    const methodBtns = M.map((m) => ({ name: m.name, style: seg(m.id === st.method, true), go: () => { if (!m.na) set({ method: m.id }); }, disabled: !!m.na, title: m.na ? m.desc : m.name }));
    const fnRows = F.map((f) => { const sel = f.id === curFn.id;
      return { name: f.name + f.sig, slot: PH[f.phase] + ' · ' + f.slot, go: () => set({ fn: f.id, tested: false }), toggle: () => set({ fn: f.id, tested: false }),
        rowStyle: 'display: flex; align-items: center; gap: 8px; padding: 6px 8px; margin: 3px 0; border-radius: 6px; border: 1px solid ' + (sel ? PY : '#e3e7eb') + '; background: ' + (sel ? '#f4effc' : '#fff'),
        tTxt: f.file || '', tStyle: 'padding: 3px 8px; border-radius: 999px; font-size: 12px; border: 1px solid #c4cbd3; background: #fff; color: #5f6872; white-space: nowrap' }; });

    const FOM = STG.fom;
    const N = FOM ? FOM.n_samples : planned, SEED = 0;
    const SPLITS = [
      { id: 'random', label: 'Random', adj: true, desc: 'Shuffle the sampled parameter points and cut them into three sets.' },
      { id: 'strat', label: 'Stratified over parameters', adj: true, desc: 'Each set covers the same range of every parameter, so no set sits in a corner by accident.' },
      { id: 'extrap', label: 'Extrapolation (hold out a corner)', adj: true, desc: 'Test points are taken from one corner of the parameter box. This measures how far the ROM can be pushed outside its training region.' }
    ];
    const curSplit = SPLITS.find((s) => s.id === st.split) || SPLITS[0];
    const isKF = false;
    const nTest0 = isKF ? Math.round(N * 0.2) : 0;
    let nVal = isKF ? Math.round((N - nTest0) / 5) : Math.round(N * st.valPct / 100);
    let nTrain = isKF ? N - nTest0 - nVal : Math.round(N * st.trainPct / 100);
    if (nTrain + nVal > N - 4) nTrain = N - 4 - nVal;
    let nTest = N - nTrain - nVal;
    const SPL = STG.split;
    const SMP = (SD && SD.sampling) || {};
    if (!FOM && !isKF) {                 // before the runs: the shares chosen in step 1, of the planned total
      if (isSplitD) [nTrain, nVal, nTest] = splitCounts(planned, SPLS.val, SPLS.test);
      else { const pct = SMP.design === 'pool' ? Number(SMP.train_percentage || 0.5) : 0.5;
        nTrain = SMP.design === 'pool' ? Math.round(planned * pct) : perSet; nVal = 0; nTest = planned - nTrain; } }
    // shares or total changed after the runs: the stored split is the old one until Run full model re-applies it (stored runs load)
    const greedyRuns = !!(FOM && FOM.greedy);           // runs written by the greedy loop: its own training / test sets
    const splitPending = isSplitD && FOM && !greedyRuns && !greedy && (FOM.n_samples !== planned || !SPL || !SPL.shares
      || Math.abs(SPL.shares.val_fraction - SPLS.val) > 1e-6 || Math.abs(SPL.shares.test_fraction - SPLS.test) > 1e-6 || SPL.shares.method !== SPLS.method);
    // planned points: params.py (sampler + split) run on the server for the study as edited, nothing solved; redone when they change
    const planKey = SD ? JSON.stringify([SD.parameters, SD.sampling, planned]) : '';
    window.STUDIO.plans = window.STUDIO.plans || {};
    const PLAN = window.STUDIO.plans[PB.study];
    const fetchPlan = (force) => {
      if (!planKey || (!force && PLAN && PLAN.key === planKey) || window.STUDIO.planBusy === planKey) return;
      const key = planKey, study = PB.study; window.STUDIO.planBusy = key;
      fetch('/api/study/' + study + '/samples', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(SD) })
        .then((r) => r.json().catch(() => ({ error: 'HTTP ' + r.status })).then((j) => ({ ok: r.ok, j })))
        .then(({ ok, j }) => { window.STUDIO.plans[study] = ok && !j.error ? Object.assign({ key }, j) : { key, error: j.error === 'unknown endpoint' ? 'this studio server is older than the page; restart it' : j.error || 'no answer' }; })
        .catch((e) => { window.STUDIO.plans[study] = { key, error: e.message }; })
        .finally(() => { window.STUDIO.planBusy = null; window.STUDIO.redraw(); }); };
    if ((id === 'snap' || id === 'problem') && !greedy && (!FOM || splitPending)) setTimeout(() => fetchPlan(false), 0);
    // the exact counts of the planned split (train_val_test_split rounds), once the preview has them
    const planCnt = PLAN && PLAN.key === planKey && !PLAN.error ? [PLAN.train, PLAN.val, PLAN.test].map((m) => m.filter(Boolean).length) : null;
    if (!FOM && planCnt) [nTrain, nVal, nTest] = planCnt;
    const tgtCnt = planCnt || splitCounts(planned, st.valPct / 100, Math.max(0, 100 - st.trainPct - st.valPct) / 100);   // the shares' run counts
    if (FOM) { const tm_ = (SPL || FOM).train_mask, te_ = (SPL || FOM).test_mask;
      nTrain = tm_.filter(Boolean).length; nVal = SPL ? SPL.val_mask.filter(Boolean).length : 0; nTest = te_.filter(Boolean).length; }
    const GIND = [
      { id: 'hier', label: 'Hierarchical (extra modes)', desc: 'Compare against a basis with a few more modes. No constant needed, but costs one extra reduced solve per candidate.' },
    ];
    const curGI = GIND[0];
    const gMax = Math.max(8, Math.min(200, parseInt(st.gPool, 10) || 2 * N));
    const gTgt = st.gTgt;
    const gRuns = Math.min(Math.max(4, st.gRuns), gMax);
    const nPool = 0;
    const GR = STG.greedy;
    const key = (i) => { const x = Math.sin((i + 1) * 12.9898 + SEED * 78.233) * 43758.5453; return x - Math.floor(x); };
    const setOf = [], rank = [];
    (() => {
      const idx = []; for (let i = 0; i < N; i++) idx.push(i);
      let order;
      if (st.split === 'extrap') order = idx.slice().sort((a, b) => (key(a) * 0.25 + a / N) - (key(b) * 0.25 + b / N));
      else if (st.split === 'strat') order = idx.slice().sort((a, b) => (a % 3) - (b % 3) || key(a) - key(b));
      else order = idx.slice().sort((a, b) => key(a) - key(b));
      order.forEach((v, r) => { rank[v] = r; setOf[v] = r < nTrain ? 0 : r < nTrain + nVal ? 1 : r < nTrain + nVal + nTest ? 2 : 3; });
    })();
    if (FOM) { const S_ = SPL || FOM; S_.train_mask.forEach((t, i) => { setOf[i] = t ? 0 : SPL && SPL.val_mask[i] ? 1 : S_.test_mask[i] ? 2 : 3; }); }
    const SETC = ['#1f5f8b', '#c4661f', '#1a7f37', '#c4cbd3'], SETN = ['Training', 'Validation', 'Test', 'Not sampled'];
    const RE = PB.svd && PB.svd.relative_error;
    const BS = STG.basis;
    const modeMax = BS ? BS.n_sel : 0;
    const modesTol = RE ? ((RE.findIndex((e) => e < Math.pow(10, -st.tol)) + 1) || RE.length) : modeMax;
    const selRule = { tol: 'tol', n: 'n', val: 'val', elbow: '1se', ec: 'energy' }[st.msel] || 'tol';
    const selApplied = !!BS && (BS.selection || 'tol') === selRule;
    const modes = st.msel === 'tol' ? modesTol : st.msel === 'n' ? Math.max(1, parseInt(ROMC.n_modes, 10) || 1) : modeMax;
    const modeN = Math.max(1, Math.min(st.mode, modeMax || 1));
    const nStats = BS ? BS.n_sel : modes;          // stats and colouring describe the stored basis, not the unapplied settings
    const liveTol = SD && Number(ROMC.tolerance) > 0 ? Number(ROMC.tolerance) : Math.pow(10, -st.tol);
    const ipEuclid = (ROMC.inner_product || 'euclidean') === 'euclidean';
    const basisPending = BS && BS.algorithm !== 'greedy' ? [
      st.msel === 'tol' && Number(BS.tolerance) > 0 && Math.abs(Math.log10(Number(BS.tolerance) / liveTol)) > 1e-6 ? 'tolerance ' + Number(BS.tolerance).toExponential(0) : '',
      (BS.centering || 'mean') !== (ROMC.reference || 'mean') ? 'centering "' + (BS.centering || 'mean') + '"' : '',
      ipEuclid && (BS.algorithm || 'svd') !== (ROMC.algorithm || 'svd') ? 'algorithm "' + (BS.algorithm || 'svd') + '"' : ''
    ].filter(Boolean) : [];
    const basisNote = basisPending.length ? 'The stored basis used ' + basisPending.join(', ') + '; press Compute SVD to apply the settings shown.' : '';
    const selName = (r, tol) => ({ tol: 'tolerance ' + Number(tol).toExponential(0), n: 'fixed number', val: 'lowest validation error', '1se': 'validation elbow', energy: 'energy closure' }[r] || r);

    const g = ph.geom, X0 = 70 + (600 - g.W) / 2, Y0 = 50 + (320 - g.H) / 2, dx = g.W / g.nx, dy = g.H / g.ny;
    const rainbow = [[0, 0, 160], [0, 110, 255], [0, 210, 230], [60, 220, 90], [235, 230, 0], [255, 130, 0], [200, 0, 0]];
    const diverg = [[33, 102, 172], [146, 197, 222], [247, 247, 247], [244, 165, 130], [178, 24, 43]];
    const cmap = (stops, v) => { const x = Math.max(0, Math.min(0.999, v >= 0 ? v : 0)) * (stops.length - 1), i = Math.floor(x), f = x - i;
      return 'rgb(' + stops[i].map((a, j) => Math.round(a + (stops[i + 1][j] - a) * f)).join(',') + ')'; };
    const halton = (i, b) => { let f = 1, r = 0; while (i > 0) { f /= b; r += f * (i % b); i = Math.floor(i / b); } return r; };
    const isRes = id === 'results';
    const HYR = noHR ? null : methodResults[cur.id];
    const HYM = noHR ? null : samplingFor(cur.id);
    // Training modes, the trainer's own options: ECSW svd=True + n_components, ECM n_components, DEIM / GNAT n_modes
    const hCub = !noHR && !cur.na && ['ecsw', 'ecm', 'deim', 'gnat'].indexOf(cur.id) >= 0;
    const hKey = cur.id === 'deim' || cur.id === 'gnat' ? 'n_modes' : 'n_components';
    const HSVD = hCub ? (STG.hyper_svd || {})[cur.id] : null;
    const hTrain = () => { SD.hyper = SD.hyper || {}; const h = SD.hyper[cur.id] = SD.hyper[cur.id] || {}; return (h.train = h.train || {}); };
    const HTR = ((((SD && SD.hyper) || CFG.hyper || {})[cur.id]) || {}).train || {};
    const hK = hCub && HTR[hKey] && (cur.id !== 'ecsw' || HTR.svd) ? parseInt(HTR[hKey], 10) || null : null;
    const hUncaptured = (SV) => { const tot = SV.reduce((a, s) => a + s * s, 0) || 1; let c = 0; return SV.map((s) => { c += s * s; return Math.max(0, 1 - c / tot); }); };
    const hyperFrames = (PB.hyper_frames_by || {})[cur.id] || (STG.hyper && STG.hyper.method === cur.id ? PB.hyper_frames : null) || [];
    const hyperName = noHR ? '' : cur.id.toUpperCase();
    const hasHyperFields = !!(HYR && hyperFrames.length);
    const resultModelName = noHR ? 'Galerkin ROM' : hyperName + ' ROM';
    const galerkinFieldNotice = STG.rom ? '' : 'Run Evaluate ROM to save the Galerkin fields.';
    const modelFieldNotice = noHR ? galerkinFieldNotice : hasHyperFields ? '' :
      trainedFor(cur.id) ? 'In Results, click Evaluate ' + hyperName + ' ROM to compute its fields.' :
        'In Hyper-reduction, select ' + hyperName + ' and click Train to save the model.';
    const resultViews = [
      { id: 'fom', label: 'Full model', kind: 'fom', title: 'Full model' },
      { id: 'solution', label: 'Reduced solution', kind: noHR ? 'rom' : 'hyper', title: resultModelName, notice: modelFieldNotice },
      { id: 'error', label: 'Error vs. full model', kind: noHR ? 'err' : 'herr', title: '|Full model − ' + resultModelName + '|', notice: modelFieldNotice },
      { id: 'hdiff', label: 'Difference from Galerkin', kind: 'hdiff', title: '|Galerkin ROM − ' + resultModelName + '|',
        notice: noHR ? 'Select a hyper-reduction method to compare its field with Galerkin.' : modelFieldNotice || galerkinFieldNotice },
      { id: 'side', label: 'Side by side', kind: 'side', title: 'Side by side · ' + resultModelName, notice: modelFieldNotice }
    ];
    const resultViewId = { rom: 'solution', hyper: 'solution', err: 'error', herr: 'error' }[st.rview] || st.rview;
    const resultView = resultViews.find((view) => view.id === resultViewId) || resultViews[0];
    const resultViewNotice = FOM && nTest ? resultView.notice : 'Run the full model with held-out samples to view the test fields.';
    const boundaryMethod = PB.boundary_cubature && (cur.id === 'ecsw' || cur.id === 'ecm');
    const boundarySampling = HYM?.metadata?.sampling_domain === 'boundary' ? HYM.metadata : null;
    const RES = HYR || (noHR ? STG.rom : null);
    const timingFor = (method, result) => STG.sampling_timing_by?.[method] || result?.sampling_timing;
    const samplingTiming = boundaryMethod ? timingFor(cur.id, RES) : null;
    const speedBaseline = boundaryMethod ? 'full-quadrature Galerkin' : 'stored full-model time';
    // Galerkin ROM and hyper-ROM side by side, both measured against the full model on the same test runs
    const HYC = HYR;
    const CMPB = STG.rom && HYC && HYC.rom_error_percent && HYC.rom_error_percent.length === STG.rom.rom_error_percent.length ? { g: STG.rom, h: HYC, hn: String(HYC.method || 'hyper').toUpperCase() + ' hyper-ROM' } : null;
    const CG = A, CH = '#2e8b57';
    const rel = [], spds = [];
    if (RES) {
      RES.rom_error_percent.forEach((e) => rel.push(Number.isFinite(e) ? e / 100 : NaN));
      const speed = boundaryMethod ? samplingTiming?.speed_up || [] : RES.speed_up;
      speed.forEach((v) => spds.push(Number.isFinite(v) ? v : NaN));
    }
    const knownRel = rel.filter(Number.isFinite);
    const nEval = RES ? rel.length : nTest;    // runs in the last evaluation; nTest stays the current split's count
    const trun = Math.max(1, Math.min(st.trun, nTest));
    const relRun = rel[trun - 1];
    const uS = Math.max(Math.abs(PB.vmin), Math.abs(PB.vmax)) || 1, uAbs = '';
    const ta = halton(trun * 3 + 1, 2), tb2 = halton(trun * 3 + 1, 3);
    const pa = id === 'snap' ? (st.snap * 0.414) % 1 : isRes ? ta : st.p1, pb = id === 'snap' ? (st.snap * 0.618) % 1 : isRes ? tb2 : st.p2;
    const modeF = (u, v) => { const m = ph.mode(modeN, u, v); return isNaN(m) ? ph.f(u, v, 0) : m; };

    const EST = [
      { id: 'hier', label: 'Hierarchical (extra modes)', desc: 'Compares two nested ROMs. The estimate can understate the error if both bases miss the same feature.' },
      { id: 'resid', label: 'Residual bound estimate', desc: 'Uses a numerical stability constant at the query point. Available for linear stationary problems. It can cost more than the full-model solve.' },
      { id: 'off', label: 'None (no indicator)', desc: 'Solves the ROM without computing an error indicator.' }
    ];
    const curEst = EST.find((x) => x.id === queryEstimator) || EST[0];
    const queryParams = queryMu();
    const queryFraction = (i) => {
      const p = queryColumns[i];
      return p && p.max !== p.min ? (queryParams[i] - p.min) / (p.max - p.min) : 0.5;
    };
    const parametersMatch = (stored, skip) => Array.isArray(stored) && stored.length === queryParams.length &&
      stored.every((v, i) => i === skip || v === queryParams[i]);
    const queryMatches = (r) => r && validPoint(activePoint) && (r.method || 'none') === queryMethod && parametersMatch(r.mu);
    const savedQueryRows = STG.query?.rows || [];
    const preferredRow = savedQueryRows[queryTable.selected];
    const queryRow = preferredRow?.field_file && queryMatches(preferredRow) ? queryTable.selected
      : savedQueryRows.findIndex((r) => r.field_file && queryMatches(r));
    const query = queryRow >= 0 ? savedQueryRows[queryRow] : queryMatches(STG.query) ? STG.query : null;
    const queryFrame = query && queryMatches(STG.query) ? PB.query_frame : null;
    const sweep = validPoint(activePoint) && STG.sweep && (STG.sweep.method || 'none') === queryMethod && parametersMatch(STG.sweep.base, STG.sweep.index) ? STG.sweep : null;
    const qOut = !!query && !query.inside;
    const estimatorKey = curEst.id === 'hier' ? 'indicator' : 'rel_bound_pct';
    const qVal = query && Number.isFinite(query[estimatorKey]) ? query[estimatorKey] : null;
    const measured = query && Number.isFinite(query.rel_error_pct) ? query.rel_error_pct : null;
    const absError = query && Number.isFinite(query.absolute_error) ? query.absolute_error : null;
    const estOn = queryEstimator !== 'off';
    const estimateName = curEst.id === 'hier' ? 'Hierarchical estimate' : 'Residual bound estimate';
    const missingEstimate = query && query.estimator && ![curEst.id, 'both'].includes(query.estimator)
      ? 'Press Solve to compute the selected indicator.'
      : curEst.id === 'hier' ? 'The hierarchical estimate requires at least two modes.'
        : query && query.bound_undefined || 'The residual bound estimate is unavailable for this query.';
    let bx0 = 1, bx1 = 0, by0 = 1, by1 = 0;
    for (let i = 1; i <= N; i++) if (setOf[i - 1] === 0) { let hx = halton(i, 2); if (st.sampler === 'Python') hx = hx * hx; const hy = halton(i, 3);
      bx0 = Math.min(bx0, hx); bx1 = Math.max(bx1, hx); by0 = Math.min(by0, hy); by1 = Math.max(by1, hy); }
    if (FOM) { bx0 = 1; bx1 = 0; by0 = 1; by1 = 0;
      FOM.params.forEach((p, i) => { if (setOf[i] !== 0) return; const nx_ = ph.params[0].none ? 0.5 : (p[0] - ph.params[0].min) / ((ph.params[0].max - ph.params[0].min) || 1);
        const ny_ = p.length > 1 && !ph.params[1].none ? (p[1] - ph.params[1].min) / ((ph.params[1].max - ph.params[1].min) || 1) : 0.5;
        bx0 = Math.min(bx0, nx_); bx1 = Math.max(bx1, nx_); by0 = Math.min(by0, ny_); by1 = Math.max(by1, ny_); }); }
    const inBox = (a, b) => (ph.params[0].none || (a >= bx0 && a <= bx1)) && (ph.params[1].none || (b >= by0 && b <= by1));
    const inRange = inBox(queryFraction(0), queryFraction(1));
    const selectedQueryIdx = queryTable.selected >= 0 ? queryTable.selected : 0;
    const selectedQueryRow = queryTable.rows[selectedQueryIdx];
    const selectedQueryMu = selectedQueryRow ? selectedQueryRow.map(Number) : [];
    const selectedQueryValid = selectedQueryRow ? validPoint(selectedQueryRow) : false;
    const selectedFomSaved = selectedQueryValid && (PB.query_fom_points || []).some((pt) => pt.length === selectedQueryMu.length && pt.every((v, j) => v === selectedQueryMu[j]));
    const curQView = st.qview || 'field';
    const qviews = [
      { id: 'field', name: 'Field', style: seg(curQView === 'field'), disabled: false, title: 'Show reduced solution field for the selected query row', go: () => set({ qview: 'field', savedGfx: '' }) },
      { id: 'side', name: 'Side by side', style: seg(curQView === 'side'), disabled: !query || !selectedFomSaved, title: selectedFomSaved ? 'Show Full Model, ROM, and |FOM - ROM| error side-by-side' : 'Tick Run in the FOM column and click Solve to enable side-by-side comparison', go: () => { if (selectedFomSaved) set({ qview: 'side', savedGfx: '' }); } }
    ];
    const qviewNotice = curQView === 'side' && !selectedFomSaved ? 'No full-model reference saved for this row. Tick Run in the FOM column and click Solve to compare.' : '';

    let mode = id === 'problem' ? 'mesh' : id === 'hyper' ? 'hyper' : id === 'basis' ? (st.view === 'mesh' ? 'mesh' : 'mode') : id === 'results' ? 'res' : 'field';
    if (st.view === 'mesh' && (id === 'snap' || id === 'online')) mode = 'mesh';
    const deform = false;
    const disp = () => [0, 0];
    const vx = [];
    for (let i = 0; i <= g.nx; i++) { vx.push([]); for (let j = 0; j <= g.ny; j++) { const u = i / g.nx, v = 1 - j / g.ny, d = disp(u, v); vx[i].push([X0 + i * dx + d[0], Y0 + j * dy + d[1], X0 + i * dx, Y0 + j * dy]); } }
    const cells = [];
    for (let i = 0; i < g.nx; i++) for (let j = 0; j < g.ny; j++) for (let t = 0; t < 2; t++) {
      const cx = (i + (t ? 2 : 1) / 3) / g.nx, cy = (j + (t ? 2 : 1) / 3) / g.ny;
      if (PB.plot === 'grid' && isNaN(ph.f(cx, 1 - cy, 0))) continue;   // outside the scikit-fem mesh (element_finder)
      cells.push([i, j, t, cx, cy]);
    }
    const picked = new Set();
    const activePoints = (PB.hyper_points_by || {})[cur.id] || (STG.hyper && STG.hyper.method === cur.id ? PB.hyper_points : null) || [];
    if (HYM && mode === 'hyper') activePoints.forEach((q) => { let b = 0, bd = Infinity; cells.forEach((c, i) => { const d = (c[3] - q[0]) ** 2 + (c[4] - q[1]) ** 2; if (d < bd) { bd = d; b = i; } }); picked.add(b); });
    const tris = [], ghost = [];
    const P = (q, k) => q[k].toFixed(1);
    if (id !== 'hooks') cells.forEach((c, idx) => {
      const [i, j, t, cx, cy] = c;
      const vs = t ? [vx[i + 1][j], vx[i + 1][j + 1], vx[i][j + 1]] : [vx[i][j], vx[i + 1][j], vx[i][j + 1]];
      let fill = '#ffffff', stroke = '#9aa4ae', sw = 0.5;
      if (mode === 'field') { const qv = id === 'online' && queryFrame ? ph.queryAt(cx, 1 - cy) : ph.f(cx, 1 - cy, pa, pb); fill = isNaN(qv) ? '#eef1f4' : cmap(rainbow, qv); stroke = fill; sw = 0.4; }
      if (mode === 'mesh') { fill = '#eef3f8'; stroke = '#eef3f8'; sw = 0.3; }
      if (mode === 'mode') { fill = cmap(diverg, modeF(cx, 1 - cy)); stroke = fill; sw = 0.4; }
      if (mode === 'err') { const e = ph.errAt(0, cx, 1 - cy); fill = isNaN(e) ? '#eef1f4' : cmap(rainbow, e); stroke = fill; sw = 0.4; }
      if (mode === 'res') { const kk = ph.shownIdx(trun);
        const hyp = ph.hypAt(hyperFrames, kk, cx, 1 - cy);
        const rv = resultView.kind;
        const fv = rv === 'err' ? ph.errAt(kk, cx, 1 - cy) : rv === 'rom' ? ph.romAt(kk, cx, 1 - cy) : rv === 'hyper' ? hyp
          : rv === 'herr' ? Math.abs(ph.fomAt(kk, cx, 1 - cy) - hyp) : rv === 'hdiff' ? Math.abs(ph.romAt(kk, cx, 1 - cy) - hyp) : ph.fomAt(kk, cx, 1 - cy);
        fill = isNaN(fv) ? '#eef1f4' : cmap(rainbow, fv);
        stroke = fill; sw = 0.4; }
      if (mode === 'hyper') { if (noHR) { fill = '#cfe0ee'; stroke = '#7fa6c4'; } else if (picked.has(idx)) { fill = A; stroke = '#163f5c'; sw = 0.8; } else { fill = '#eef1f4'; stroke = '#c4cbd3'; } }
      tris.push({ pts: vs.map((q) => P(q, 0) + ',' + P(q, 1)).join(' '), fill, stroke, sw });
      if (deform) ghost.push(vs.map((q) => P(q, 2) + ',' + P(q, 3)).join(' '));
    });

    const edges = [], arrows = [];
    const mx = (x) => (X0 + x * g.W).toFixed(1), my = (y) => (Y0 + y * g.H).toFixed(1);
    const meshLines = mode === 'mesh' && PB.edges ? PB.edges.map((e) => ({ x1: mx(e[0]), y1: my(e[1]), x2: mx(e[2]), y2: my(e[3]) })) : [];
    const outline = PB.outline ? PB.outline.map((e) => ({ x1: mx(e[0]), y1: my(e[1]), x2: mx(e[2]), y2: my(e[3]) })) : [];
    let curve = '';
    if (PB.plot === 'curve' && id !== 'hooks') {   // 1D: one curve; a basis without stored mode frames draws none
      const fr = (mode === 'mode' && PB.modes ? (PB.modes.length ? PB.modes[(modeN - 1) % PB.modes.length] : [])
        : (id === 'online' && queryFrame ? PB.query_frame[0] : ph.frame(pa))) || []; const n = fr.length || 1;
      curve = fr.map((v, i) => (X0 + (i + 0.5) / n * g.W).toFixed(1) + ',' + (Y0 - 16 - v / 250 * 140).toFixed(1)).join(' '); }
    const showBar = mode === 'field' || mode === 'mode' || mode === 'err' || mode === 'res';
    const stops = mode === 'mode' ? diverg : rainbow;
    const cbar = []; for (let i = 0; i < 20; i++) cbar.push({ y: 60 + i * 13, fill: cmap(stops, 1 - (i + 0.5) / 20) });
    const mxe = relRun * parseFloat(ph.ticks[0]) * 2.9;
    const rTicks = (r) => [1, 0.75, 0.5, 0.25, 0].map((q) => fmtv(r[0] + (r[1] - r[0]) * q));
    const tv = (mode === 'res' && resultView.kind === 'err') || mode === 'err' ? (PB.err_range ? rTicks(PB.err_range) : ['-']) : mode === 'mode' ? (PB.modes_range ? rTicks(PB.modes_range) : ['-']) : ph.ticks;
    const cticks = tv.map((t, i) => ({ t, y: 64 + i * (256 / (tv.length - 1)) }));
    const unit = mode === 'mode' ? '-' : mode === 'err' ? 'rel.' : ph.unit;
    const plotLabels = { res: resultView.title + ', test run p' + trun + (deform ? ', deformed' : ''), mesh: PB.n_elements ? 'Mesh: ' + PB.n_elements + ' ' + PB.mesh_class + ' elements, ' + PB.n_dofs + ' DOFs' : 'Mesh has not been built', field: 'Surface: ' + ph.field + ' (' + ph.unit + ')' + (deform ? ', deformed shape (scaled)' : ''), mode: 'POD mode ' + modeN + (deform ? ', shown as deformed shape' : ''), err: 'Surface: error vs. full model, worst test run', hyper: noHR
      ? 'Full-mesh assembly' : boundarySampling ? 'Cells adjacent to ' + boundarySampling.sampled_facets + ' sampled facets (' + cur.name + ')'
        : HYM ? 'Reduced mesh: ' + HYM.n_active_elements + ' of ' + HYM.n_elements + ' elements (' + cur.name + ')'
          : 'Train ' + cur.name + ' to see ' + (boundaryMethod ? 'the boundary samples' : 'the sampled elements') };

    const pr = ph.params;
    let noData = '', bars = [], dots = [], hlines = [], labels = [], line = '', showLine = false, chartPts = true, plotTitle = '', xLabel = '', yLabel = '', paths = [], rects = [];
    const plotLegend = [];
    if (id === 'problem' || id === 'snap') {
      if (greedy && id === 'snap' && st.splot === 'greedy' && STG.greedy && STG.greedy.history.length) {
        const GH = STG.greedy.history, ys = GH.map((h) => Math.log10(Math.max(1e-16, h.max_indicator))), tl = Math.log10(STG.greedy.tol);
        const lo = Math.min(tl, ...ys) - 0.5, hi = Math.max(tl, ...ys) + 0.5, Y = (v) => 190 - (v - lo) / (hi - lo) * 170, X = (k) => 60 + k / Math.max(1, GH.length - 1) * 680;
        plotTitle = 'Residual greedy (skrom.workflow.residual_greedy): worst estimated error over ' + STG.greedy.n_candidates + ' candidates' + (STG.greedy.fresh_pool ? ' (new pool each iteration)' : ''); xLabel = 'Iteration (modes)'; yLabel = 'log10(indicator)';
        paths.push({ d: 'M' + GH.map((h, k) => X(k).toFixed(1) + ',' + Y(ys[k]).toFixed(1)).join(' L'), fill: 'none', stroke: A, op: 1 });
        GH.forEach((h, k) => dots.push({ x: X(k), y: Y(ys[k]), r: 4, fill: A, stroke: A }));
        hlines.push({ x1: 60, y1: Y(tl), x2: 740, y2: Y(tl), c: '#b42318', dash: '5 4' });
        labels = [{ x: 64, y: Y(tl) - 6, t: 'target ' + STG.greedy.tol.toExponential(0), c: '#b42318', a: 'start' },
          { x: 736, y: 30, t: STG.greedy.n_fom_solves + ' full-model solves, ' + STG.greedy.n_modes + ' modes' + (STG.greedy.converged ? ', converged' : ', not converged'), c: A, a: 'end' }];
        GH.forEach((h, k) => { if (GH.length <= 20 || k % Math.ceil(GH.length / 10) === 0) labels.push({ x: X(k), y: 206, t: String(h.n_modes), c: '#5f6872', a: 'middle' }); });
      } else if (greedy && id === 'snap' && st.splot === 'greedy') {
        plotTitle = 'Greedy sampling'; chartPts = false;
        noData = 'No greedy run yet. Press Run greedy: skrom.workflow.residual_greedy scores candidates by the full-order residual of the ROM solution and solves the full model only where the estimate is worst. Its history is drawn here.';
      } else {
        // before the full-model runs (or after the shares changed): the planned points from params.py, nothing solved
        const PLN = !greedy && (!FOM || splitPending) && planKey && PLAN && PLAN.key === planKey && !PLAN.error ? PLAN : null;
        const nPts = PLN ? PLN.params.length : FOM ? N : 0;
        plotTitle = 'Parameter space' + (PLN ? ' (planned: ' + nPts + ' runs, not solved yet)' : greedyRuns ? ': the ' + nTrain + ' points greedy solved (numbered in the order it picked them)' + (nTest ? ' and ' + nTest + ' test runs' : '')
          : st.sampler === 'Python' && FOM ? ' (Python sampler)' : ''); xLabel = pr[0].l; yLabel = pr[1].none ? '' : pr[1].l;
        if (!nPts && greedy) { chartPts = false; noData = 'No greedy run yet. Press Run greedy: the points it solves the full model at appear here, numbered in the order it picks them.'; }
        else if (!nPts) { chartPts = false; noData = PLAN && PLAN.error ? 'Could not draw the planned points: ' + PLAN.error : 'Drawing the planned parameter points (params.py: sampler and split, nothing solved)...'; }
        const PP = PLN ? PLN.params : FOM ? FOM.params : null, nrm = (k, v) => (pr[k].none || pr[k].max === pr[k].min ? 0.5 : (v - pr[k].min) / (pr[k].max - pr[k].min));
        // three or more parameters: the chosen pair on the axes, or every pair at once
        const nPar = pr.filter((q) => !q.none).length;
        const ax = nPar >= 3 ? Math.min(nPar - 1, Math.max(0, st.pX || 0)) : 0;
        let ay = nPar >= 3 ? Math.min(nPar - 1, Math.max(0, st.pY === undefined ? 1 : st.pY)) : 1;
        if (nPar >= 3 && ay === ax) ay = ax === 0 ? 1 : 0;
        const pairsView = nPar >= 3 && st.pPairs && !!PP && nPts > 0;
        if (nPar >= 3) { xLabel = pairsView ? '' : pr[ax].l; yLabel = pairsView ? '' : pr[ay].l;
          plotTitle += pairsView ? ': every pair of the ' + nPar + ' parameters' : ': ' + pr[ax].l + ' against ' + pr[ay].l + ' (2 of ' + nPar + ' parameters)'; }
        const setAt = (i) => PLN ? (PLN.train[i - 1] ? 0 : PLN.val[i - 1] ? 1 : PLN.test[i - 1] ? 2 : 3) : setOf[i - 1];
        if (pairsView) {                            // one small panel per pair, all coloured by set
          const pairs = [];
          for (let a = 0; a < nPar; a++) for (let b = a + 1; b < nPar; b++) pairs.push([a, b]);
          const cols = Math.min(pairs.length, 5), rows = Math.ceil(pairs.length / cols);
          const W = 680 / cols, Hh = 150 / rows, pw = W - 12, ph_ = Hh - 16;
          pairs.forEach(([a, b], k) => {
            const x0 = 60 + (k % cols) * W, y0 = 44 + Math.floor(k / cols) * Hh + 12;
            rects.push({ x: x0, y: y0, w: pw, h: ph_, fill: '#fbfcfd', stroke: '#e3e7eb' });
            labels.push({ x: x0 + 3, y: y0 - 3, t: pr[a].l + ' / ' + pr[b].l, c: '#5f6872', a: 'start' });
            for (let i = 1; i <= nPts; i++) {
              const s = setAt(i);
              dots.push({ x: x0 + 3 + nrm(a, PP[i - 1][a]) * (pw - 6), y: y0 + ph_ - 3 - nrm(b, PP[i - 1][b]) * (ph_ - 6), r: 2.4,
                fill: s === 0 ? SETC[0] : '#fff', stroke: SETC[s] });
            }
          });
        }
        // one parameter: one row per set (greedy has no validation row)
        const rowY = greedyRuns ? { 0: 0.72, 2: 0.3, 3: 0.5 } : { 0: 0.82, 1: 0.5, 2: 0.18, 3: 0.5 };
        for (let i = 1; !pairsView && i <= nPts; i++) { const s = setAt(i), sel = !PLN && id === 'snap' && i === st.snap; let hx = PP ? nrm(ax, PP[i - 1][ax]) : halton(i, 2); if (!PP && st.sampler === 'Python') hx = hx * hx;
          const oneP = pr[1].none || (PP && PP[i - 1].length < 2);       // one parameter: one row per set, not a fake second axis
          const hy = oneP ? rowY[s] : PP ? nrm(ay, PP[i - 1][ay]) : halton(i, 3);
          const x = 80 + hx * 640, y = oneP ? 180 - hy * 155 : 178 - hy * 128, nxt = false;
          dots.push({ x, y, r: sel ? 8 : nxt ? 7 : s === 3 ? 3 : 5, fill: s === 0 ? SETC[0] : '#fff', stroke: sel ? '#b42318' : nxt ? '#b42318' : SETC[s] });
          if (greedyRuns && s === 0) labels.push({ x, y: y + (pr[1].none ? 20 : -9), t: String(i), c: SETC[0], a: 'middle' });   // greedy order   // greedy order (runs are stored in it)
        }
        const cntRow = PLN ? [0, 1, 2].map((k) => [PLN.train, PLN.val, PLN.test][k].filter(Boolean).length) : [nTrain, nVal, nTest];
        if (nPts && !pr[1].none && !pairsView) {    // two or more parameters: values on both axes
          [0, 0.5, 1].forEach((q) => {
            labels.push({ x: 80 + q * 640, y: 204, t: fmtv(lerp(q, pr[ax].min, pr[ax].max)), c: '#5f6872', a: 'middle' });
            labels.push({ x: 54, y: 178 - q * 128 + 4, t: fmtv(lerp(q, pr[ay].min, pr[ay].max)), c: '#5f6872', a: 'end' });
            hlines.push({ x1: 60, y1: 178 - q * 128, x2: 740, y2: 178 - q * 128, c: '#eef1f4', dash: '' });
          });
        }
        if (nPts && pr[1].none) { yLabel = ''; (greedyRuns ? [0, 2] : [0, 1, 2]).forEach((k) => { const ry = 180 - rowY[k] * 155;   // one row per set: a faint guide, its name just above it, inside the axes
          hlines.push({ x1: 60, y1: ry, x2: 740, y2: ry, c: '#e3e7eb', dash: '' });
          labels.push({ x: 66, y: ry - 9, t: (greedyRuns ? ['Greedy solves', 'Validation', 'Test runs'][k] : SETN[k]) + ' ' + cntRow[k], c: SETC[k], a: 'start' }); }); }
        const leg = [0, 1, 2], cnt = PLN ? [0, 1, 2].map((k) => [PLN.train, PLN.val, PLN.test][k].filter(Boolean).length) : [nTrain, nVal, nTest, nPool];
        const legName = (i) => greedyRuns ? ['Greedy solves', 'Validation', 'Test runs'][i] : SETN[i];
        if (nPts && !pr[1].none) (greedyRuns ? [0, 2] : leg).forEach((i, j, L) => labels.push({ x: 736 - (L.length - 1 - j) * 130, y: 30, t: legName(i) + ' ' + cnt[i], c: SETC[i], a: 'end' }));
      }
    } else if (id === 'basis') {
      if (st.bplot === 'sv' && PB.svd && PB.svd.singular_values && PB.svd.singular_values.length) {
        const SV = PB.svd.singular_values.slice(0, 40), s0 = SV[0] || 1, lv = SV.map((v) => Math.log10(Math.max(v / s0, 1e-17)));
        const lo = Math.min(...lv, -st.tol) - 0.5, Y = (v) => 190 - (v - lo) / (0 - lo) * 170, bw = 680 / SV.length;
        plotTitle = 'Singular value decay (svd_mode_selector)'; xLabel = 'Mode number'; yLabel = 'log10(sigma / sigma_1)';
        lv.forEach((v, i) => { const y = Y(v); bars.push({ x: 62 + i * bw, y, w: Math.max(2, bw * 0.7), h: 190 - y, fill: i < nStats ? A : '#c4cbd3' }); });
        if (PB.svd.relative_error) { const RE_ = PB.svd.relative_error.slice(0, SV.length); paths.push({ d: 'M' + RE_.map((e, i) => (62 + (i + 0.35) * bw).toFixed(1) + ',' + Y(Math.log10(Math.max(e, 1e-17))).toFixed(1)).join(' L'), fill: 'none', stroke: '#c4661f', op: 1 }); }
        const ty = Y(-st.tol); hlines = [{ x1: 60, y1: ty, x2: 740, y2: ty, c: '#c4661f', dash: '6 5' }];
        labels = [{ x: 736, y: ty - 6, t: (BS ? BS.n_sel + ' modes in the stored basis (' + selName(BS.selection || 'tol', BS.tolerance) + ')' : modes + ' modes (' + selName(selRule, liveTol) + ')') + '; dashed: tolerance 1e-' + st.tol + '; orange: relative truncation error', c: '#c4661f', a: 'end' }];
        for (let e = Math.ceil(lo); e <= 0; e += Math.max(1, Math.round(-lo / 6))) labels.push({ x: 56, y: Y(e) + 4, t: '1e' + e, c: '#5f6872', a: 'end' });
      } else if (st.bplot === 'sv') {
        plotTitle = 'Singular value decay'; chartPts = false;
        noData = 'No singular values yet. Run the snapshots, then Compute SVD: the decay of the real singular values from svd_mode_selector is drawn here.';
      } else if (st.bplot === 'ec' && BS && BS.energy_curve && BS.energy_curve.length) {
        const EC = BS.energy_curve, tolE = (BS.energy || {}).tol || 1e-4, FL = 1e-16, lg = (v) => Math.log10(Math.max(v, FL));
        const eP = EC.map((r) => (RE && RE[r.n_modes - 1] !== undefined ? RE[r.n_modes - 1] * RE[r.n_modes - 1] : NaN));      // variance error 1 - sum(lambda_i) / sum(lambda)
        const ys = EC.slice(0, -1).flatMap((r) => (BS.energy && BS.energy.forced === false ? [lg(r.e_d)] : [lg(r.e_d), lg(r.e_f)])).concat([lg(tolE)]).concat(eP.filter((v) => v > 0).map(lg));
        const lo = Math.max(-16, Math.min(...ys)) - 0.4, hi = Math.max(...ys) + 0.4, Y = (v) => 190 - (Math.max(lg(v), lo) - lo) / (hi - lo) * 170;
        const n1 = EC[EC.length - 1].n_modes, X = (m) => 60 + (m - 1) / Math.max(1, n1 - 1) * 680, pth = (f) => 'M' + EC.slice(0, -1).map((r) => X(r.n_modes).toFixed(1) + ',' + Y(f(r)).toFixed(1)).join(' L');
        plotTitle = 'Energy closure (skrom.workflow.energy_closure), experimental for transients: convergence of the energy on the POD subspace'; xLabel = 'Subspace dimension P'; yLabel = 'log10(error)';
        const forcedE = !(BS.energy && BS.energy.forced === false);
        paths.push({ d: pth((r) => r.e_d), fill: 'none', stroke: SETC[0], op: 1 }); if (forcedE) paths.push({ d: pth((r) => r.e_f), fill: 'none', stroke: SETC[1], op: 1 });
        if (eP.some((v) => v > 0)) paths.push({ d: 'M' + EC.map((r, i) => [r, eP[i]]).filter((q) => q[1] > 0).map((q) => X(q[0].n_modes).toFixed(1) + ',' + Y(q[1]).toFixed(1)).join(' L'), fill: 'none', stroke: '#8b949e', op: 0.9 });
        const ty = Y(tolE), bx = X(BS.n_sel); hlines.push({ x1: 60, y1: ty, x2: 740, y2: ty, c: '#5f6872', dash: '6 5' }, { x1: bx, y1: 14, x2: bx, y2: 190, c: '#b42318', dash: '4 4' });
        if (BS.n_from_tolerance && BS.n_from_tolerance <= n1) { const vx = X(BS.n_from_tolerance); hlines.push({ x1: vx, y1: 14, x2: vx, y2: 190, c: '#8b949e', dash: '2 4' }); labels.push({ x: vx - 6, y: 186, t: 'variance: ' + BS.n_from_tolerance, c: '#5f6872', a: 'end' }); }
        labels.push({ x: 736, y: 30, t: 'e_d: energy dissipated', c: SETC[0], a: 'end' }, { x: 736, y: 48, t: forcedE ? 'e_f: work input' : 'no external forces: dissipation alone', c: forcedE ? SETC[1] : '#5f6872', a: 'end' }, { x: 736, y: 66, t: 'e_P: variance not captured', c: '#5f6872', a: 'end' },
          { x: 64, y: ty - 6, t: 'tolerance ' + tolE.toExponential(0), c: '#5f6872', a: 'start' }, { x: bx + 6, y: 170, t: BS.selection === 'energy' ? BS.n_sel + ' modes selected (energy closure)' : BS.n_sel + ' modes in the stored basis', c: '#b42318', a: 'start' });
        for (let e = Math.ceil(lo); e <= Math.floor(hi); e += Math.max(1, Math.round((hi - lo) / 6))) labels.push({ x: 56, y: 190 - (e - lo) / (hi - lo) * 170 + 4, t: '1e' + e, c: '#5f6872', a: 'end' });
        EC.forEach((r, i) => { if (EC.length <= 12 || i % Math.ceil(EC.length / 10) === 0) labels.push({ x: X(r.n_modes), y: 206, t: String(r.n_modes), c: '#5f6872', a: 'middle' }); });
      } else if (st.bplot === 'ec') {
        plotTitle = 'Energy closure'; chartPts = false;
        noData = 'No energy closure analysis yet. Choose "Energy closure" under Modes chosen by and press Compute SVD: the convergence of the energy dissipated and of the work input on the first P modes is drawn here against P.';
      } else if (st.bplot === 'conv' && BS && BS.mode_curve && BS.mode_curve.length) {
        const MC = BS.mode_curve, ys = MC.flatMap((r) => [r.train_mean_pct, r.val_mean_pct]).map((v) => Math.log10(Math.max(v, 1e-14)));
        const lo = Math.min(...ys) - 0.3, hi = Math.max(...ys) + 0.3, Y = (v) => 190 - (Math.log10(Math.max(v, 1e-14)) - lo) / (hi - lo) * 170;
        const n0 = MC[0].n_modes, n1 = MC[MC.length - 1].n_modes, X = (m) => 60 + (m - n0) / Math.max(1, n1 - n0) * 680;
        plotTitle = 'mode_convergence: projection error, training vs. validation'; xLabel = 'Number of modes'; yLabel = 'log10(mean error %)';
        paths.push({ d: 'M' + MC.map((r) => X(r.n_modes).toFixed(1) + ',' + Y(r.train_mean_pct).toFixed(1)).join(' L'), fill: 'none', stroke: SETC[0], op: 1 },
          { d: 'M' + MC.map((r) => X(r.n_modes).toFixed(1) + ',' + Y(r.val_mean_pct).toFixed(1)).join(' L'), fill: 'none', stroke: SETC[1], op: 1 });
        const bx = X(BS.n_sel); hlines.push({ x1: bx, y1: 14, x2: bx, y2: 190, c: '#b42318', dash: '4 4' });
        labels = [{ x: 736, y: 30, t: 'Training', c: SETC[0], a: 'end' }, { x: 736, y: 48, t: 'Validation', c: SETC[1], a: 'end' }, { x: bx + 6, y: 170, t: BS.n_sel + ' modes selected (' + BS.selection + ')', c: '#b42318', a: 'start' }];
        MC.forEach((r, i) => { if (MC.length <= 12 || i % Math.ceil(MC.length / 10) === 0) labels.push({ x: X(r.n_modes), y: 206, t: String(r.n_modes), c: '#5f6872', a: 'middle' }); });
      } else if (st.bplot === 'conv' && RE && RE.length) {
        const n1 = Math.min(RE.length, 40), ys = RE.slice(0, n1).map((e) => Math.log10(Math.max(e, 1e-17)));
        const lo = Math.min(...ys, -st.tol) - 0.3, hi = Math.max(...ys) + 0.3, Y = (v) => 190 - (v - lo) / (hi - lo) * 170, X = (m) => 60 + (m - 1) / Math.max(1, n1 - 1) * 680;
        plotTitle = 'Training reconstruction error vs. number of modes (svd_mode_selector)'; xLabel = 'Number of modes'; yLabel = 'log10(relative error)';
        paths.push({ d: 'M' + ys.map((v, i) => X(i + 1).toFixed(1) + ',' + Y(v).toFixed(1)).join(' L'), fill: 'none', stroke: SETC[0], op: 1 });
        ys.forEach((v, i) => dots.push({ x: X(i + 1), y: Y(v), r: 3, fill: SETC[0], stroke: SETC[0] }));
        const ty = Y(-st.tol); hlines.push({ x1: 60, y1: ty, x2: 740, y2: ty, c: '#c4661f', dash: '6 5' });
        const bx = X(Math.min(modes, n1)); hlines.push({ x1: bx, y1: 14, x2: bx, y2: 190, c: '#b42318', dash: '4 4' });
        labels = [{ x: 736, y: 30, t: 'training snapshots; select modes by validation for a validation curve', c: '#5f6872', a: 'end' },
          { x: bx + 6, y: 170, t: modes + ' modes', c: '#b42318', a: 'start' }, { x: 64, y: ty - 6, t: 'tolerance 1e-' + st.tol, c: '#c4661f', a: 'start' }];
        for (let e = Math.ceil(lo); e <= Math.floor(hi); e += Math.max(1, Math.round((hi - lo) / 6))) labels.push({ x: 56, y: Y(e) + 4, t: '1e' + e, c: '#5f6872', a: 'end' });
        for (let k = 0; k <= 5; k++) { const m = Math.round(1 + k / 5 * (n1 - 1)); labels.push({ x: X(m), y: 206, t: String(m), c: '#5f6872', a: 'middle' }); }
      } else if (st.bplot === 'conv') {
        plotTitle = 'Error vs. number of modes'; chartPts = false;
        noData = 'No basis yet. Compute SVD draws the real reconstruction error against the number of modes.';
      } else if (STG.learn && STG.learn.rows.length) {
        const LR = STG.learn.rows, ys = LR.map((r) => Math.log10(Math.max(r.val_mean_pct, 1e-14)));
        const lo = Math.min(...ys) - 0.3, hi = Math.max(...ys.concat(LR.map((r) => Math.log10(Math.max(r.val_max_pct, 1e-14))))) + 0.3, Y = (v) => 190 - (Math.log10(Math.max(v, 1e-14)) - lo) / (hi - lo) * 170;
        const a0 = LR[0].n_train, a1 = LR[LR.length - 1].n_train, X = (n) => 60 + (n - a0) / Math.max(1, a1 - a0) * 680;
        plotTitle = 'learning_curve: validation error vs. training runs'; xLabel = 'Training runs used'; yLabel = 'log10(error %)';
        paths.push({ d: 'M' + LR.map((r) => X(r.n_train).toFixed(1) + ',' + Y(r.val_mean_pct).toFixed(1)).join(' L'), fill: 'none', stroke: SETC[1], op: 1 },
          { d: 'M' + LR.map((r) => X(r.n_train).toFixed(1) + ',' + Y(r.val_max_pct).toFixed(1)).join(' L'), fill: 'none', stroke: '#b42318', op: 0.6 });
        LR.forEach((r) => labels.push({ x: X(r.n_train), y: 206, t: String(r.n_train), c: '#5f6872', a: 'middle' }));
        labels.push({ x: 736, y: 30, t: 'mean (orange), max (red) over the validation set', c: '#5f6872', a: 'end' });
      } else {
        plotTitle = 'Learning curve'; chartPts = false;
        noData = 'No learning curve yet. Press Learning curve (Solve > Basis): skrom.workflow.learning_curve rebuilds the basis on growing training sets and the real validation errors are drawn here.';
      }
    } else if (id === 'hyper') {
      // Compute SVD: singular values of the ECSW / ECM training matrix, and the training modes it is cut to
      if (HSVD && HSVD.singular_values && HSVD.singular_values.length) {
        const SV = HSVD.singular_values, s0 = SV[0] || 1, lv = SV.map((v) => Math.log10(Math.max(v / s0, 1e-17)));
        const UC = hUncaptured(SV), lu = UC.map((e) => Math.log10(Math.max(e, 1e-17)));
        const lo = Math.min(...lv, ...lu.slice(0, -1)) - 0.5, Y = (v) => 190 - (Math.max(v, lo) - lo) / (0 - lo) * 170, bw = 680 / SV.length;
        plotTitle = cur.name.split(' ')[0] + ({ deim: ' nonlinear-term snapshots ', gnat: ' residual snapshots ' }[cur.id] || ' training matrix ') + HSVD.shape.join(' x ') + ': singular values ('
          + (SV.length < Math.min(...HSVD.shape) ? 'randomized SVD, ' + SV.length + ' leading' : 'full SVD') + ')';
        xLabel = 'Mode number'; yLabel = 'log10(sigma / sigma_1)';
        lv.forEach((v, i) => { const y = Y(v); bars.push({ x: 62 + i * bw, y, w: Math.max(1, bw * 0.7), h: 190 - y, fill: hK && i < hK ? A : '#c4cbd3' }); });
        paths.push({ d: 'M' + lu.slice(0, -1).map((e, i) => (62 + (i + 0.35) * bw).toFixed(1) + ',' + Y(e).toFixed(1)).join(' L'), fill: 'none', stroke: '#c4661f', op: 1 });
        if (hK) { const kx = 62 + Math.min(hK, SV.length) * bw; hlines.push({ x1: kx, y1: 14, x2: kx, y2: 190, c: '#b42318', dash: '4 4' }); }
        labels = [{ x: 736, y: 30, t: hK ? hK + ' modes (dark bars)' : 'no training modes set: the trainer default', c: hK ? '#b42318' : '#5f6872', a: 'end' },
          { x: 736, y: 48, t: 'orange: variance not captured, of the ' + SV.length + ' computed', c: '#c4661f', a: 'end' }];
        for (let e = Math.ceil(lo); e <= 0; e += Math.max(1, Math.round(-lo / 6))) labels.push({ x: 56, y: Y(e) + 4, t: '1e' + e, c: '#5f6872', a: 'end' });
      } else {
        plotTitle = 'Singular values of the training matrix'; chartPts = false;
        noData = 'Press Compute SVD: the ' + ({ deim: 'nonlinear-term snapshots', gnat: 'residual snapshots' }[cur.id] || 'training matrix') + ' of the training runs and their singular values are drawn here, so you can pick the number of modes before the '
          + ({ ecm: 'empirical cubature', ecsw: 'NNLS', deim: 'DEIM sampling', gnat: 'gappy-POD sampling' }[cur.id]) + '.';
      }
    } else if (isRes && st.rtab === 'tradeoff') {
      const matched = !!PB.boundary_cubature;
      plotTitle = matched ? 'Error vs. sampling speed-up on the test runs' : 'Error vs. speed-up on the test runs';
      xLabel = matched ? 'Speed-up vs. full-quadrature Galerkin (log)' : 'Speed-up vs. stored full-model time (log)';
      yLabel = 'Relative error (log)';
      const runs = [];
      if (!matched && STG.rom && STG.rom.metrics) runs.push({ id: 'none', name: 'Galerkin', R: STG.rom });
      Object.keys(STG.hyper_by || {}).forEach((k) => { if ((STG.hyper_by[k] || {}).metrics) runs.push({ id: k, name: k.toUpperCase(), R: STG.hyper_by[k] }); });
      if (STG.hyper && STG.hyper.metrics && !runs.some((r) => r.id === STG.hyper.method)) runs.push({ id: STG.hyper.method, name: STG.hyper.method.toUpperCase(), R: STG.hyper });
      const pts = runs.map((r) => {
        const speed = matched ? timingFor(r.id, r.R)?.speed_up || [] : r.R.speed_up;
        return { r, e: r.R.metrics.relative_L2_error, sp: speed.reduce((a, b) => a + b, 0) / Math.max(1, speed.length) };
      })
        .filter((q) => Number.isFinite(q.e) && Number.isFinite(q.sp) && q.e > 0 && q.sp > 0);
      if (!pts.length) {
        chartPts = false; noData = matched ? 'Evaluate ECSW or ECM for accuracy, then use Benchmark sampling to measure speed-up against full quadrature.'
          : 'Evaluate a ROM to see its measured error and speed-up on the test runs.';
      } else {
        const lx = pts.map((q) => Math.log10(q.sp)), ly = pts.map((q) => Math.log10(q.e));
        const x0 = Math.min(...lx) - 0.3, x1 = Math.max(...lx) + 0.3, y0 = Math.min(...ly) - 0.4, y1 = Math.max(...ly) + 0.4;
        const colors = { none: '#475569', ecsw: '#1f5f8b', ecm: '#af5700', deim: '#6f42c1', gnat: '#227044' };
        pts.forEach((q, i) => {
          const x = 60 + (lx[i] - x0) / (x1 - x0) * 680, y = 190 - (ly[i] - y0) / (y1 - y0) * 176;
          const stroke = colors[q.r.id] || A, on = q.r.id === st.method, fill = on ? stroke : '#fff';
          dots.push({ x, y, r: on ? 8 : 6, fill, stroke });
          plotLegend.push({ y: 246 + i * 20, fill, stroke, text: q.r.name + '  ·  ' + q.e.toExponential(2) + '  ·  ' + q.sp.toFixed(1) + '×' });
        });
      }
    } else if (id === 'online') {
      const X = (q) => 60 + q * 680;
      if (st.oplot === 'valid') {
        plotTitle = 'Validity map: where this ROM was trained'; xLabel = pr[0].l; yLabel = pr[1].none ? '' : pr[1].l;
        if (!FOM) { chartPts = false; noData = 'No snapshots yet. Once the full model has been run, the training points and the range they cover are drawn here.'; }
        else rects.push({ x: X(bx0), y: 180 - by1 * 155, w: Math.max(2, (bx1 - bx0) * 680), h: Math.max(2, (by1 - by0) * 155), fill: '#e8f5ec', stroke: '#1a7f37' });
        for (let i = 1; FOM && i <= N; i++) { const s = setOf[i - 1]; if (s > 1) continue; let hx = 0.5, hy = 0.5;
          { const p = FOM.params[i - 1]; hx = ph.params[0].none ? 0.5 : (p[0] - ph.params[0].min) / ((ph.params[0].max - ph.params[0].min) || 1); hy = p.length > 1 && !ph.params[1].none ? (p[1] - ph.params[1].min) / ((ph.params[1].max - ph.params[1].min) || 1) : 0.5; }
          dots.push({ x: X(hx), y: 180 - hy * 155, r: 4, fill: s === 0 ? SETC[0] : '#fff', stroke: SETC[s] }); }
        const qx = X(queryFraction(0)), qy = 180 - queryFraction(1) * 155;
        const qOutside = qOut || queryFraction(0) < 0 || queryFraction(0) > 1 || (!ph.params[1].none && (queryFraction(1) < 0 || queryFraction(1) > 1));
        const qFar = (query && query.sparse) || !inRange;
        const qColor = qOutside ? '#b42318' : qFar ? '#c4661f' : '#1a7f37';
        const qText = qOutside ? 'query: outside parameter domain'
          : qFar ? 'query: in range, far from training'
          : 'query: inside training range';
        if (FOM) dots.push({ x: qx, y: qy, r: 9, fill: qColor, stroke: qColor });
        if (FOM) labels = [{ x: qx + 13, y: qy + 4, t: qText, c: qColor, a: 'start' },
          { x: 736, y: 30, t: 'green box: range covered by the ' + nTrain + ' training points' + (PB.n_params > 2 ? ' (first two parameters)' : ''), c: '#5f6872', a: 'end' }];
      } else if (sweep && sweep.rows.length) {
        const SW = sweep.rows, x0 = SW[0].x, x1 = SW[SW.length - 1].x;
        const XX = (x) => 60 + (x - x0) / ((x1 - x0) || 1) * 680;
        const effectivity = st.oplot === 'eff' && estOn;
        let series = (effectivity
          ? [[estimateName + ' / measured error', A, (r) => Number.isFinite(r[estimatorKey]) && r.rel_error_pct > 0
            && r[estimatorKey] > 0 ? r[estimatorKey] / r.rel_error_pct : null]]
          : [['Measured error', '#c4661f', (r) => r.rel_error_pct]]
            .concat(estOn ? [[estimateName, A, (r) => r[estimatorKey]]] : []))
          .map(([name, color, value]) => ({ name, color, values: SW.map(value) }))
          .filter((s) => s.values.some(Number.isFinite));
        const showTime = !effectivity && (st.oplot === 'runtime' || !series.length);
        if (showTime) series = [{ name: 'ROM solve time', color: A, values: SW.map((r) => r.rom_seconds) }].filter((s) => s.values.some(Number.isFinite));
        plotTitle = effectivity ? 'Effectivity' : (showTime ? 'ROM solve time across ' : 'Error across ') + pr[sweep.index].l;
        xLabel = pr[sweep.index].l;
        yLabel = effectivity ? 'Estimate / measured error (log)' : showTime ? 'Solve time (s, log)' : 'Relative error (%)';
        if (!series.length) {
          chartPts = false;
          noData = effectivity ? 'No finite positive estimate and measured error pairs are available for this sweep.'
            : 'No finite measurements are available for this sweep.';
        } else {
          const positive = series.flatMap((s) => s.values).filter((v) => Number.isFinite(v) && v > 0);
          const floor = positive.length ? Math.max(Number.MIN_VALUE, Math.min(...positive) / 10) : 1e-16;
          const values = series.flatMap((s) => s.values).filter(Number.isFinite).map((v) => Math.max(v, floor));
          const lo = Math.min(...values.map(Math.log10)) - 0.3, hi = Math.max(...values.map(Math.log10)) + 0.3;
          const Y = (v) => 190 - (Math.log10(Math.max(v, floor)) - lo) / (hi - lo) * 170;
          if (!effectivity) {
            const tlo = XX(sweep.train_lo), thi = XX(sweep.train_hi);
            if (tlo > 61) paths.push({ d: 'M60,14 h' + (tlo - 60).toFixed(1) + ' v176 h-' + (tlo - 60).toFixed(1) + ' Z', fill: '#b42318', stroke: 'none', op: 0.08 });
            if (thi < 739) paths.push({ d: 'M' + thi.toFixed(1) + ',14 h' + (740 - thi).toFixed(1) + ' v176 h-' + (740 - thi).toFixed(1) + ' Z', fill: '#b42318', stroke: 'none', op: 0.08 });
          }
          series.forEach(({ color, values }) => {
            let previous = false, d = '';
            SW.forEach((r, i) => {
              const v = values[i];
              if (!Number.isFinite(v)) { previous = false; return; }
              const x = XX(r.x), y = Y(v);
              d += (previous ? ' L' : ' M') + x.toFixed(1) + ',' + y.toFixed(1);
              dots.push({ x, y, r: 3, fill: color, stroke: color });
              previous = true;
            });
            paths.push({ d, fill: 'none', stroke: color, op: 1 });
          });
          const y1 = effectivity ? Y(1) : -1;
          if (y1 > 14 && y1 < 190) hlines.push({ x1: 60, y1, x2: 740, y2: y1, c: '#b42318', dash: '5 4' });
          labels = [{ x: 736, y: 30, t: series.map((s) => s.name + (s.color === A ? ' (blue)' : ' (orange)')).join(', '), c: '#5f6872', a: 'end' }];
          for (let k = 0; k <= 4; k++) { const xv = x0 + (x1 - x0) * k / 4; labels.push({ x: XX(xv), y: 206, t: fmtv(xv), c: '#5f6872', a: 'middle' }); }
          const step = Math.max(1, Math.ceil((hi - lo) / 6));
          for (let e = Math.ceil(lo); e <= Math.floor(hi); e += step) labels.push({ x: 56, y: Y(Math.pow(10, e)) + 4, t: '1e' + e, c: '#5f6872', a: 'end' });
        }
      } else {
        plotTitle = 'Parameter sweep'; chartPts = false;
        noData = 'Press Sweep for ROM timings and any selected indicator. Use Verify sweep for measured errors.';
      }
    } else if (id === 'results') {
      const rt = st.rtab, logS = st.escale === 'log';
      const quant = (a, p) => { const s = a.slice().sort((x, y) => x - y), k = p * (s.length - 1), i = Math.floor(k); return s[i] + (s[Math.min(i + 1, s.length - 1)] - s[i]) * (k - i); };
      const axisTicks = (lo, hi, fmt) => { for (let k = 0; k <= 5; k++) labels.push({ x: 60 + k / 5 * 680, y: 206, t: fmt(lo + (hi - lo) * k / 5), c: '#5f6872', a: 'middle' }); };
      const errorYTicks = (lo, hi, Y) => {
        const target = (hi - lo) / 5;
        const scale = Math.pow(10, Math.floor(Math.log10(target)));
        const step = [1, 2, 5, 10].find((n) => n * scale >= target) * scale;
        const digits = Math.max(0, -Math.floor(Math.log10(step)));
        for (let i = Math.ceil(lo / step); i <= Math.floor(hi / step); i++) {
          const value = i * step, y = Y(value);
          hlines.push({ x1: 56, y1: y, x2: 60, y2: y, c: '#9aa4ae', dash: '' });
          labels.push({ x: 53, y: y + 4, t: value.toFixed(digits), c: '#5f6872', a: 'end' });
        }
      };
      const K = '#1f2328';
      const rain = (vals, lo, hi, color) => {
        const X = (v) => 60 + (v - lo) / (hi - lo) * 680;
        const q1 = quant(vals, 0.25), q2 = quant(vals, 0.5), q3 = quant(vals, 0.75), mn = Math.min(...vals), mx = Math.max(...vals);
        if (st.dist === 'rain') {
          const bw = (hi - lo) * 0.07, dens = []; let md = 0;
          for (let k = 0; k <= 80; k++) { const v = lo + (hi - lo) * k / 80; let s = 0; vals.forEach((x) => { s += Math.exp(-0.5 * ((v - x) / bw) ** 2); }); dens.push([v, s]); md = Math.max(md, s); }
          paths.push({ d: 'M' + X(lo).toFixed(1) + ',104 ' + dens.map((p) => 'L' + X(p[0]).toFixed(1) + ',' + (104 - p[1] / md * 82).toFixed(1)).join(' ') + ' L' + X(hi).toFixed(1) + ',104 Z', fill: color, stroke: color, op: 0.35 });
          rects.push({ x: X(q1), y: 112, w: Math.max(2, X(q3) - X(q1)), h: 14, fill: '#fff', stroke: K });
          hlines.push({ x1: X(mn), y1: 119, x2: X(q1), y2: 119, c: K, dash: '' }, { x1: X(q3), y1: 119, x2: X(mx), y2: 119, c: K, dash: '' }, { x1: X(q2), y1: 112, x2: X(q2), y2: 126, c: K, dash: '' });
          vals.forEach((v, i) => dots.push({ x: X(v), y: 142 + halton(i + 3, 7) * 38, r: 3, fill: color, stroke: color }));
        } else {
          rects.push({ x: X(q1), y: 70, w: Math.max(2, X(q3) - X(q1)), h: 50, fill: '#e3eef7', stroke: K });
          hlines.push({ x1: X(mn), y1: 95, x2: X(q1), y2: 95, c: K, dash: '' }, { x1: X(q3), y1: 95, x2: X(mx), y2: 95, c: K, dash: '' }, { x1: X(q2), y1: 70, x2: X(q2), y2: 120, c: K, dash: '' }, { x1: X(mn), y1: 82, x2: X(mn), y2: 108, c: K, dash: '' }, { x1: X(mx), y1: 82, x2: X(mx), y2: 108, c: K, dash: '' });
        }
      };
      if (rt === 'parity' && modelFieldNotice) {
        plotTitle = 'Full model vs. ' + resultModelName;
        chartPts = false;
        noData = modelFieldNotice;
      } else if (rt === 'parity') {
        const FR = PB.frames || [], RF = PB.rom_frames || [], span = (PB.vmax - PB.vmin) || 1, toV = (q) => PB.vmin + q / 250 * span;
        const xs = [], ys = [];
        if (RF.length) RF.forEach((rf, k) => { const a = [].concat(...(FR[k] || []).map((r) => [].concat(r))), b = [].concat(...rf.map((r) => [].concat(r)));
          const step = Math.max(1, Math.floor(a.length / 400)); for (let i = 0; i < a.length && i < b.length; i += step) if (a[i] >= 0 && b[i] >= 0) { xs.push(toV(a[i])); ys.push(toV(b[i])); } });
        const HF = hyperFrames, hx = [], hy = [];
        if (!noHR || CMPB) HF.forEach((hf, k) => { const a = [].concat(...(FR[k] || []).map((r) => [].concat(r))), b = [].concat(...hf.map((r) => [].concat(r)));
          const step = Math.max(1, Math.floor(a.length / 400)); for (let i = 0; i < a.length && i < b.length; i += step) if (a[i] >= 0 && b[i] >= 0) { hx.push(toV(a[i])); hy.push(toV(b[i])); } });
        if (!xs.length && hx.length) {
          const lo = Math.min(...hx, ...hy), hi = Math.max(...hx, ...hy), w = (hi - lo) || 1, X = (v) => 60 + (v - lo) / w * 680, Y = (v) => 190 - (v - lo) / w * 176;
          plotTitle = 'Full model vs. ' + hyperName + ' at probe points of ' + HF.length + ' test runs'; xLabel = 'Full model'; yLabel = hyperName;
          hx.forEach((x, i) => dots.push({ x: X(x), y: Y(hy[i]), r: 1.6, fill: CH, stroke: CH }));
          hlines.push({ x1: 60, y1: 190, x2: 740, y2: 14, c: '#c4661f', dash: '6 5' }); axisTicks(lo, hi, (v) => fmtv(v));
          labels.push({ x: 736, y: 30, t: 'green: ' + hyperName + '; dashed: = full model', c: '#5f6872', a: 'end' });
        } else if (!xs.length) {
          plotTitle = 'Full model vs. ROM'; chartPts = false;
          noData = 'Click ' + resultAction + ' to save the test solutions for the parity plot.';
        } else {
          const lo = Math.min(...xs, ...ys, ...hx, ...hy), hi = Math.max(...xs, ...ys, ...hx, ...hy), w = (hi - lo) || 1, X = (v) => 60 + (v - lo) / w * 680, Y = (v) => 190 - (v - lo) / w * 176;
          plotTitle = 'Full model vs. ROM at probe points of ' + RF.length + ' test runs'; xLabel = 'Full model' + (ph.unit ? ' (' + ph.unit + ')' : ''); yLabel = 'ROM' + (ph.unit ? ' (' + ph.unit + ')' : '');
          const both = hx.length > 0;
          if (both) { plotTitle = 'Full model vs. Galerkin ROM and ' + resultModelName + ', ' + RF.length + ' test runs'; yLabel = 'Reduced model' + (ph.unit ? ' (' + ph.unit + ')' : ''); }
          xs.forEach((x, i) => dots.push({ x: X(x), y: Y(ys[i]), r: 1.6, fill: CG, stroke: CG }));
          hx.forEach((x, i) => dots.push({ x: X(x), y: Y(hy[i]), r: 1.6, fill: CH, stroke: CH }));
          hlines.push({ x1: 60, y1: 190, x2: 740, y2: 14, c: '#c4661f', dash: '6 5' });
          axisTicks(lo, hi, (v) => fmtv(v));
          labels.push({ x: 736, y: 30, t: (both ? 'blue: Galerkin ROM, green: ' + hyperName + '; ' : '') + 'dashed: = full model (values quantized to 1/250 of the range)', c: '#5f6872', a: 'end' });
        }
      } else if (rt === 'dist' || rt === 'speed') {
        const isE = rt === 'dist';
        const skipSetup = !isE && RES && RES.affine_setup;
        const timings = skipSetup ? spds.slice(1) : spds;
        const vals = isE ? (logS ? knownRel.map((v) => Math.log10(Math.max(v, 1e-16))) : knownRel) : timings.filter(Number.isFinite);
        if (!vals.length) {
          chartPts = false;
          noData = boundaryMethod && !isE && !samplingTiming ? 'Click Benchmark sampling to measure speed-up against full-quadrature Galerkin.'
            : skipSetup ? 'No speed-up measurements after affine setup are available.' : 'No finite measurements are available for this chart.';
        } else {
        // a speed-up is a ratio of run times: the axis never goes below 0 (the padding only widens it upwards there)
        const lo0 = Math.min(...vals), hi0 = Math.max(...vals), pad = (hi0 - lo0) * 0.25 || (isE ? 1 : Math.max(1, hi0 * 0.25)), lo = isE ? lo0 - pad : Math.max(0, lo0 - pad), hi = hi0 + pad;
        rain(vals, lo, hi, isE ? A : '#c4661f');
        plotTitle = isE ? 'Relative L2 error across the ' + nEval + ' test runs'
          : 'Speed-up across ' + vals.length + ' test runs' + (skipSetup ? ' (after affine setup)' : '');
        xLabel = isE ? (logS ? 'log10(relative error)' : 'relative error') : 'Speed-up vs. ' + speedBaseline; yLabel = '';
        axisTicks(lo, hi, (v) => isE ? (logS ? v.toFixed(2) : v.toExponential(1)) : v.toFixed(0) + 'x');
        if (isE) { const tx = logS ? Math.log10(TGT) : TGT; if (tx > lo && tx < hi) { const x = 60 + (tx - lo) / (hi - lo) * 680; hlines.push({ x1: x, y1: 14, x2: x, y2: 190, c: '#b42318', dash: '4 4' }); labels.push({ x: x + 4, y: 26, t: 'target ' + tgtTxt, c: '#b42318', a: 'start' }); } }
        }
      } else if (rt === 'param') {
        const ES = CMPB ? CMPB.g.error_steps : RES && RES.error_steps, EH = CMPB && CMPB.h.error_steps && CMPB.h.error_steps.length ? CMPB.h.error_steps : null;
        if (isTr && !(ES && ES.length)) {
          plotTitle = 'Error over timesteps, by test run'; chartPts = false;
          noData = 'Run ' + resultAction + ' to populate the per-step errors.';
        } else if (isTr) {
          plotTitle = EH ? 'Error over timesteps by test run: Galerkin ROM (blue) vs. ' + CMPB.hn + ' (green)' : 'Error distribution over timesteps, by test run'; xLabel = 'Test run'; yLabel = 'log10(rel. error per step)';
          const lg = (E) => E.map((r) => r.map((v) => Math.log10(Math.max(v, 1e-16))));
          const LS = lg(ES), LH = EH ? lg(EH) : null, all = [].concat(...LS, ...(LH || [])), lo = Math.min(...all) - 0.3, hi = Math.max(...all) + 0.3, Y = (v) => 190 - (v - lo) / (hi - lo) * 170;
          errorYTicks(lo, hi, Y);
          const sp = 680 / LS.length, bw0 = Math.max(6, sp - 20), bw2 = LH ? Math.max(3, bw0 / 2 - 1) : bw0;
          const box = (ts, x, fill, edge) => { rects.push({ x, y: Y(quant(ts, 0.75)), w: bw2, h: Math.max(2, Y(quant(ts, 0.25)) - Y(quant(ts, 0.75))), fill, stroke: edge });
            hlines.push({ x1: x + bw2 / 2, y1: Y(Math.max(...ts)), x2: x + bw2 / 2, y2: Y(quant(ts, 0.75)), c: edge, dash: '' }, { x1: x + bw2 / 2, y1: Y(quant(ts, 0.25)), x2: x + bw2 / 2, y2: Y(Math.min(...ts)), c: edge, dash: '' }, { x1: x, y1: Y(quant(ts, 0.5)), x2: x + bw2, y2: Y(quant(ts, 0.5)), c: edge, dash: '' }); };
          LS.forEach((ts, i) => { const x = 62 + i * sp + (sp - bw0) / 2;
            box(ts, x, i + 1 === trun ? '#fbe3d3' : '#e3eef7', LH ? CG : K);
            if (LH && LH[i]) box(LH[i], x + bw2 + 2, '#e3f3ea', CH);
            if (LS.length <= 20 || i % 2 === 0) labels.push({ x: x + bw0 / 2, y: 206, t: 'p' + (i + 1), c: i + 1 === trun ? '#b42318' : '#5f6872', a: 'middle' }); });
        } else if (CMPB) {
          const g = CMPB.g.rom_error_percent, h = CMPB.h.rom_error_percent;
          const all = g.concat(h).filter(Number.isFinite).map((v) => Math.log10(Math.max(v, 1e-16)));
          if (!all.length) all.push(-16);
          const lo = Math.floor(Math.min(...all)) - 0.2, hi = Math.ceil(Math.max(...all)) + 0.1, Y = (v) => 190 - (Math.log10(Math.max(v, Math.pow(10, lo))) - lo) / (hi - lo) * 170;
          plotTitle = '% L2 error by test run: Galerkin ROM (blue) vs. ' + CMPB.hn + ' (green)'; xLabel = 'Test run'; yLabel = '% L2 error (log)';
          const sp = 680 / g.length, bw = Math.max(3, (sp - 10) / 2);
          g.forEach((e, i) => { const x = 62 + i * sp + (sp - 2 * bw - 2) / 2;
            if (Number.isFinite(e)) bars.push({ x, y: Y(e), w: bw, h: 190 - Y(e), fill: i + 1 === trun ? '#c4661f' : CG });
            if (Number.isFinite(h[i])) bars.push({ x: x + bw + 2, y: Y(h[i]), w: bw, h: 190 - Y(h[i]), fill: CH });
            if (g.length <= 20 || i % 2 === 0) labels.push({ x: x + bw, y: 206, t: 'p' + (i + 1), c: '#5f6872', a: 'middle' }); });
          for (let e = Math.ceil(lo); e <= Math.floor(hi); e++) labels.push({ x: 56, y: Y(Math.pow(10, e)) + 4, t: '1e' + e, c: '#5f6872', a: 'end' });
          if (g.every(Number.isFinite) && h.every(Number.isFinite)) {
            const gm = g.reduce((a, b) => a + b, 0) / g.length, hm = h.reduce((a, b) => a + b, 0) / h.length;
            labels.push({ x: 736, y: 22, t: 'mean: ROM ' + gm.toExponential(2) + ' %, hyper-ROM ' + hm.toExponential(2) + ' %', c: '#5f6872', a: 'end' });
          }
        } else {
          plotTitle = '% L2 error by test run'; xLabel = 'Test run'; yLabel = '% L2 error';
          const mx = Math.max(0, ...knownRel) * 100 * 1.15;
          const sp = 680 / Math.max(1, nEval), bw2 = Math.max(6, sp - 16);
          rel.forEach((r, i) => { const h = r * 100 / (mx || 1) * 170, x = 62 + i * sp + (sp - bw2) / 2; if (Number.isFinite(h)) bars.push({ x, y: 190 - h, w: bw2, h, fill: i + 1 === trun ? '#c4661f' : A }); if (nTest <= 20 || i % 2 === 0) labels.push({ x: x + bw2 / 2, y: 206, t: 'p' + (i + 1), c: '#5f6872', a: 'middle' }); });
          if (knownRel.length) labels.push({ x: 64, y: 22, t: 'max ' + (mx / 1.15).toExponential(2) + ' %', c: '#5f6872', a: 'start' });
        }
      } else if (rt === 'time') {
        const ES = CMPB ? CMPB.g.error_steps : RES && RES.error_steps, EH = CMPB && CMPB.h.error_steps && CMPB.h.error_steps.length ? CMPB.h.error_steps : null;
        if (!(ES && ES.length)) {
          plotTitle = 'Relative error over time'; chartPts = false;
          noData = 'Run ' + resultAction + ' to populate the per-step errors.';
        } else {
          const LS = ES.map((r) => r.map((v) => Math.log10(Math.max(v, 1e-16)))), nt = LS[0].length, LH = EH ? EH.map((r) => r.map((v) => Math.log10(Math.max(v, 1e-16)))) : null, all = [].concat(...LS, ...(LH || []));
          const lo = Math.min(...all) - 0.3, hi = Math.max(...all) + 0.3, Y = (v) => 190 - (v - lo) / (hi - lo) * 170, X = (t) => 60 + t / Math.max(1, nt - 1) * 680;
          const row = LS[Math.min(trun, LS.length) - 1], up = [], dn = [];
          for (let t = 0; t < nt; t++) { const col = LS.map((r) => r[t]); up.push(X(t).toFixed(1) + ',' + Y(Math.max(...col)).toFixed(1)); dn.push(X(t).toFixed(1) + ',' + Y(Math.min(...col)).toFixed(1)); }
          plotTitle = 'Relative error over time: test run p' + trun + ' (band: min to max over all ' + LS.length + ' runs)'; xLabel = 'Time step'; yLabel = 'log10(relative error)';
          paths.push({ d: 'M' + up.join(' L') + ' L' + dn.reverse().join(' L') + ' Z', fill: A, stroke: 'none', op: 0.15 });
          line = row.map((v, t) => X(t).toFixed(1) + ',' + Y(v).toFixed(1)).join(' '); showLine = true;
          if (LH) { const hr = LH[Math.min(trun, LH.length) - 1], hu = [], hd = [];
            for (let t = 0; t < nt; t++) { const col = LH.map((r) => r[t]); hu.push(X(t).toFixed(1) + ',' + Y(Math.max(...col)).toFixed(1)); hd.push(X(t).toFixed(1) + ',' + Y(Math.min(...col)).toFixed(1)); }
            paths.push({ d: 'M' + hu.join(' L') + ' L' + hd.reverse().join(' L') + ' Z', fill: CH, stroke: 'none', op: 0.12 });
            paths.push({ d: 'M' + hr.map((v, t) => X(t).toFixed(1) + ',' + Y(v).toFixed(1)).join(' L'), fill: 'none', stroke: CH, op: 0 });
            plotTitle = 'Relative error over time, test run p' + trun + ': Galerkin ROM (orange, blue band) vs. ' + CMPB.hn + ' (green); bands: min to max over all runs'; }
          axisTicks(0, nt - 1, (v) => v.toFixed(0));
          errorYTicks(lo, hi, Y);
        }
      } else { chartPts = false; plotTitle = rt === 'report' ? 'ROM accuracy report: ' + resultModelName + ' vs. full model, ' + nTest + ' test runs' : rt === 'exp' ? 'Experiment history' : 'Method comparison: ' + nTest + ' held-out runs'; }
    }
    const meanRel = rel.length ? rel.reduce((s, v) => s + v, 0) / rel.length : NaN;
    const maxRel = rel.length ? Math.max(...rel) : NaN;
    // headline numbers as the HTML report defines them: per-test-run relative error (mean, max, %), MEDIAN per-run speed-up
    const median = (v) => { const a = (v || []).filter(Number.isFinite).sort((x, y) => x - y), n = a.length; return n ? (n % 2 ? a[(n - 1) / 2] : (a[n / 2 - 1] + a[n / 2]) / 2) : NaN; };
    const medSpd = median(spds);
    const speedText = Number.isFinite(medSpd) ? medSpd.toFixed(1) + '×' : '—';
    const pct = (v) => (Number.isFinite(v) ? (v >= 0.01 && v < 1000 ? v.toPrecision(3) : v.toExponential(2)) + ' %' : '—');
    const fxd = (v, n) => (typeof v === 'number' && isFinite(v) ? v.toFixed(n) : '-');
    const fx3 = (v) => (typeof v === 'number' && isFinite(v) ? v.toExponential(3) : '—');
    const fx = (v) => (typeof v === 'number' && isFinite(v) ? v.toExponential(4) : '-'), ua = uAbs ? ' ' + uAbs : '';
    const RM = RES && RES.metrics;
    const UND = (RM && RM.undefined) || {};
    const mq = (k) => (UND[k] ? 'undefined' : RM && typeof RM[k] === 'number' ? fx(RM[k]) : '-');
    const report = RM ? [
      { name: 'Global errors (pooled over all test runs)', rows: [['L2 error', mq('L2_error')], ['Relative L2 error', mq('relative_L2_error')], ['Linf error', mq('Linf_error')], ['Relative Linf error', mq('relative_Linf_error')], ['RMSE', mq('RMSE')], ['MAE', mq('MAE')]] },
      { name: 'Statistical fit', rows: [['R2 score', UND.R2 ? 'undefined' : fxd(RM.R2, 6)], ['Explained variance', UND.explained_variance ? 'undefined' : fxd(RM.explained_variance, 6)]].concat(RM.energy_norm_error !== undefined ? [['Energy (H1) norm error', fx(RM.energy_norm_error)]] : []) },
      { name: 'Your metrics (register_metric)', rows: Object.keys(RM).filter((k) => typeof RM[k] === 'number' && ['time_avg_rel_L2_error', 'L2_error', 'relative_L2_error', 'Linf_error', 'relative_Linf_error', 'RMSE', 'MAE', 'R2', 'explained_variance', 'energy_norm_error', 'relative_energy_norm_error'].indexOf(k) < 0).map((k) => [k, fx(RM[k])]) },
      { name: 'Error distribution (pointwise)', rows: [['Median |error|', RM.quantiles ? fx(RM.quantiles.median_signed_error !== undefined ? RM.quantiles.median_error : (RM.quantiles.median_abs_error !== undefined ? RM.quantiles.median_abs_error : NaN)) : '-'],
        ['95th percentile |error|', RM.quantiles ? fx(RM.quantiles.p95_error) : '-'],
        ['Median signed error (FOM - ROM)', RM.quantiles ? fx(RM.quantiles.median_signed_error !== undefined ? RM.quantiles.median_signed_error : RM.quantiles.median_error) : '-']] },
      { name: isTr ? 'Time and parameter dependent' : 'Parameter dependent', rows: [['Average relative L2 over samples', mq('time_avg_rel_L2_error')], ['Mean error over test runs (%)', fx(meanRel * 100)], ['Max error over test runs (%)', fx(maxRel * 100)], ['Median speed-up over test runs vs. ' + speedBaseline, speedText]] }
    ].concat(Object.keys(UND).length ? [{ name: 'Undefined metrics (not computed, and why)', rows: Object.keys(UND).map((k) => [k, UND[k]]) }] : [])
      .concat(samplingTiming ? [{ name: 'Sampling benchmark on the same reduced solver', rows: [
        ['Mean full-quadrature time (s)', fx(samplingTiming.galerkin_seconds.reduce((a, b) => a + b, 0) / samplingTiming.galerkin_seconds.length)],
        ['Mean sampled time (s)', fx(samplingTiming.sampled_seconds.reduce((a, b) => a + b, 0) / samplingTiming.sampled_seconds.length)],
        ['Timing protocol', samplingTiming.repeats + ' runs per test case, median time, ' + samplingTiming.blas_threads + ' BLAS thread']
      ] }] : [])
      .concat(noHR && STG.derived && STG.derived.quantities ? [{ name: 'Derived quantities (derived_quantities in Python hooks): FOM vs ROM', rows: STG.derived.quantities.map((q) => [q.name + (q.kind === 'field' ? ' (field ' + q.shape.join(' x ') + ')' : '') + ', mean / max rel. error %', fx3(q.mean_rel_error_pct) + ' / ' + fx3(q.max_rel_error_pct)]) }] : [])
      .map((s) => ({ name: s.name, rows: s.rows.map((r) => ({ k: r[0], v: r[1], c: '' })) })).map((s) => (s.rows.length ? s : { name: s.name, rows: [{ k: 'none defined (add Custom metrics under problem_def.py)', v: '', c: 'color: #5f6872' }] })) : [];
    const real = !!RM;
    const MGROUP = [['l2', 'L2, relative L2', /^(L2 error|Relative L2 error)$/], ['linf', 'Linf, relative Linf', /Linf/], ['rmse', 'RMSE, MAE', /^(RMSE|MAE)$/],
      ['r2', 'R2, explained var.', /^(R2 score|Explained variance)$/], ['q', 'Median, p95 error', /^(Median|95th)/], ['en', 'Energy norm (H1)', /Energy/]];
    const mOff = st.mOff || {};
    const mHidden = (k) => MGROUP.some((g) => mOff[g[0]] && g[2].test(k));
    const metricBoxes = MGROUP.map((g) => ({ l: g[1], on: !mOff[g[0]], go: () => set({ mOff: Object.assign({}, mOff, { [g[0]]: !mOff[g[0]] }) }) }));
    const nOver = knownRel.filter((v) => v > TGT).length;
    const nUndefined = rel.length - knownRel.length;
    const EXL = PB.experiments || [];
    const exps = EXL.slice().reverse().map((x, k) => {
      const metrics = x.metrics || {}, config = x.config || {};
      return { id: 'e' + (EXL.length - k), cfg: x.name + ' (' + x.time.replace('T', ' ') + ')',
        stage: x.stage || '—', modes: config.n_modes ?? '—', energy: fx(metrics.energy_norm_error),
        te: fx(metrics.relative_L2_error), spd: Number.isFinite(metrics.mean_speedup) ? metrics.mean_speedup.toFixed(1) + 'x' : '—' };
    });
    if (id === 'hooks') { chartPts = false; plotTitle = 'Where the hooks are called'; }
    const resEmpty = isRes && !RES && !['cmp', 'exp', 'tradeoff'].includes(st.rtab);
    if (resEmpty) { bars = []; dots = []; hlines = []; labels = []; paths = []; rects = []; line = ''; showLine = false; chartPts = false; plotTitle = noHR ? 'No ROM results yet' : 'No ' + cur.name + ' results yet';
      noData = evaluationNote || 'Click ' + resultAction + ' to measure accuracy on the held-out test runs.'; }

    // never hand a non-finite coordinate or label to the chart
    { const okN = (...v) => v.every((x) => typeof x !== 'number' || isFinite(x)), badT = /NaN|Infinity|undefined/;
      bars = bars.filter((q) => okN(q.x, q.y, q.w, q.h)); dots = dots.filter((q) => okN(q.x, q.y, q.r)); hlines = hlines.filter((q) => okN(q.x1, q.y1, q.x2, q.y2));
      rects = rects.filter((q) => okN(q.x, q.y, q.w, q.h)); paths = paths.filter((q) => !badT.test(q.d)); labels = labels.filter((q) => okN(q.x, q.y) && !badT.test(String(q.t))); }
    const bandDefs = [['pre', 20, 220, '#eef4f9'], ['solve', 246, 290, '#f1f6ef'], ['post', 542, 198, '#f6f1fa']];
    const bands = bandDefs.map((b) => ({ x: b[1], w: b[2], fill: b[3], tx: b[1] + b[2] / 2, name: PH[b[0]] }));
    const perPhase = { pre: [], solve: [], post: [] }; HP.forEach((h) => perPhase[h[2]].push(h));
    const tl = [];
    bandDefs.forEach((b) => { const list = perPhase[b[0]]; list.forEach((h, i) => {
      const x = b[1] + (i + 0.5) * b[2] / list.length, up = (tl.length % 2) === 0, on = hookOn(h[0]);
      tl.push({ x, r: 7, fill: on ? PY : '#fff', stroke: on ? PY : '#9aa4ae', name: h[1], fn: on ? h[0] : 'not defined', fc: on ? PY : '#8b949e', ly: up ? 66 : 144, ty: up ? 58 : 160, fy: up ? 74 : 174 }); }); });

    const finiteMean = (v) => v?.length && v.every(Number.isFinite) ? v.reduce((a, b) => a + b, 0) / v.length : NaN;
    const comparisonRuns = Object.entries(methodResults).map(([method, run]) => [method.toUpperCase(), run]);
    if (STG.rom) comparisonRuns.unshift(['Galerkin ROM', STG.rom]);
    const comparisonGrid = 'display: grid; grid-template-columns: 1fr 1.35fr .65fr .8fr .8fr .85fr 1.2fr; min-width: 730px; font-size: 13px;';
    const rows = comparisonRuns.map(([name, r]) => {
      const speeds = PB.boundary_cubature ? timingFor(r.method, r)?.speed_up : r.speed_up;
      const spd = median(speeds), err = finiteMean(r.rom_error_percent);
      return { name, n: r.rom_error_percent?.length ?? 0, err: Number.isFinite(err) ? fx(err) : '—',
        max: Number.isFinite(err) ? fx(Math.max(...r.rom_error_percent)) : '—',
        elapsed: Number.isFinite(r.evaluation_seconds) ? r.evaluation_seconds.toFixed(1) + ' s' : '—',
        spd: Number.isFinite(spd) ? spd.toFixed(1) + '×' : '—', finished: r.finished || '—',
        meanError: Number.isFinite(err) ? err : Infinity };
    }).sort((a, b) => a.meanError - b.meanError);
    const dv = ph.dv(st.p1, st.p2);
    const hyperSamplingStats = boundarySampling ? [
      [boundarySampling.sampled_facets + ' / ' + boundarySampling.total_facets, 'boundary facets'],
      [boundarySampling.sampled_quadrature_points + ' / ' + boundarySampling.total_quadrature_points, 'surface quadrature points']
    ] : HYM ? [[HYM.n_active_elements + ' / ' + HYM.n_elements, 'elements visited'],
      [(HYM.n_active_elements / HYM.n_elements * 100).toFixed(2) + '%', 'of the mesh']] : [];
    const fitTime = Number.isFinite(HYM?.train_seconds) ? HYM.train_seconds.toFixed(2) + ' s' : '';
    // mesh quality from the mesh stage (viz.mesh_quality): four tiles under the problem tiles
    const MQ = STG.mesh && STG.mesh.quality, g3 = (x) => (Number.isFinite(x) ? Number(x.toPrecision(3)).toString() : '—');
    const MB = STG.mesh && STG.mesh.repair ? STG.mesh.repair.before : null;     // quality before Mesh repair
    const was = (k) => (MB && Number.isFinite(MB[k]) && MB[k] !== MQ[k] ? ' (was ' + g3(MB[k]) + ')' : '');
    const meshQualityStats = !MQ || !Number.isFinite(MQ.h_min) ? [] : [
      Number.isFinite(MQ.shape_min) ? [g3(MQ.shape_min) + (was('shape_min') || ' (mean ' + g3(MQ.shape_mean) + ')'), 'worst shape quality (1 = equilateral)']
        : Number.isFinite(MQ.jac_min) ? [g3(MQ.jac_min) + (was('jac_min') || ' (mean ' + g3(MQ.jac_mean) + ')'), 'worst Jacobian ratio (1 = undistorted)']
          : [g3(MQ.grading), 'size grading (longest / shortest element)'],
      Number.isFinite(MQ.aspect_max) ? [g3(MQ.aspect_max) + (was('aspect_max') || ' (mean ' + g3(MQ.aspect_mean) + ')'), 'worst aspect ratio (longest / shortest edge)'] : [String(MQ.n_elements), 'elements'],
      [g3(MQ.h_min) + ' – ' + g3(MQ.h_max), 'element edge length'],
      [MQ.n_degenerate ? MQ.n_degenerate + ' flat or folded' + was('n_degenerate') : String(MQ.n_poor || 0) + was('n_poor'), MQ.n_degenerate ? 'elements: fix the mesh' : MQ.n_poor ? 'poor elements (shape < 0.2 or aspect > 10)' : 'poor elements: mesh looks good']];
    const S = {
      problem: [[PB.n_dofs ? PB.n_dofs.toLocaleString() : '—', 'DOFs'], [PB.n_elements ? PB.n_elements.toLocaleString() : '—', 'elements'], [ph.vector ? 'vector' : 'scalar', 'unknown'], [String(hookNames.length), 'Python hooks defined']].concat(meshQualityStats),
      snap: greedy ? (STG.greedy ? [[String(STG.greedy.n_fom_solves), 'full-model solves'], [STG.greedy.history.length ? STG.greedy.history[STG.greedy.history.length - 1].max_indicator.toExponential(1) : '—', 'worst indicator'], ['1e-' + gTgt, 'target'], [String(STG.greedy.n_modes), 'modes']]
        : [['—', 'full-model solves (Run greedy)'], ['—', 'worst indicator'], ['1e-' + gTgt, 'target'],
          // greedy chooses its training points and holds out its own test runs: the fixed-sample split does not apply
          ['≤ ' + gRuns + ' / ' + (SG.n_test !== undefined ? Math.max(0, parseInt(SG.n_test, 10) || 0) : 4), 'greedy runs / test runs (planned)']])
        : [[String(N), FOM ? 'full-model runs' : 'full-model runs (planned)'], [ph.perRun, 'snapshots per run'], [nTrain + ' / ' + nVal + ' / ' + nTest, 'train / val / test'], [curSplit.label.split(' ')[0], 'split strategy']],
      basis: RE ? [[String(STG.basis ? STG.basis.n_sel : modes), STG.basis ? 'modes in the stored basis' : 'modes kept'], [String(nTrain), 'training runs used'],
        [((1 - Math.pow(RE[Math.max(0, nStats - 1)] || 0, 2)) * 100).toFixed(4) + '%', 'variance captured (training)'], [(RE[Math.max(0, nStats - 1)] || 0).toExponential(1), 'reconstruction error (training)']]
        : [['—', 'modes (Compute SVD)'], [String(nTrain), FOM ? 'training runs' : 'training runs (planned)'], ['—', 'variance captured'], ['—', 'reconstruction error']],
      hyper: noHR ? [['Off', 'hyper-reduction']] : [...(HYM ? hyperSamplingStats : [['—', boundaryMethod ? 'boundary facets (press Train)' : 'elements (press Train)']]),
        [fitTime || '—', 'model fitting time']],
      online: query ? [[(query.rom_seconds * 1000).toFixed(2) + ' ms', 'ROM solve (RomQuery)'], [Number.isFinite(query.speedup) ? query.speedup.toFixed(1) + 'x' : '—', 'solve speed-up'],
        measured !== null ? [measured.toExponential(2) + ' %', 'measured relative error']
          : absError !== null ? [absError.toExponential(2), 'measured absolute error']
          : [estOn && qVal !== null ? qVal.toExponential(2) + ' %' : '—', estOn ? estimateName : 'error indicator'],
        [qOut ? 'outside range (' + (query.outside_by || 0).toFixed(2) + ')' : query.sparse ? 'in range, far from training points' : 'in range', 'query point']] : [['—', 'ROM solve (press Solve)'], ['—', 'speed-up'], ['—', estOn ? estimateName : 'error indicator'], [FOM ? (queryFraction(0) < 0 || queryFraction(0) > 1 ? 'outside range' : inRange ? 'in range' : 'in range, far from training points') : '—', 'query point']],
      results: RES ? [[pct(meanRel * 100), 'mean relative error over ' + nEval + ' test runs'], [pct(maxRel * 100), 'max relative error (test runs)'],
        [RM && !UND.R2 ? fxd(RM.R2, 6) : '—', 'R2 score (pooled over test runs)'], [speedText, 'median speed-up vs. ' + speedBaseline]]
        : [['—', 'mean relative error % (Evaluate ROM)'], ['—', 'max relative error %'], ['—', 'R2 score (pooled)'], ['—', 'median speed-up']],
      hooks: [[String(F.length), 'Python functions in the problem files'], [String(hookNames.length), 'hooks defined'], [String(HP.length), 'hook points (skrom.workflow.hooks)'],
        [(window.STUDIO && window.STUDIO.failed[PB.study + '/check']) ? 'failed' : st.tested ? 'checked' : '—', 'last check']]
    }[id].map((a) => ({ v: a[0], l: a[1] }));

    const hk = (s) => s.toLowerCase().replace(/[^a-z0-9]+/g, '_');
    const slug = (s) => String(s).toLowerCase().replace(/[^a-z0-9]+/g, '_').replace(/^_+|_+$/g, '').slice(0, 48);
    const isDyn = isTr, rc = st.dist === 'rain' ? 'True' : 'False', lg = st.escale === 'log' ? 'True' : 'False';
    // ---- mapping to the scikit-rom repository -------------------------------------------------
    const REPO = {};
    Object.keys(PROBLEMS).forEach((k) => { const Q = PROBLEMS[k]; REPO[k] = { path: Q.rel, cls: Q.problem_class, more: Object.keys(PROBLEMS).filter((j) => j !== k && PROBLEMS[j].category === Q.category).join(', ') || 'none' }; });
    const rp = REPO[physKey];
    const folder = rp.path.split('/').pop();
    const NEWTAG = '# NEW, not in scikit-rom yet: ';
    const WFI = 'from skrom.workflow import *';
    const L = (a) => a.join('\n');
    const muTxt = queryMu().map((v) => String(+v.toPrecision(6))).join(', ');
    const hyVar = cur.id + '_data';
    const solAttr = noHR ? 'rom.rom_solutions' : 'rom.hyper_rom_solutions';
    const errAttr = noHR ? 'rom.rom_error' : 'rom.hyper_rom_error';
    const spdAttr = noHR ? 'rom.speed_up' : 'rom.hyper_speed_up';

    const realDef = L([
      '# ' + rp.path + '/problem_def.py   (what scikit-rom reads today)',
      'from skrom.problem_classes.masterclass import Problem, register_problem',
      '',
      '@register_problem(PROBLEM_NAME)',
      'class ' + rp.cls + '(Problem):',
      '    def domain(self):          # domain.py      -> mesh, basis, free_dofs, dirichlet_dofs, dirichlet_value',
      '    def bilinear_forms(self):  # bilinear_forms.py',
      '    def linear_forms(self):    # linear_forms.py',
      '    def properties(self):      # properties.py  -> ' + H[0].name + ', ' + H[1].name,
      '    def parameters(self, n):   # params.py      -> params, param_ranges, train_mask, test_mask',
      '    def fom_solver(self, cls, param):',
      '    def rom_solver(self, cls, param):',
      '    def hyper_rom_solver_ecsw(self, cls, param):   # also _ecm, _deim, _gnat; only the ones you use',
      '',
      '',
      '# Proposed declarative layer (new). It would generate the panels above from one class.',
      ''
    ]);

    const imp = isDyn ? 'from skrom.rom.rom_error_est_t import (\n    compute_rom_error_metrics_flat,\n    generate_rom_error_report,\n    plot_rom_param_diagnostics_t,\n)\n\n' : 'from skrom.rom.rom_error_est import (\n    compute_rom_error_metrics_flat,\n    generate_rom_error_report,\n    plot_rom_error_diagnostics_flat,\n)\n\n';
    const getU = 'u_test = S[test_mask]                      # ' + (isDyn ? '(' + nTest + ', n_t, n_dof)' : '(' + nTest + ', n_dof)') + '\nu_rom = np.asarray(' + solAttr + ')\nrel_err, speedup = ' + errAttr + ', np.asarray(' + spdAttr + ')\n';
    const met = 'metrics = compute_rom_error_metrics_flat(u_test, u_rom, K=K' + (isDyn ? ', time_axis=1' : '') + ')\n';
    const flatPlot = 'figs = plot_rom_error_diagnostics_flat(\n    u_test, u_rom, rel_err, speedup,\n    sim_axis=["Full model", "' + (noHR ? 'ROM' : cur.name.split(' ')[0]) + '"], metrics=metrics,\n    use_raincloud=' + rc + ',\n)\n';
    const tPlot = 'out = plot_rom_param_diagnostics_t(\n    u_test, u_rom,\n    speedup_per_param=speedup,\n    log_error=' + lg + ', use_raincloud=' + rc + ',\n)\n';
    const resCode = imp + getU + met + ({
      report: 'generate_rom_error_report(metrics, name="ROM Accuracy Report")',
      parity: (isDyn ? 'figs = plot_rom_error_diagnostics_flat(\n    u_test.reshape(-1, n_dof), u_rom.reshape(-1, n_dof), rel_err, speedup,\n    sim_axis=["Full model", "ROM"], metrics=metrics,\n)\n' : flatPlot) + 'figs["comparison"]',
      dist: isDyn ? tPlot + 'out["rel_err_p"]' : flatPlot + 'figs["relative_error"]',
      speed: isDyn ? tPlot + 'out["speedup_per_param"]' : flatPlot + 'figs["speedup"]',
      param: isDyn ? tPlot + 'out["rel_err_pt"]   # per parameter, per timestep' : 'plt.bar(range(' + nTest + '), 100 * metrics["relative_L2_error_time"])',
      time: tPlot + 'out["rel_err_pt"][' + (trun - 1) + ']',
      cmp: L([
        'report = {"ROM": metrics}',
        'for name, data in {"ECSW": ecsw_data, "ECM": ecm_data, "DEIM": deim_data}.items():',
        '    rom.run_hyper_rom_simulation(data)          # cache_rom_result keeps each method',
        '    report[name] = compute_rom_error_metrics_flat(',
        '        u_test, np.asarray(rom.hyper_rom_solutions), K=K)',
        '',
        'rom_explorer_from_problem(rom, display_widget=True)   # every cached model, side by side',
        '',
        WFI,
        'cache_rom_result(rom, "ROM", rom.rom_solutions, rom.rom_error, rom.speed_up)',
        'print(format_table(compare_results(rom)))     # ranked by mean error'
      ]),
      exp: L([WFI,
        'def score(cfg, mask):',
        '    r = workflow.rom_simulation(V_sel=U[:, :cfg["n_modes"]], n_sel=cfg["n_modes"],',
        '                                train_ref=train_ref, test_mask=mask)',
        '    r.run_rom_simulation()',
        '    return {"val_mean_pct": float(np.mean(r.rom_error))}',
        '',
        'search = RomSearch(lambda c: score(c, split.val), {"n_modes": [4, 8, 12, 16]},',
        '                   log=ExperimentLog())         # ROM_data/experiments.jsonl',
        'search.run()',
        'print(format_table(search.rows()))            # the Experiments table',
        'final = search.promote(lambda c: score(c, split.test))   # test set read once',
        'print(split.summary())'])
    })[st.rtab];

    const sampCall = useList ? 'np.asarray(LISTED_POINTS, dtype=float)   # ' + perSet + ' points from the Snapshots table / CSV' : st.sampler === 'Python' ? 'my_sampler(param_ranges, ' + N + ')' : st.sampler === 'Latin hyp.' ? 'generate_lhs(' + PB.n_params + ', ' + N + ', param_ranges)' : st.sampler === 'Gaussian' ? 'generate_gaussian_samples(...)   # arguments as written in params.py' : 'generate_sobol(' + PB.n_params + ', ' + N + ', param_ranges, seed=' + (Number(SMP.train_seed) || 0) + ')';
    const snapCode = L([
      '# params.py  (Problem.parameters)',
      'params = ' + sampCall,
      'train_mask, test_mask = train_test_split(' + N + ', train_percentage=' + ((N - nTest) / N).toFixed(2) + ')',
      '',
      '# notebook',
      ...(RUN.parallel && Number(RUN.workers) > 1 ? ['from skrom.studio import parallel',
        'parallel.prefill(folder, ' + runArg + ', ' + RUN.workers + ', mode=parallel.choose_mode("' + (RUN.mode || 'auto') + '", equation_type))   # threads or processes fill ckpt/'] : []),
      'workflow = master                            # skrom.problem_classes.masterclass',
      'sim = workflow.fom_simulation(num_snapshots=' + runArg + ')',
      RUN.parallel && Number(RUN.workers) > 1 ? 'sim.run_simulation()                          # loads the prefilled checkpoints in sample order' : 'sim.run_simulation()',
      '# one checkpoint per run in ckpt/, results saved to ROM_data/',
      '',
      'rom_data = workflow.rom_simulation()          # reloads ROM_data/',
      'S = np.asarray(rom_data.fos_solutions)',
      'param_list = rom_data.param_list',
      'train_mask, test_mask = rom_data.train_mask, rom_data.test_mask',
      'plot_parameter_samples(param_list[train_mask], param_list[test_mask])',
      '',
      WFI,
      'split = train_val_test_split(param_list, ' + (nVal / N).toFixed(2) + ', ' + (nTest / N).toFixed(2) + ',',
      '    method=' + ({ random: "'random'", strat: "'stratified'", extrap: "'extrapolation'" })[curSplit.id] + ', seed=' + (Number(SMP.train_seed) || 0) + ', param_range=rom_data.param_range)   # ' + nTrain + ' / ' + nVal + ' / ' + nTest,
      'plot_parameter_samples(param_list[split.train], param_list[split.test], validation_params=param_list[split.val])'
    ]);
    const greedyCode = L([WFI,
      'pool = ' + (SG.fresh_pool !== false ? 'lambda it: ' : '') + (SMPd.sampler || 'generate_sobol') + '(...)   # ' + Math.max(4, parseInt(st.gPool, 10) || 2 * N) + ' candidate points' + (SG.fresh_pool !== false ? ', a new pool each iteration' : '') + '; only the picked ones are solved',
      'greedy = residual_greedy(',
      '    prob, fom_simulation(...), pool,   # candidates scored by the full-order residual of the lifted ROM solution',
      '    tol=1e-' + gTgt + ', max_iter=' + gRuns + ', modes_per_step=' + Math.max(1, parseInt(st.gBatch, 10) || 1) + ', inner="h1", affine=True,',
      '    workers=' + (SG.workers ?? (RUN.parallel ? RUN.workers : null) ?? 'min(4, os.cpu_count())') + ',',
      ')',
      'V_sel, train_ref = greedy.V, greedy.ref',
      'greedy.history                      # n_modes, max_indicator per iteration'
    ]);
    const basisCode = L([
      'S_train = S[' + (st.msel === 'tol' ? 'train_mask' : 'split.train') + ']',
      (ROMC.reference || 'mean') === 'mean' ? 'train_ref = S_train.mean(axis=0)              # centering reference: training mean' : (ROMC.reference === 'initial' ? 'train_ref = S_train[0, 0]                      # centering reference: initial state' : 'train_ref = np.zeros(S_train.shape[-1])       # no centering'),
      'n_sel, U, sigma = svd_mode_selector(',
      '    S_train - train_ref, tolerance=1e-' + st.tol + ',',
      '    modes=True, return_singular_values=True,',
      ')'
    ].concat(st.msel === 'tol' ? [] : st.msel === 'n' ? ['n_sel = ' + modes + '                                   # fixed number of modes']
      : st.msel === 'ec' ? ['', WFI, 'ec = energy_closure(...)                      # energy on the POD subspaces of the training runs', 'n_sel = ec.select(tol=' + EC_TOL.toExponential(0) + ')']
      : ['', WFI, 'curve = mode_convergence(U, S_train, S[split.val], train_ref)   # or rom_validation_curve(...)', 'n_sel = select_modes(curve, rule="' + (st.msel === 'val' ? 'min' : '1se') + '")   # -> ' + modes, 'curve.plot()'])
      .concat(['V_sel = U[:, :n_sel]                          # ' + modes + ' modes', 'pod_mode_explorer(V_sel, basis=rom_data.basis, mean=train_ref, singular_values=sigma[:n_sel])']));
    const romLine = 'rom = workflow.rom_simulation(V_sel=V_sel, n_sel=n_sel, train_ref=train_ref)';
    const J = (o) => (o && Object.keys(o).length ? Object.keys(o).map((k) => k + '=' + (o[k] === true ? 'True' : o[k] === false ? 'False' : o[k] === null ? 'None' : typeof o[k] === 'string' ? "'" + o[k] + "'" : JSON.stringify(o[k]))).join(', ') : 'defaults');
    const hkw = (m) => { const t = ((SD && SD.hyper) || {})[m]; const s = t && t.train ? J(t.train) : 'defaults'; return s === 'defaults' ? '' : ', ' + s; };
    const HY = {
      ecsw: ['G = collect_hyperreduction_snapshots(', '    "ecsw", S_train - train_ref, train_ref, V_sel, reconstruct_solution,', '    Residual, param_list[train_mask], prob.assemble_kwargs,', ')', 'ecsw_data = train_hyperreduction("ecsw", G' + hkw('ecsw') + ')', 'plot_ecsw_weights(ecsw_data.weights)'],
      ecm: ['G = collect_hyperreduction_snapshots(', '    "ecm", S_train - train_ref, train_ref, V_sel, reconstruct_solution,', '    Residual, param_list[train_mask], prob.assemble_kwargs,', ')', 'ecm_data = train_hyperreduction("ecm", G, n_elements=basis.nelems, n_gauss_points=basis.dx.shape[1]' + hkw('ecm') + ')'],
      deim: ['F = compute_nonlinear_snapshots(prob.fom_rhs, S_train, param_list[train_mask])[:, free_dofs]', 'deim_data = train_hyperreduction("deim", F, basis=rom_data.basis, reduced_basis=V_sel[free_dofs], free_dofs=free_dofs' + hkw('deim') + ')', 'plot_deim_weights(deim_data.weights)'],
      gnat: ['R_snap = collect_hyperreduction_snapshots("gnat", rom.gnat_residual_snapshots)', 'gnat_data = train_hyperreduction("gnat", R_snap, basis=rom_data.basis, free_dofs=free_dofs' + hkw('gnat') + ')', '# the problem class defines hyper_rom_solver_gnat(cls, param)']
    };
    const boundaryStride = (((SD && SD.hyper) || CFG.hyper || {})[cur.id] || {}).snapshot_stride || 1;
    const hyperCode = noHR ? L(['# Evaluate the Galerkin ROM in Results.'])
      : boundaryMethod ? L(['cubature = prob.boundary_cubature()',
        hyVar + ' = cubature.train("' + cur.id + '", V_sel, S[train_mask], stride=' + boundaryStride + hkw(cur.id) + ')',
        'print(' + hyVar + '.metadata)'])
      : L((cur.id === 'ecsw' || cur.id === 'ecm' ? ['Residual = LinearFormROM(R, rom_data.basis, V_sel, free_dofs=free_dofs)'] : []).concat(HY[cur.id]).concat(['print(' + hyVar + '.active_elements.size, "elements kept")', 'save_hyperreduction_vtk(rom_data.basis, ' + hyVar + ', "vtk_files/' + cur.id + '_sampling.vtk")']));
    const onlineCode = L([
      WFI, 'mu = np.array([' + muTxt + '])',
      queryMethod === 'none' ? 'q = RomQuery(workflow, V_sel, train_ref)' : 'q = RomQuery(workflow, V_sel, train_ref, hyper_data=data)  # trained ' + queryModelName,
      'u, seconds = q.rom_solve(mu)',
      'plot_rom_snapshot(mu[None], {"' + queryModelName + '": u[None]}, basis=rom.basis)'
    ].concat(queryEstimator === 'off' ? [] : ['', 'ParameterDomain(rom.param_range, param_list[train_mask]).check(mu)']
        .concat(queryEstimator === 'resid' ? ['K = lambda mu: prob.matrices(prob, prob.assemble_kwargs(mu))["stiffness"]', 'f = lambda mu: prob.load(prob, prob.assemble_kwargs(mu))', 'res = ResidualIndicator(K, f, free_dofs=free_dofs, alpha=lambda mu: stability_constant(K(mu), free_dofs))', 'res(mu, u)["rel_bound_pct"]']
          : ['q.set_basis(V_sel[:, :-1])', 'u_coarse, _ = q.rom_solve(mu)', 'hierarchical_indicator(u, u_coarse)   # percent']))
      .concat(queryFomFlags[queryTable.selected] ? ['', 'v = q.verify(mu, rom_result=(u, seconds))', 'v["rel_error_pct"], v["speedup"]'] : []));

    const fname = (curFn.code.match(/def\s+(\w+)/) || [0, 'my_function'])[1];
    const FILE = { 'Bilinear form': 'bilinear_forms.py', 'Linear form': 'linear_forms.py', 'Boundary load': 'linear_forms.py', 'Time-dependent load': 'linear_forms.py',
      'Material law': 'properties.py', 'Source term': 'properties.py', 'Damping model': 'properties.py', 'Parameter sampler': 'params.py' };
    const READER = { 'params.py': 'parameters', 'properties.py': 'properties', 'bilinear_forms.py': 'bilinear_forms', 'linear_forms.py': 'linear_forms' };
    const fnHead = curFn.file ? '# ' + PB.rel + '/' + curFn.file : '';
    const fnCode = (fnHead ? fnHead + '\n' : '') + curFn.code;

    // ---------------- problem folder panel: real files, real scikit-fem
    const REFDIM = { RefLine: 1, RefTri: 2, RefQuad: 2, RefTet: 3, RefHex: 3, RefWedge: 3 };
    const baseEl = PB.element.replace(/^ElementVector\((\w+)\)$/, '$1');
    const curRef = SKFEM.elements[baseEl];
    const meshOf = (cls) => (SKFEM.meshes[cls] || {}).refdom;
    const meshList = Object.keys(SKFEM.meshes).filter((m) => REFDIM[meshOf(m)] === PB.dim && (m === PB.mesh_class || Object.keys(SKFEM.compat.meshes[m] || {}).length));
    const skv = (k, d) => (st.sk[k] === undefined ? d : st.sk[k]);
    const skSet = (k) => (e) => set({ sk: Object.assign({}, st.sk, { [k]: e.target.value }) });
    const mCls = skv('mesh', PB.mesh_class);
    const cMesh = SKFEM.compat.meshes[mCls] || {};
    const initList = Object.keys(cMesh);
    const initRaw = skv('init', 'as in domain.py');
    const initSel = /^(as in|Mesh\.load)/.test(initRaw) || initList.indexOf(initRaw) >= 0 ? initRaw : 'as in domain.py';
    const cEnt = cMesh[initSel] || cMesh.init_refdom || cMesh[initList[0]];
    const elList = cEnt ? cEnt.elements.slice() : Object.keys(SKFEM.elements).filter((e) => SKFEM.elements[e] === meshOf(mCls) && !/^Element(Vector|Composite|DG|Global|H1|Hcurl|Hdiv)/.test(e)).sort();
    const canRefine = !cEnt || cEnt.refine;
    const elRaw = skv('el', baseEl);
    const elSel = elList.indexOf(elRaw) >= 0 || (elRaw === baseEl && mCls === PB.mesh_class && initSel === 'as in domain.py') ? elRaw : (elList.indexOf(baseEl) >= 0 ? baseEl : elList[0]);
    const elArgs = (el) => SKFEM.compat.element_args[el] || '';
    const meshFile = (PB.other_files || []).find((f) => /\.(msh|vtk|vtu|xdmf|med|npz)$/.test(f) && (PB.files['domain.py'] || '').indexOf(f) >= 0);
    const sampler = ((PB.files['params.py'] || '').match(/generate_(sobol|lhs|gaussian_samples)/) || ['generate_sobol'])[0];
    const fileOf = { domain: ['domain.py'], params: ['params.py'], properties: ['properties.py'], forms: ['bilinear_forms.py', 'linear_forms.py'], solver: ['problem_def.py'], hyper: ['problem_def.py'] }[st.pfile] || ['domain.py'];
    const yes = (b) => (b ? 'implemented' : 'not implemented');
    const meshQualityText = () => {
      const q = (STG.mesh || {}).quality, r = (x) => (Number.isFinite(x) ? Number(x.toPrecision(3)).toString() : '—');
      if (!q) return 'press load_domain to compute';
      if (!Number.isFinite(q.h_min)) return 'not available for ' + PB.mesh_class;
      return [Number.isFinite(q.shape_min) ? 'shape quality ' + r(q.shape_min) + ' to 1 (mean ' + r(q.shape_mean) + ')' : '',
        Number.isFinite(q.jac_min) ? 'Jacobian ratio ' + r(q.jac_min) + ' to 1 (mean ' + r(q.jac_mean) + ')' : '',
        Number.isFinite(q.aspect_max) ? 'aspect ratio up to ' + r(q.aspect_max) : 'size grading ' + r(q.grading),
        'edges ' + r(q.h_min) + ' to ' + r(q.h_max),
        (q.n_poor || 0) + ' poor, ' + (q.n_degenerate || 0) + ' flat or folded'].filter(Boolean).join('; ');
    };
    const pRowsBy = {
      domain: [['Loaded by', 'Problem.domain() -> domain_(); skrom.fom.fem_utils.load_domain(self)'], ['Mesh', PB.mesh_class + (meshFile ? '  (Mesh.load("' + meshFile + '"), meshio ' + SKFEM.meshio + ')' : '')],
        ['Size', PB.n_vertices + ' vertices, ' + PB.n_elements + ' elements, ' + PB.n_facets + ' facets (' + PB.n_boundary_facets + ' on the boundary)'],
        ['Mesh quality', meshQualityText()],
        ['Named boundaries', PB.boundaries.length ? PB.boundaries.join(', ') : 'none (Dirichlet dofs picked in domain_)'],
        ['Subdomains', PB.subdomains.length ? PB.subdomains.join(', ') : PB.regions.length ? 'basis_regions: ' + PB.regions.join(', ') : 'none'],
        ['Element', PB.element], ['Basis', 'CellBasis, N = ' + PB.n_dofs + ' dofs, ' + PB.n_qp + ' quadrature points per element'],
        ['Dirichlet dofs', PB.n_dirichlet === null ? 'set in problem_def.py' : String(PB.n_dirichlet)], ['domain_() returns', PB.domain_keys.join(', ')]],
      params: PB.param_names.map((n, i) => [n, fmtv(PB.param_range[i][0]) + ' to ' + fmtv(PB.param_range[i][1])])
        .concat([['Returns', 'params, param_ranges, train_mask, test_mask']]),   // sampler and counts: Snapshots panel only
      properties: H.filter((h) => h.file === 'properties.py').map((h) => [h.name, h.sig]),
      forms: H.filter((h) => /forms\.py$/.test(h.file)).map((h) => [h.name, h.kind + ' ' + h.sig + '  (' + h.file + ')']),
      solver: [['Class', PB.problem_class + '(Problem)'], ['Full-order solver', PB.solver], ['Snapshot shape', PB.snapshot_shape.join(' x ')], ['Notebook', PB.notebooks.length ? PB.notebooks.join(', ') : 'none']],
      hyper: ['deim', 'ecsw', 'ecm', 'gnat'].map((m) => ['hyper_rom_solver_' + m, yes(PB.hyper_implemented[m])])
    };
    const pRows = (pRowsBy[st.pfile] || pRowsBy.domain).map((r) => ({ k: r[0], v: String(r[1]) }));
    const linSolvers = ['as in problem_def.py', 'skfem.solve (scipy direct)', 'skfem.solver_iter_pcg', 'skfem.solver_iter_cg', 'skfem.solver_iter_krylov', 'skrom solve_linear(backend="petsc")', 'skrom petsc_solve_csr'];
    const opt = (id, l, api, o, d) => ({ l, api, o, v: skv(id, d), on: skSet(id) });
    const skBy = {
      domain: [opt('mesh', 'Mesh class', 'skfem.' + mCls, meshList, PB.mesh_class),
        opt('init', 'Constructor', 'Mesh.load / ' + mCls + '.init_*', ['as in domain.py'].concat(meshFile ? ['Mesh.load("' + meshFile + '")'] : []).concat(initList), 'as in domain.py'),
        opt('ref', 'Refinement', canRefine ? 'mesh.refined(n)' : 'mesh.refined(n): not supported by scikit-fem for ' + mCls + '.' + initSel, canRefine ? ['as in domain.py', '1', '2', '3'] : ['as in domain.py'], 'as in domain.py'),
        opt('op', 'Mesh operation', 'skfem.Mesh methods', ['none'].concat(['with_boundaries', 'with_subdomains', 'scaled', 'translated', 'smoothed', 'mirrored', 'remove_elements'].filter((m) => SKFEM.mesh_methods.indexOf(m) >= 0)), 'none'),
        opt('el', 'Element', 'skfem.element (those scikit-fem accepts on ' + mCls + ')', elList.indexOf(elSel) >= 0 ? elList : [elSel].concat(elList), elSel),
        opt('vec', 'Field', 'ElementVector wraps a scalar element', ['scalar', 'ElementVector(...)'], ph.vector ? 'ElementVector(...)' : 'scalar'),
        opt('qo', 'Quadrature order', 'Basis(mesh, element, intorder=)', ['default', '1', '2', '3', '4', '5', '6'], 'default')],
      forms: [opt('help', 'Form helpers', 'skfem.helpers', SKFEM.helpers, 'grad'), opt('model', 'Built-in forms', 'skfem.models', [].concat(...Object.keys(SKFEM.models).map((m) => SKFEM.models[m].filter((n) => /^[a-z]/.test(n) && SKFEM.helpers.indexOf(n) < 0).map((n) => m + '.' + n))), 'poisson.laplace'),
        opt('asm', 'Assembly', 'skfem', SKFEM.assembly, 'asm'), opt('fb', 'Boundary integrals', 'skfem bases', SKFEM.bases.filter((b) => b !== 'AbstractBasis'), 'FacetBasis')],
      solver: (/Eigen/.test(PB.solver) ? [opt('eig', 'Eigen solver', 'skfem', ['as in problem_def.py', 'skfem.solve_eigen', 'skfem.solver_eigen_scipy_sym', 'skfem.solver_eigen_scipy'], 'as in problem_def.py')] : [])
        .concat([opt('lin', 'Linear solver', 'scikit-fem or scikit-rom', linSolvers, 'as in problem_def.py'), opt('pc', 'Preconditioner', 'skfem / skrom', ['none', 'skfem.build_pc_ilu', 'skfem.build_pc_diag', 'skrom build_pc_amgsa'], 'none')])
        .concat(/Newton/.test(PB.solver) ? [opt('nt', 'Newton', 'skrom solve_fom_newton / newton_load_steps', ['as in problem_def.py', 'linear_method="gmres"', 'linear_method="cg"', 'linear_backend="petsc"', 'newton_load_steps'], 'as in problem_def.py')] : [])
        .concat(/Newmark/.test(PB.solver) ? [opt('ti', 'Time integrator', 'skrom.utils.dynamics.integrators', ['newmark_with_damping', 'wbz_alpha'], 'newmark_with_damping')] : []),
      params: [opt('smp', 'Sampler', 'skrom.rom.rom_utils', ['generate_sobol', 'generate_lhs', 'generate_gaussian_samples'], sampler), opt('spl', 'Train / test split', 'skrom.rom.rom_utils', ['as in params.py', 'train_test_split', 'sobol_train_test_split', 'latin_hypercube_train_test_split'], 'as in params.py')]
    };
    const skOpts = skBy[st.pfile] || [];
    const changed = skOpts.filter((o) => o.v !== (skBy[st.pfile] || []).find((x) => x.l === o.l).v || st.sk[{ 'Mesh class': 'mesh', Constructor: 'init', Refinement: 'ref', 'Mesh operation': 'op', Element: 'el', Field: 'vec', 'Quadrature order': 'qo' }[o.l]] !== undefined);
    const elExpr = (skv('vec', ph.vector ? 'ElementVector(...)' : 'scalar') === 'scalar' ? '' : 'ElementVector(') + elSel + '(' + elArgs(elSel) + ')' + (skv('vec', ph.vector ? 'ElementVector(...)' : 'scalar') === 'scalar' ? '' : ')');
    const initTxt = initSel;
    const tensorArgs = PB.bbox.slice(0, PB.dim).map((b) => 'np.linspace(' + fmtv(b[0]) + ', ' + fmtv(b[1]) + ', 21)').join(', ');
    const meshExpr = initTxt === 'as in domain.py' ? 'mesh' : /^Mesh\.load/.test(initTxt) ? mCls + '.load("' + meshFile + '")' : mCls + '.' + initTxt + '(' + (initTxt === 'init_tensor' ? tensorArgs : '') + ')';
    const domChange = st.pfile === 'domain' && Object.keys(st.sk).some((k) => ['mesh', 'init', 'ref', 'op', 'el', 'vec', 'qo'].indexOf(k) >= 0) ? [
      '# Edit to domain.py, written with scikit-fem ' + SKFEM.version].concat(initTxt === 'init_tensor' ? ['import numpy as np'] : []).concat(['from skfem import ' + [mCls, 'Basis', elSel].concat(/ElementVector/.test(elExpr) ? ['ElementVector'] : []).join(', '),
      'mesh = ' + meshExpr + (!canRefine || skv('ref', 'as in domain.py') === 'as in domain.py' ? '' : '.refined(' + skv('ref', '') + ')') + (skv('op', 'none') === 'none' ? '' : '.' + skv('op', '') + '(...)') + (initTxt === 'as in domain.py' ? '   # mesh as built by domain_()' : ''),
      'basis = Basis(mesh, ' + elExpr + (skv('qo', 'default') === 'default' ? '' : ', intorder=' + skv('qo', '')) + ')', '# then rerun fom_simulation: the snapshots in ROM_data/ no longer match this discretization', '', '']) : [];
    const otherChange = st.pfile !== 'domain' && Object.keys(st.sk).length && skOpts.some((o) => st.sk[Object.keys(st.sk).find((k) => o.on && skv(k) === o.v)] !== undefined) ? ['# Selected: ' + skOpts.map((o) => o.l + ' = ' + o.v).join('; '), '', ''] : [];
    const probCode = domChange.concat(otherChange).concat(fileOf.map((f) => '# ' + PB.rel + '/' + f + '\n' + (PB.files[f] || '# (no ' + f + ' in this folder)'))).join('\n');
    const pTabs = PFILES.map((x) => ({ name: x[1], go: () => set({ pfile: x[0] }),
      style: 'border: 1px solid ' + (st.pfile === x[0] ? A : '#c4cbd3') + '; background: ' + (st.pfile === x[0] ? A : '#fff') + '; color: ' + (st.pfile === x[0] ? '#fff' : '#1f2328') + '; padding: 3px 8px; border-radius: 5px; font-size: 12px; cursor: pointer' }));
    const pFns = H.filter((h) => fileOf.indexOf(h.file) >= 0).map((h) => ({ name: h.name, sig: h.sig, kind: h.kind, go: () => set({ stage: 6, fn: (F.find((x) => x.name === h.name && x.file === h.file) || {}).id || 'h0', tested: false }) }));
    // parameter values of stored runs (the sampled points, never a formula)
    const runMu = (i) => (FOM && i >= 0 && FOM.params[i] ? '(' + FOM.params[i].map(fmtv).join(', ') + ')' : 'not sampled yet');
    const nthTest = (k) => { const m = ((STG.split || FOM || {}).test_mask) || []; let c = 0; for (let i = 0; i < m.length; i++) if (m[i] && ++c === k) return i; return -1; };
    const S_run = window.STUDIO?.runningFor?.(PB.study) || '', stageBusy = S_run.indexOf(PB.study + ' / ') === 0 && !/ \/ record$/.test(S_run);
    const stageDone = { problem: PB.n_dofs > 0, snap: !!FOM, basis: !!BS, hyper: noHR || !!HYM, online: !!query }[id] !== false;
    const T = {
      problem: { title: PB.name, lead: String(PB.doc || PB.problem_class).replace(/[.\s]*$/, '') + '. Every value here is read from the problem folder and from scikit-fem.', gfx: PB.plot === 'grid' ? (PB.dim === 3 ? '3D mesh, slice ' + (PB.slice ? PB.slice.through : '') : 'Mesh and boundary') : '1D mesh', compute: 'load_domain', code: probCode },
      snap: { title: 'Snapshots', lead: greedy ? 'Greedy sampling decides where to solve the full model: score the candidate pool with the error indicator, solve at the worst point, rebuild the basis, repeat until the target is met.' : 'Solve the full model at sampled parameter values. These solutions train the reduced model.', gfx: FOM ? 'Run ' + Math.min(st.snap, N) + ': mu = ' + runMu(Math.min(st.snap, N) - 1) : 'No snapshots yet', compute: (greedy ? 'Fixed sample: ' : '') + (DATA.n_planned && DATA.n_stored >= DATA.n_planned ? 'Load the ' + DATA.n_planned + ' stored runs' : DATA.n_stored ? 'Run full model (' + DATA.n_stored + ' of ' + DATA.n_planned + ' stored, ' + (DATA.n_planned - DATA.n_stored) + ' to solve)' : 'Run full model'), code: greedy ? greedyCode : snapCode },
      basis: { title: 'Reduced basis (POD)', lead: 'Compress the snapshots into a few modes that capture almost all of the behaviour.', gfx: BS ? 'Mode ' + modeN + ' of ' + modeMax : 'No basis yet', compute: 'Compute SVD', code: basisCode },
      hyper: noHR ? { title: 'Hyper-reduction (optional)', lead: 'Optional. Leave it off for a plain Galerkin ROM, or pick a method for a bigger speed-up.', gfx: 'Full mesh assembled', compute: 'Continue without hyper-reduction', code: hyperCode }
        : { title: 'Hyper-reduction (optional)', lead: 'Assemble the reduced system from a few elements instead of the whole mesh.', gfx: cur.name + ' sampled elements', compute: 'Train ' + cur.name, code: hyperCode },
      online: { title: 'Parameter query', lead: 'Solve runs every row and saves each result as it finishes. Select any completed row to view its field. Sweep uses the selected row.', gfx: query ? (curQView === 'side' && selectedFomSaved ? 'Side by side · Full model vs ' + queryModelName + ' at μ = (' + query.mu.map(fmtv).join(', ') + ')' : queryModelName + ' at μ = (' + query.mu.map(fmtv).join(', ') + ')') : 'No field preview for the selected row' + (FOM ? ' (a stored snapshot is shown)' : ''), compute: 'Solve', code: onlineCode },
      results: { title: 'Results', lead: 'Full ROM quality evaluation against the full model on held-out runs: the accuracy report, parity, error and speed-up distributions, and per-parameter errors.', gfx: FOM && nTest ? 'Test run p' + trun + ': mu = ' + runMu(nthTest(trun)) : 'No test runs yet', compute: resultAction, code: resCode },
      hooks: { title: 'Python functions', lead: 'The Python functions in the problem files, and the hook points scikit-rom calls while a study runs (skrom.workflow.hooks). Define after_* functions under problem_def.py; Check hooks builds the problem and reports which ones are registered.', gfx: '', compute: 'Check hooks', code: fnCode }
    }[id];

    // forms files with Python-mode terms: those functions are edited right here, the rest is generated (read-only)
    const SDY = PB.study && window.STUDIO.studies[PB.study];
    const pyTerms = id === 'problem' && st.pfile === 'forms' && SDY ? ((SDY.equation || {}).terms || []).filter((t) => t.mode === 'python' && (t.python || '').trim()) : [];
    // problem files are editable: an edited file is kept when the study regenerates (codegen.write_problem)
    const fileEd = id === 'problem' && st.tab === 'code' && !!PB.study;
    const edited = PB.edited || [];
    const fEditing = fileEd && !!st.fedit && fileOf.indexOf(st.fedit) >= 0;
    const postFile = async (what, body) => {
      const r = await fetch('/api/study/' + PB.study + '/' + what, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
      const j = await r.json();
      if (!r.ok) { window.STUDIO.push(what + ' failed: ' + (j.error || r.statusText), 'color: #b3261e'); return false; }
      window.STUDIO.push(what === 'file' ? 'saved ' + body.name + (j.edited.length ? ' (edited by hand: ' + j.edited.join(', ') + ')' : '') : 'restored the generated ' + body.name, 'color: #1f5f8b');
      await window.STUDIO.run(PB.study, 'record', {}, true); return true;   // rebuild the record: the page shows the new text
    };
    const fileBtns = fileEd && !fEditing ? fileOf.map((f) => ({ name: 'Edit ' + f + (edited.indexOf(f) >= 0 ? ' (edited)' : ''),
      go: () => { window._fdraft = PB.files[f] || ''; set({ fedit: f }); } })).concat(fileOf.filter((f) => edited.indexOf(f) >= 0).map((f) => ({ name: 'Restore generated ' + f,
      go: async () => { if (confirm('Replace your edits in ' + f + ' with the text the studio generates? (The generated text is in studio/generated/' + f + '.)')) await postFile('restore', { name: f }); } }))) : [];
    const editedNote = fileEd && edited.length ? 'Edited by hand: ' + edited.join(', ') + '. These files are kept when you change the study in the UI; settings that live in them no longer follow the UI. The generated version is in studio/generated/.' : '';
    const fEdit = fEditing ? { head: PB.rel + '/' + st.fedit, text: window._fdraft, rows: Math.min(40, Math.max(12, String(window._fdraft || '').split(String.fromCharCode(10)).length + 2)),
      on: (e) => { window._fdraft = e.target.value; },
      save: async () => { if (await postFile('file', { name: st.fedit, text: window._fdraft })) set({ fedit: null }); },
      cancel: () => set({ fedit: null }) } : { head: '', text: '', rows: 4, on: () => {}, save: () => {}, cancel: () => {} };
    const codeBlocks = [];
    if (pyTerms.length) {
      const ro = (txt) => { const last = codeBlocks[codeBlocks.length - 1]; if (last && last.ro) last.text += '\n\n' + txt; else codeBlocks.push({ ro: true, edit: false, text: txt }); };
      fileOf.forEach((f) => {
        window.formChunks('# ' + PB.rel + '/' + f + '\n' + (PB.files[f] || '')).forEach((b) => {
          const t = pyTerms.find((x) => new RegExp('^def ' + x.id + '\\(', 'm').test(b));
          if (!t) return ro(b);
          codeBlocks.push({ ro: false, edit: true, text: t.python, rows: Math.max(4, t.python.split('\n').length + 1),
            head: 'Your Python for term ' + t.id + ' (saved to the study as you type; checked like any other edit)',
            on: (e) => window.STUDIO.edit(PB.study, () => { t.python = e.target.value; }) });
        });
      });
    }
    // read-only: the value each scikit-rom call will use for this study (edited in the problem panels)
    const EQ = (SD && SD.equation) || {}, SMS = (SD && SD.sampling) || {};
    const ADVR = {
      problem: [['Solver settings', 'problem_def.py', J(EQ.solver)]].concat(SD && SD.time ? [['Time integration', 'theta_method / newmark_with_damping / wbz_alpha', J(SD.time)]] : []),
      snap: [['Sampler', useList ? 'params.py LISTED_POINTS' : 'skrom.rom.rom_utils', useList ? perSet + ' listed points (table / CSV)' : (SMS.sampler || 'generate_sobol') + ', seeds ' + (SMS.train_seed || 0) + ' / ' + (SMS.test_seed === undefined ? 1 : SMS.test_seed)],
        ['Design', 'params.py', SMS.design === 'pool' ? 'one pool split by ' + (SMS.splitter || 'train_test_split') : 'separate training and test draws'],
        ['Workers', 'skrom.studio.parallel.prefill(workers, mode)', RUN.parallel && Number(RUN.workers) > 1 ? RUN.workers + ' (' + (RUN.mode || 'auto') + ': threads, or processes for nonlinear)' : '1 (serial fom_simulation)'],
        ['Centering', 'train_ref', ROMC.reference || 'mean']],
      basis: [['Algorithm', 'svd_mode_selector / svd_mode_selector_var / weighted_pod', ROMC.algorithm || 'svd'], ['Inner product', 'fem_inner_product', ROMC.inner_product || 'euclidean'],
        ['Extra modes', 'extra_modes', String(ROMC.extra_modes || 0)], ['Tolerance', 'tolerance', '1e-' + st.tol]],
      hyper: noHR ? [] : [['Training options', 'train_hyperreduction(' + st.method + ', ...)', J(((SD && SD.hyper) || {})[st.method] && SD.hyper[st.method].train)]],
      online: [], results: [], hooks: [] };
    const adv = [];        // every option is edited in exactly one panel; no read-only second listing

    // [stage, in the UI, in scikit-rom, status, what is missing]
    const MAPD = [
      ['problem', 'Problem folder list', 'problem_* folders: get_problem(name), @register_problem  (problem_classes/masterclass.py)', 'ok', 'The 14 example folders; any folder with a problem_def.py works the same way.'],
      ['problem', 'New problem', 'skrom create-problem <name>  (cli.py, templates/problem_template)', 'ok', ''],
      ['problem', 'problem_def.py', 'Problem subclass: domain, bilinear_forms, linear_forms, properties, parameters, fom_solver, rom_solver', 'ok', 'Shown verbatim.'],
      ['problem', 'Mesh', 'domain.py: domain_() with skfem Mesh classes, init_*, Mesh.load (meshio), refined, with_boundaries, with_subdomains', 'ok', 'Lists come from the installed scikit-fem.'],
      ['problem', 'Element, quadrature', 'skfem elements on the mesh reference cell, ElementVector, Basis(mesh, element, intorder=)', 'ok', ''],
      ['problem', 'Boundaries, Dirichlet dofs', 'mesh.boundaries, basis.get_dofs(...), condense / enforce; dirichlet dofs returned by domain_()', 'ok', ''],
      ['problem', 'Properties', 'Problem.properties() -> properties.py', 'ok', ''],
      ['problem', 'Weak forms', 'bilinear_forms.py, linear_forms.py with skfem BilinearForm, LinearForm, skfem.helpers, skfem.models', 'ok', ''],
      ['problem', 'Parameters and ranges', 'Problem.parameters(n) -> params.py; generate_sobol, generate_lhs, generate_gaussian_samples', 'ok', ''],
      ['problem', 'Full-order solver: stationary', 'Problem.fom_solver; skfem solve, solver_iter_pcg / cg / krylov, build_pc_ilu / diag; skrom solve_linear, petsc_solve_csr, build_pc_amgsa, solve_fom_newton, newton_load_steps', 'ok', ''],
      ['problem', 'Full-order solver: time dependent', 'newmark_with_damping, wbz_alpha (skrom.utils.dynamics); implicit Euler inside the example fom_solver', 'ok', 'First-order stepping is written in each transient example.'],
      ['problem', 'Full-order solver: eigenfrequency', 'problem_timoshenko_eigenmode: scipy eigsh (shift-invert); skfem.solve_eigen, solver_eigen_scipy_sym', 'ok', 'That folder has no notebook.'],
      ['problem', 'Hyper-reduction available', 'hyper_rom_solver_deim / _ecsw / _ecm / _gnat in problem_def.py', 'ok', 'Methods a problem does not implement are marked in the Hyper-reduction stage.'],
      ['problem', 'Graphics', 'ROM_data snapshots probed with basis.probes, mesh.element_finder; mesh.boundary_facets; POD modes from svd_mode_selector', 'ok', 'skfem.visuals.matplotlib (plot, draw) gives the same views in a notebook.'],
      ['snap', 'Sampler: Sobol', 'generate_sobol(dimensions, num_points, bounds, seed, scramble)', 'ok', ''],
      ['snap', 'Sampler: Latin hypercube', 'generate_lhs(dimensions, num_points, bounds)', 'ok', ''],
      ['snap', 'Sampler: Gaussian', 'generate_gaussian_samples(dimensions, num_points, bounds)', 'ok', ''],
      ['snap', 'Sampler: Python', 'params.py: parameters(N_snap)', 'ok', ''],
      ['snap', 'Sampler: Greedy', 'skrom.workflow.residual_greedy(prob, fom_simulation, pool, tol, max_iter, modes_per_step, inner, workers)', 'ok', 'Residual-based (POD-)greedy: candidates scored by the full-order residual of the lifted ROM solution.'],
      ['snap', 'Run all', 'fom_simulation(num_snapshots).run_simulation()', 'ok', ''],
      ['snap', 'Workers', 'skrom.studio.parallel.prefill(folder, n, workers, mode=threads | processes), then masterclass fom_simulation.run_simulation() loads the checkpoints', 'ok', 'No serial first run and no retries in the studio.'],
      ['snap', 'Resume, cache', 'ckpt/*.npz per run, run_simulation(force=); rom_data_gen, load_rom_data -> ROM_data/', 'ok', ''],
      ['snap', 'Train / test split', 'train_mask, test_mask; train_test_split, sobol_train_test_split, latin_hypercube_train_test_split', 'ok', ''],
      ['snap', 'Validation set', 'skrom.workflow.split_from_masks(train_mask, test_mask, val_fraction); Split.train / .val / .test', 'add', 'Evaluated with rom_simulation(test_mask=split.val); the core classes are unchanged.'],
      ['basis', 'Modes chosen by: energy closure', 'skrom.workflow.energy_closure(V, velocity, times, damping, force).select(tol)', 'add', ''],
      ['snap', 'Random, stratified, extrapolation splits', 'skrom.workflow.train_val_test_split(params, method=\'random\' | \'stratified\' | \'extrapolation\')', 'add', ''],
      ['snap', 'Parameter space plot', 'plot_parameter_samples(train, test, validation_params=), barcode_plot', 'add', 'Validation colour added. A not-sampled colour is not.'],
      ['snap', 'Learning curve', 'skrom.workflow.learning_curve(train, val, sizes)', 'add', ''],
      ['snap', 'Snapshot field view', 'plot_scalar_field, plot_field_family, rom_explorer', 'ok', ''],
      ['snap', 'Hook: after each snapshot', 'skrom.workflow.hooks.register(\'after_snapshot\'); run_simulation calls it per sample', 'add', 'Parallel runner calls it in sample order on the main thread.'],
      ['basis', 'Tolerance slider, mode count', 'svd_mode_selector(data, tolerance, modes, plot, return_singular_values)', 'ok', ''],
      ['basis', 'Criterion: variance', 'svd_mode_selector_var(data, tolerance, modes)', 'ok', ''],
      ['basis', 'Explorer', 'svd_tolerance_explorer(singular_values, tolerance, display_widget)', 'ok', ''],
      ['basis', 'Singular value plot', 'plot_singular_values', 'ok', ''],
      ['basis', 'Mode shapes', 'pod_mode_explorer(modes, basis, mean, singular_values)', 'ok', ''],
      ['basis', 'Centering', 'train_ref (mean of training snapshots, or the initial state)', 'ok', ''],
      ['basis', 'Pick modes by validation, 1-SE rule', 'skrom.workflow.select_modes(curve, rule=\'min\' | \'1se\' | \'target\', floor=1e-8)', 'add', 'floor stops it chasing the round-off plateau of affine problems.'],
      ['basis', 'Convergence curve (train vs validation)', 'skrom.workflow.mode_convergence (projection), rom_validation_curve (ROM solves); ModeCurve.plot', 'add', ''],
      ['basis', 'Hook: after basis is built', 'skrom.workflow.hooks stage \'after_basis\'; update_basis(V, W_mu, max_modes)', 'part', 'Stage exists, but svd_mode_selector does not call it; call hooks.run yourself.'],
      ['hyper', 'None (Galerkin only)', 'rom_simulation(V_sel, n_sel, train_ref).run_rom_simulation() -> Problem.rom_solver', 'ok', ''],
      ['hyper', 'ECSW', 'train_hyperreduction("ecsw", ...) -> ecsw/hyperreduce.py, custom_nnls.NNLSSolver', 'ok', ''],
      ['hyper', 'ECM', 'train_hyperreduction("ecm", ...) -> ecm/train_ecm.py: ECM, EmpiricalCubatureMethod', 'ok', ''],
      ['hyper', 'DEIM / S-OPT', 'train_hyperreduction("deim", ..., sopt=) -> deim/deim.py', 'ok', ''],
      ['hyper', 'GNAT', 'train_hyperreduction("gnat", ...) -> gnat/gnat.py: GNAT, solve_gnat_step', 'ok', ''],
      ['hyper', 'Residuals', 'collect_hyperreduction_snapshots(method, ...); compute_nonlinear_snapshots', 'ok', ''],
      ['hyper', 'Reduced forms', 'create_hyperreduced_linear_form, _bilinear_form, _nonlinear_form', 'ok', ''],
      ['hyper', 'Trained result', 'HyperReductionData: weights, sample_indices, active_elements, metadata', 'ok', ''],
      ['hyper', 'Sampled-element view', 'plot_ecsw_weights, plot_deim_weights, plot_weights; save_hyperreduction_vtk', 'part', 'Plots and ParaView files exist. The in-window mesh overlay is new.'],
      ['results', 'Evaluate hyper-ROM', 'rom.run_hyper_rom_simulation(data) -> Problem.hyper_rom_solver_<method>', 'ok', ''],
      ['hyper', 'Method table', 'skrom.workflow.compare_results(rom) over cache_rom_result entries; format_table', 'add', ''],
      ['hyper', 'Hook: custom residual form', 'linear_forms.py + LinearFormROM', 'ok', ''],
      ['online', 'Sliders, Solve', 'run_rom_simulation(new_params=), run_hyper_rom_simulation(data, new_params=)', 'ok', ''],
      ['online', 'Field at the query', 'plot_rom_snapshot, plot_scalar_field, rom_explorer', 'ok', ''],
      ['online', 'Sweep', 'animate_parameter_sweep, display_animation, save_animation', 'ok', ''],
      ['online', 'ROM solve time, speed-up', 'skrom.workflow.RomQuery.verify(mu, rom_result=(u, seconds)) -> rom_s, fom_s, speedup', 'add', 'Reuses the ROM solve. First-call solver timings can include operator setup.'],
      ['online', 'Error indicator', 'skrom.workflow.ResidualIndicator(operator, rhs, free_dofs, alpha), hierarchical_indicator; any callable', 'add', 'A verified query measures error against the full-order solution.'],
      ['online', 'Stability constant', 'skrom.workflow.stability_constant(K, free_dofs)', 'part', 'Numerical estimate of the smallest singular value at one parameter point.'],
      ['online', 'Validity map, extrapolation warning', 'skrom.workflow.ParameterDomain(param_range, train_params).check(mu)', 'add', 'Warns outside the box; reports distance to the nearest training point.'],
      ['results', 'Report', 'compute_rom_error_metrics_flat, generate_rom_error_report  (rom_error_est.py, rom_error_est_t.py)', 'ok', ''],
      ['results', 'Energy norm', 'compute_rom_error_metrics_flat(..., K=K)', 'ok', ''],
      ['results', 'Parity', 'plot_rom_error_diagnostics_flat -> figures["comparison"]', 'ok', ''],
      ['results', 'Error dist., speed-up, raincloud or box', 'figures["relative_error"], figures["speedup"], use_raincloud=', 'ok', ''],
      ['results', 'Per parameter', 'metrics["relative_L2_error_time"]; plot_rom_param_diagnostics_t', 'ok', ''],
      ['results', 'Over time', 'compute_rom_error_metrics_flat(..., time_axis=1)', 'ok', ''],
      ['results', 'Field maps', 'spatial_shape=; plot_scalar_field_comparison; rom_explorer_from_problem', 'ok', ''],
      ['results', 'Compare', 'cache_rom_result + skrom.workflow.compare_results + rom_explorer_from_problem', 'add', ''],
      ['results', 'Experiments, sweeps', 'skrom.workflow.RomSearch(evaluate, grid).run().promote(test); ExperimentLog -> ROM_data/experiments.jsonl', 'add', 'promote() refuses a second look at the test set.'],
      ['results', 'Train / validation / test note', 'skrom.workflow.Split.summary()', 'add', ''],
      ['results', 'Export VTU', 'generate_vtk, save_vtk_solution, save_vtk_time_series, save_vtu_time_series_point', 'ok', ''],
      ['results', 'Export all runs to ParaView', 'skrom.utils.visualization.npz_to_vtu.write_runs (skrom paraview <folder> on the command line)', 'ok', ''],
      ['results', 'Export plot', 'figures returned by name; apply_plot_style, set_color_palette', 'ok', ''],
      ['results', 'Export report', 'skrom.workflow.export_report(metrics, \'report.html\' | .csv | .json | .md, split=)', 'add', ''],
      ['results', 'Export notebook', 'skrom.workflow.write_notebook(path, rom_workflow_cells())', 'add', 'Generated cells were run end to end on star heat.'],
      ['results', 'Derived value, custom error metric', 'skrom.workflow.register_metric(name, f(u, u_rom)); evaluate_metrics', 'add', ''],
      ['results', 'Data store', 'utils/hdf5_store.py: save_array_list_h5, load_array_list_h5', 'ok', ''],
      ['hooks', 'Material law, source term', 'properties.py', 'ok', ''],
      ['hooks', 'Forms', 'bilinear_forms.py, linear_forms.py', 'ok', ''],
      ['hooks', 'Parameter sampler', 'params.py', 'ok', ''],
      ['hooks', 'Solvers', 'Problem.fom_solver, rom_solver, hyper_rom_solver_ecsw / _ecm / _deim / _gnat', 'ok', 'These are the real extension points today; the UI shows them as built-in.'],
      ['hooks', 'Hook points, hook registry', 'skrom.workflow.hooks: register, run, registry.list / remove', 'add', 'The editor itself is UI.'],
      ['hooks', 'Test button', 'skrom.workflow.hooks.test(stage, **ctx) -> ok, seconds, result or error per hook', 'add', '']
    ];
    const STN = { ok: 'In package', add: 'Added', part: 'Partly', new: 'New code' };
    const STC = { ok: ['#e8f5ec', '#1a7f37'], add: ['#e6f1fb', '#0b5cad'], part: ['#fff8e1', '#9a6700'], new: ['#f4effc', '#4c2a8a'] };
    const stageName = { problem: '1 Geometry and physics', snap: '2 Snapshots', basis: '3 Basis', hyper: '4 Hyper-reduction', online: '5 Online query', results: '6 Results', hooks: 'Python functions' };
    const mapSrc = st.mapAll ? MAPD : MAPD.filter((r) => r[0] === id);
    const mapRows = mapSrc.map((r) => ({ stage: st.mapAll ? stageName[r[0]] : '', ui: r[1], repo: r[2], st: STN[r[3]], note: r[4],
      badge: 'display: inline-block; padding: 1px 7px; border-radius: 10px; font-size: 11.5px; font-weight: 600; white-space: nowrap; background: ' + STC[r[3]][0] + '; color: ' + STC[r[3]][1] }));
    const mapCounts = ['ok', 'add', 'part', 'new'].filter((k) => k !== 'new' || mapSrc.some((r) => r[3] === 'new')).map((k) => ({ txt: mapSrc.filter((r) => r[3] === k).length + ' ' + STN[k].toLowerCase(),
      style: 'padding: 3px 9px; border-radius: 6px; font-size: 12.5px; font-weight: 600; background: ' + STC[k][0] + '; color: ' + STC[k][1] }));
    const mapLead = (st.mapAll ? 'All ' + MAPD.length + ' controls' : stageName[id] + ': ' + mapSrc.length + ' controls') + ', each with the scikit-rom or scikit-fem function it calls.';
    const mapEx = '';

    const gb = (name, v) => ({ name, go: () => set({ view: v }), style: 'font-size: 11.5px; font-weight: 600; padding: 5px 8px; border-radius: 4px; cursor: pointer; border: 1px solid ' + (st.view === v ? A : '#d9dee4') + '; background: ' + (st.view === v ? '#e3eef7' : '#fff') + '; color: ' + (st.view === v ? A : '#1f2328') });
    const gfxBtns0 = [];
    const TAB_HELP = { msg: 'What scikit-rom printed while running stages in this session, with errors.', prog: 'Progress of the running job.', code: 'The Python code scikit-rom runs for this stage.', schema: 'The problem definition as scikit-rom reads it.', map: 'Which scikit-rom and scikit-fem call each control maps to.' };
    const tb = (name, v) => ({ name, help: TAB_HELP[v] || '', go: () => set({ tab: v }), style: 'border: 0; background: none; padding: 8px 12px; cursor: pointer; border-bottom: 2px solid ' + (st.tab === v ? A : 'transparent') + '; color: ' + (st.tab === v ? '#1f2328' : '#5f6872') + '; font-weight: ' + (st.tab === v ? '600' : '400') });
    const tabs = [tb('Messages', 'msg'), tb('Progress', 'prog'), tb('Python', 'code'), tb('Physics definition', 'schema'), tb('API map', 'map')];
    const pyc = 'color: ' + PY;
    const log = window.STUDIO && window.STUDIO.log.length ? window.STUDIO.log.slice(-400) : [{ t: '', m: 'No stage run in this session yet. Use the ribbon (load_domain, ' + (greedy ? 'Run greedy' : 'Run full model') + ', Compute SVD, Evaluate Galerkin ROM) and the Train button in Hyper-reduction to run scikit-rom on ' + (PB.study || PB.name) + '.', c: 'color: #5f6872' }];
    const pbar = (w) => 'height: 8px; width: ' + w + '%; background: ' + A;
    const secs = (v) => (typeof v === 'number' ? (v < 1 ? (v * 1000).toFixed(0) + ' ms' : v.toFixed(1) + ' s') : 'done');
    const pr_ = (name, rec, t) => ({ name, bar: pbar(rec ? 100 : 0), t: rec ? t : 'not run' });
    const fomT = STG.fom && STG.fom.fos_time ? STG.fom.fos_time.reduce((a, b) => a + b, 0) : undefined;
    const prog = [pr_('Preprocessing (load_domain)', STG.mesh, 'done'), pr_('Solve: full model', STG.fom, fomT !== undefined ? secs(fomT) + ' total' : 'done'),
      pr_('Solve: POD', STG.basis, secs(STG.basis && STG.basis.seconds)), noHR ? { name: 'Solve: hyper-reduction', bar: pbar(0), t: 'off' } : pr_('Solve: ' + cur.name, HYM, fitTime ? fitTime + ' model fitting' : 'done'),
      pr_('Postprocessing (Evaluate ROM)', RES, 'done')];

    const nLines = fnCode.split('\n').length; const nums = []; for (let i = 1; i <= nLines; i++) nums.push(String(i));
    const bcs = ph.bcs.map((b) => ({ where: b[0], type: b[1], sw: 'width: 10px; height: 10px; border-radius: 2px; background: ' + (b[3] || '#d9dee4'), tStyle: b[1].indexOf('Python') >= 0 ? 'color: ' + PY : '' }));
    const derived = [{ l: 'max u over the displayed runs', v: FOM ? dv : '—', c: '' }, { l: ph.extra[0], v: ph.extra[1], c: '' }];
    const EDV = window.studyEditor(PB, st, set, SKFEM);
    // real graphics: what the canvas renderer (gfx.js) draws for the current stage and view
    const testIdx = []; ((SPL || FOM) ? (SPL || FOM).test_mask : []).forEach((t, i) => { if (t) testIdx.push(i); });
    let GK = null;
    if (PB.study && (STG.mesh || STG.fom) && id !== 'hooks' && !(isRes && resultViewNotice)) {
      const kTr = Math.max(0, Math.min(trun, testIdx.length) - 1);
      if (mode === 'hyper') GK = HYM ? { kind: 'active', method: HYM.method } : { kind: 'mesh' };
      else if (mode === 'mesh') GK = { kind: 'mesh' };
      else if (mode === 'mode' && STG.basis) GK = { kind: 'mode', sample: modeN - 1, caption: 'POD mode ' + modeN + ' of ' + STG.basis.n_sel + '. ' };
      else if (mode === 'res' && testIdx.length) {
        const { kind, title } = resultView;
        GK = { kind, sample: kind === 'fom' ? testIdx[kTr] : kTr, caption: title + ', test run ' + (kTr + 1) + '. ' };
        if (kind === 'side') {
          GK.panels = ['fom'];
          if (STG.rom) GK.panels.push('rom', 'err');
          if (!noHR) GK.panels.push('hyper', 'herr');
        }
        if (!noHR && ['hyper', 'herr', 'hdiff', 'side'].includes(kind)) GK.method = HYR.method;
      }
      else if (mode === 'field' && id === 'online' && query) {
        if (curQView === 'side' && selectedFomSaved) {
          GK = { kind: 'side', source: 'query', sample: Math.max(0, queryRow), method: queryMethod === 'none' ? '' : queryMethod, caption: 'Side by side · Full model vs ' + queryModelName + ' at μ = (' + query.mu.map(fmtv).join(', ') + '). ' };
        } else {
          GK = { kind: 'query', sample: Math.max(0, queryRow), caption: queryModelName + ' at μ = (' + query.mu.map(fmtv).join(', ') + '). ' };
        }
      }
      else if (FOM) { const si = id === 'snap' ? Math.max(0, Math.min(N, st.snap) - 1) : (testIdx[0] || 0); GK = { kind: 'fom', sample: si, caption: 'Snapshot ' + (si + 1) + ', mu = (' + FOM.params[si].map(fmtv).join(', ') + '). ' }; }
      else GK = { kind: 'mesh' };
      const fieldKind = GK.kind !== 'mesh' && GK.kind !== 'active';
      const NF = PB.fields || [];                 // named unknowns: pick one, or the speed of the velocity group
      if (ph.vector && fieldKind && st.comp !== 'mag' && Number(st.comp) < (NF.length > 1 ? NF.length : PB.dim)) GK.comp = Number(st.comp);
      if (PB.dim === 3 && st.clipAx) GK.clip = { axis: st.clipAx, pos: st.clipPos / 100 };
      if (PB.dim === 3 && st.cam) GK.cam = st.cam;
      GK.rv = 5;                                   // renderer revision: part of the view cache key
      GK.study = PB.study; GK.dim = PB.dim; GK.meshStamp = (STG.mesh || STG.fom || {}).finished || ''; GK.title = (GK.caption || '').trim();
      if (GK.kind === 'mesh' && st.hlBoundary) GK.boundary = st.hlBoundary;
      GK.stamp = [STG.fom, STG.basis, STG.rom, STG.query, mode === 'hyper' ? HYM : HYR].map((x) => (x ? x.data_id || x.finished : '')).join('|') + '|' + (PB.query_fom_points || []).map((p) => p.join(',')).join(';');
    }
    const ob = (name, on, go) => ({ name, go, style: 'font-size: 11.5px; font-weight: 600; padding: 3px 8px; border-radius: 4px; cursor: pointer; border: 1px solid ' + (on ? A : '#d9dee4') + '; background: ' + (on ? '#e3eef7' : '#fff') + '; color: ' + (on ? A : '#1f2328') });
    const gfxOpts = [];
    const compItems = (PB.fields || []).length > 1
      ? [['mag', PB.field_display != null ? PB.field_group : PB.field_group ? '|' + PB.field_group + '|' : PB.fields[0]]].concat(PB.fields.map((f, i) => [i, f])).filter((c, i) => i === 0 || !(c[0] === (PB.field_display != null ? PB.field_display : 0) && (PB.field_display != null || !PB.field_group)))
      : [['mag', '|u|'], [0, 'ux'], [1, 'uy'], [2, 'uz']].slice(0, PB.dim + 1);
    if (GK && ph.vector && GK.kind !== 'mesh' && GK.kind !== 'active') gfxOpts.push({ label: (PB.fields || []).length > 1 ? 'Field' : 'Component', items: compItems.map((c) => ob(c[1], String(st.comp) === String(c[0]), () => set({ comp: c[0] }))) });
    if (GK && PB.dim === 3) gfxOpts.push({ label: 'Clip plane', items: [['', 'Off'], ['x', 'x'], ['y', 'y'], ['z', 'z']].map((c) => ob(c[1], st.clipAx === c[0], () => set({ clipAx: c[0] }))) });
    const clipOn = !!(GK && PB.dim === 3 && st.clipAx);
    const gfxBtns = GK ? [{ name: 'Reset view', go: () => window.GFX.reset(), style: gb('', '-').style }]
      .concat(id === 'snap' || id === 'basis' || id === 'online' ? [gb('Mesh', 'mesh'), gb(id === 'basis' ? 'Mode' : ph.vector && !((PB.fields || []).length > 1) ? 'Deformed' : 'Field', 'field')] : [])
      .concat(PB.dim === 3 ? [['', '3D'], ['xy', 'x-y'], ['xz', 'x-z'], ['yz', 'y-z']].map((c) => ob(c[1], (st.cam || '') === c[0], () => set({ cam: c[0] }))) : []) : gfxBtns0;
    const showReportNow = isRes && st.rtab === 'report' && !resEmpty;
    // what the stage button did, from the job runner and the stored results (never from a UI flag)
    const STAGE_OF = { problem: 'mesh', snap: greedy ? 'greedy' : 'fom', basis: 'basis', hyper: 'hyper', online: 'query', results: noHR ? 'rom' : 'evaluate_hyper' };
    const stageNames = { fom: 'full-model sampling', greedy: 'greedy sampling', split: 'dataset split', basis: 'POD basis computation',
      learn: 'learning curve', hyper: 'hyper-reduction training', query: 'parameter query', sweep: 'parameter sweep', benchmark_sampling: 'sampling benchmark',
      rom: 'Galerkin ROM evaluation', evaluate_hyper: 'hyper-ROM evaluation', install: 'package installation', mesh: 'mesh setup', check: 'study check', export: 'export' };
    const DEP = { mesh: [], fom: [], greedy: [], basis: ['fom', 'greedy'], hyper: ['basis'], evaluate_hyper: ['basis'], query: ['basis'], rom: ['basis'] };
    const stageMsg = (() => {
      const ok = 'background: #e8f5ec; color: #1a7f37; border: 1px solid #b4dfc0', warn = 'background: #fff8e1; color: #9a6700; border: 1px solid #f0d58c',
        bad = 'background: #fdeceb; color: #b42318; border: 1px solid #f3c4c0', info = 'background: #f7f9fb; color: #5f6872; border: 1px solid #d9dee4';
      if (id === 'hooks') return { t: hookNames.length ? 'Hooks defined in this study: ' + hookNames.join(', ') + '.' : 'No hooks defined in this study.', style: 'background: #f4effc; color: #4c2a8a; border: 1px solid #d8c8f2' };
      if (id === 'hyper' && noHR) return { t: 'Hyper-reduction is off: the Galerkin ROM assembles the full mesh. Pick a method above to train one.', style: info };
      const sg = STAGE_OF[id], S_ = window.STUDIO || {};
      const action = sg === 'greedy' ? 'Run greedy' : T.compute;
      if (stageBusy) {
        const stage = S_run.slice((PB.study + ' / ').length);
        return { t: 'Running ' + (stageNames[stage] || stage) + '. See Messages for progress.', style: info };
      }
      const fail = (S_.failed || {})[PB.study + '/' + sg + (sg === 'hyper' || sg === 'evaluate_hyper' ? '/' + cur.id : '')];
      if (fail) return { t: action + ' failed: ' + fail + ' (details in Messages).', style: bad };
      const rec = sg === 'hyper' ? HYM : sg === 'evaluate_hyper' ? HYR : sg === 'query' ? query : STG[sg];
      if (evaluationNote) {
        const previous = rec ? ' Showing results saved at ' + rec.finished + '.' : '';
        return { t: evaluationNote + previous, style: warn };
      }
      if (!rec) return { t: 'Not run yet. Press ' + action + '.', style: warn };
      const newer = DEP[sg].map((k) => STG[k]).filter((x) => x && x.finished && rec.finished && x.finished > rec.finished);
      if (newer.length) return { t: 'Out of date: an upstream stage ran after this one (' + rec.finished + '). Press ' + action + ' again.', style: warn };
      return { t: (isRes ? 'Showing ' + resultModelName + ' results saved at ' : 'Done at ') + (rec.finished || '?') + '.', style: ok };
    })();
    const pickStudy = (key) => set({ phys: key, stage: 0, pfile: 'domain', computed: '', tested: false, savedPlot: '', savedGfx: '', sk: {}, method: 'none', onlineMethod: 'none' });
    const newStudy = () => window.STUDIO_UI.picker('new', pickStudy);
    const openStudy = () => window.STUDIO_UI.picker('open', pickStudy);
    const saveAs = () => { if (!PB.study) return window.STUDIO.push('This problem is not a studio study.', 'color: #b3261e'); window.STUDIO_UI.saveAs(PB.study, pickStudy); };
    const saveModel = () => { if (PB.study) window.STUDIO.commit(PB.study, false).then(() => window.STUDIO.push('saved ' + PB.study)); };
    return {
      fmt: st.fmt, setFmt: (e) => set({ fmt: e.target.value === 'svg' ? 'svg' : 'png', savedPlot: '', savedGfx: '' }),
      exportPlot: () => {
        const svg = document.getElementById('plot-chart');
        if (!chartPts || !svg) { set({ savedPlot: 'error:This view has no chart to export' + (showReportNow ? '; use Copy report or Export metrics (JSON) below.' : '.') }); return; }
        set({ savedPlot: 'busy:Exporting...' });
        window.STUDIO_UI.exportChart(svg, (PB.study || PB.name || 'study') + '_' + slug(plotTitle), st.fmt === 'svg' ? 'svg' : 'png')
          .then((f) => set({ savedPlot: 'ok:Downloaded ' + f + ' (' + (st.fmt === 'svg' ? 'vector SVG' : 'PNG, 3x resolution') + ')' }))
          .catch((e) => set({ savedPlot: 'error:Export failed: ' + e.message }));
      },
      exportGfx: () => { if (!GK) return set({ savedGfx: 'Nothing is rendered in the graphics window yet.' }); set({ savedGfx: 'Rendering the image...' });
        window.GFX.png((PB.study || 'study') + '_' + GK.kind).then((f) => set({ savedGfx: 'Downloaded ' + f })).catch((e) => set({ savedGfx: 'Export failed: ' + e.message })); },
      copyReport: () => { const txt = report.map((s) => s.name + '\n' + s.rows.filter((r) => !mHidden(r.k)).map((r) => '  ' + r.k + ': ' + r.v).join('\n')).join('\n');
        (navigator.clipboard ? navigator.clipboard.writeText(txt) : Promise.reject(new Error('clipboard unavailable')))
          .then(() => set({ savedPlot: 'ok:Report copied to the clipboard (' + txt.split('\n').length + ' lines)' })).catch((e) => set({ savedPlot: 'error:Copy failed: ' + e.message })); },
      openFolder: () => { if (!PB.study) return window.STUDIO.push('This problem is not a studio study.', 'color: #b3261e');
        apiPost('/reveal', {}, 'Could not open the folder', (j) => window.STUDIO.push('opened ' + j.folder, 'color: #1f5f8b')); },
      openResults: () => { if (!PB.study) return window.STUDIO.push('This problem is not a studio study.', 'color: #b3261e');
        apiPost('/reveal', { sub: 'results' }, 'Could not open the folder', (j) => window.STUDIO.push('opened ' + j.folder, 'color: #1f5f8b')); },
      studyName: PB.study || '',
      folderTip: PB.study ? 'Open ' + ((window.STUDY_FOLDERS || {})[PB.name] || 'problem_' + PB.study) + ' in the file manager' : 'Open the problem folder',
      textSizeLabel: Math.round(((window.UI_SCALE && window.UI_SCALE.get()) || 1) * 100) + '%',
      textSizeTip: 'Text size of the whole studio (kept in this browser)',
      textSmaller: () => window.UI_SCALE && window.UI_SCALE.step(-1),
      textBigger: () => window.UI_SCALE && window.UI_SCALE.step(1),
      openReport: () => { window.open('/api/study/' + PB.study + '/file?view=1&path=results/report.html', '_blank'); },
      exportReportHtml: () => { window.STUDIO.run(PB.study, 'export', stageOpts('export', 'HTML report')); set({ tab: 'msg' }); },
      rpSweep: !!(STG.sweep && st.rpSweep), rpSweepUnavailable: !STG.sweep, setRpSweep: (e) => set({ rpSweep: !!e.target.checked }),
      rpFields: st.rpFields !== false, setRpFields: (e) => set({ rpFields: !!e.target.checked }),
      rpSweepTip: STG.sweep ? 'Include the stored sweep (' + STG.sweep.rows.length + ' points)' : 'Run a sweep in Online query to include it in the report.',
      exportMetrics: () => { if (!RES) return set({ savedPlot: 'error:No evaluated ROM to export yet.' });
        const f = (PB.study || 'study') + '_metrics.json'; window.STUDIO_UI.save(new Blob([JSON.stringify({ method: noHR ? 'galerkin' : st.method, metrics: RES.metrics, rom_error_percent: RES.rom_error_percent, speed_up: RES.speed_up, speed_up_baseline: 'stored full-model time', sampling_timing: samplingTiming }, null, 2)], { type: 'application/json' }), f);
        set({ savedPlot: 'ok:Downloaded ' + f }); },
      exportExpCsv: () => { if (!EXL.length) return set({ savedPlot: 'error:No experiments logged yet.' });
        const keys = Array.from(new Set([].concat(...EXL.map((x) => Object.keys(x.metrics || {}))))).sort();
        const q = (v) => '"' + String(v === undefined ? '' : v).replace(/"/g, '""') + '"';
        const csv = [['name', 'time', 'stage', 'physics_version', 'snapshot_dataset', 'split', ...keys].map(q).join(',')]
          .concat(EXL.map((x) => { const data = (x.config || {}).dataset || {};
            return [x.name, x.time, x.stage, data.version, data.fom, data.split, ...keys.map((k) => (x.metrics || {})[k])].map(q).join(','); })).join('\n');
        const f = (PB.study || 'study') + '_experiments.csv'; window.STUDIO_UI.save(new Blob([csv], { type: 'text/csv' }), f); set({ savedPlot: 'ok:Downloaded ' + f }); },
      plotSaved: st.savedPlot !== '', plotSavedTxt: st.savedPlot.replace(/^(ok|error|busy):/, ''),
      plotSavedStyle: /^error:/.test(st.savedPlot) ? 'background: #fdeceb; color: #b42318; border: 1px solid #f3c4c0' : /^busy:/.test(st.savedPlot) ? 'background: #f7f9fb; color: #5f6872; border: 1px solid #d9dee4' : 'background: #e8f5ec; color: #1a7f37; border: 1px solid #b4dfc0',
      gfxSaved: st.savedGfx !== '', gfxSavedTxt: st.savedGfx,
      report: report.map((s) => ({ name: s.name, rows: s.rows.filter((r) => !mHidden(r.k)) })).filter((s) => s.rows.length), metricBoxes, showReport: isRes && st.rtab === 'report' && !resEmpty,
      comparisonSpeedLabel: PB.boundary_cubature ? 'Median sampling speed-up vs. full quadrature' : 'Median speed-up vs. stored full model',
      comparisonGrid,
      noData: noData || (isRes && st.rtab === 'cmp' && !rows.length ? 'Evaluate a method to compare results on the current basis and test set.'
        : isRes && st.rtab === 'exp' && !exps.length ? 'ROM evaluations will appear here.' : ''), isCmp: isRes && st.rtab === 'cmp' && rows.length > 0, isExp: isRes && st.rtab === 'exp' && exps.length > 0, exps, sweep: () => set({ rtab: 'exp' }), paths, rects, trun: trun, trunTxt: FOM && nTest ? 'p' + trun + ' of ' + nTest : 'no test runs yet', trunMax: Math.max(1, FOM ? nTest : 1), setTrun: (e) => set({ trun: Number(e.target.value) }),
      tgtTrain: tgtCnt[0], tgtVal: tgtCnt[1], testPct: 100 - st.trainPct - st.valPct, tgtTest: tgtCnt[2],
      valHint: st.valPct === 0 ? 'No validation runs: choose modes by variance tolerance or a fixed number.' : 'Validation runs are used only to choose the number of modes by validation error (Basis) and for the learning curve. Set 0 if you choose modes by variance or a fixed number.',
      splitPending, splitPendingTxt: splitPending ? 'The number of runs or the shares changed since the runs were split. Press ' + (FOM.n_samples === planned ? 'Load the ' + planned + ' stored runs' : 'Run full model') + ' below to apply them' + (FOM.n_samples === planned ? ' (nothing is solved again).' : '.') : '',
      tgtNote: 'Current split above: ' + nTrain + ' / ' + nVal + ' / ' + nTest + '. Apply split would give ' + Math.round(N * st.trainPct / 100) + ' / ' + Math.round(N * st.valPct / 100) + ' / ' + (N - Math.round(N * st.trainPct / 100) - Math.round(N * st.valPct / 100)) + (FOM ? ' of the ' + N + ' stored runs.' : ' once the runs exist.'),
      nRuns: planned, nStored: FOM ? FOM.n_samples : 0, nSnapMax: Math.max(1, N), nTrain, nVal, nTest, seed: String(SD && SD.sampling && SD.sampling.train_seed !== undefined ? SD.sampling.train_seed : SEED),
      setSeed: (e) => { const n = parseInt(e.target.value, 10); if (!SD || !(n >= 0)) return set({ _t: Date.now() });
        window.STUDIO.edit(PB.study, () => { SD.sampling = SD.sampling || {}; SD.sampling.train_seed = n; SD.sampling.test_seed = n + 1; }); },
      runsNote: (FOM && FOM.n_samples !== planned ? FOM.n_samples + ' runs are stored; Run full model will use ' + planned + ' (stored ones are loaded). ' : '') + (useList ? 'params.py solves the ' + perSet + ' listed points and splits them with skrom.workflow.train_val_test_split, as set below.' : isSplitD ? 'params.py draws ' + planned + ' points and splits them with skrom.workflow.train_val_test_split, as set below.' : SMP.design === 'pool' ? 'params.py draws one pool of ' + planned + ' samples and splits it (' + Math.round(100 * Number(SMP.train_percentage || 0.5)) + '% training).' : 'params.py draws ' + perSet + ' training + ' + perSet + ' test samples.'),
      staleOn: !!PB.stale, staleTxt: PB.stale || '',     // results the record set aside (lineage: physics, sampling, split, mesh changed)
      listOn: useList, runsEditable: !useList,
      trainHeaders: queryColumns.map((q) => q.l),
      trainGrid: 'min-width: ' + (90 + 64 * queryColumns.length) + 'px; grid-template-columns: 30px ' + (queryColumns.length ? 'repeat(' + queryColumns.length + ', minmax(58px, 1fr)) ' : '') + '26px',
      trainRows: trainDraft.rows.map((row, i) => ({ index: i + 1, only: trainDraft.rows.length === 1,
        remove: () => commitTrain(trainDraft.rows.filter((_, j) => j !== i), '', prevByRow(trainDraft).filter((_, j) => j !== i)),
        cells: row.map((value, j) => ({ value, label: queryColumns[j].l + ', training row ' + (i + 1),
          edit: (e) => commitTrain(trainDraft.rows.map((r, k) => k === i ? r.map((v, c) => c === j ? e.target.value : v) : r)) })) })),
      addTrainRow: () => set({ trainDraft: Object.assign({}, trainDraft, { rows: [...trainDraft.rows, queryColumns.map(() => '')], kept: [...(trainDraft.kept || []), false], notice: 'Fill in the new row; it is added to the runs once every cell has a number.' }) }),
      trainNotice: trainDraft.notice || (useList ? trainDraft.rows.length + ' listed point' + (trainDraft.rows.length === 1 ? '' : 's') + ', split into training / validation / test below.' : ''),
      downloadTrainTemplate: () => window.STUDIO_UI.save(new Blob([queryColumns.map((q) => q.l).join(',') + '\r\n' + (trainDraft.rows.filter(validPoint).length ? trainDraft.rows.filter(validPoint) : [defaultPoint]).map((r) => r.join(',')).join('\r\n') + '\r\n'], { type: 'text/csv;charset=utf-8' }), (PB.study || 'study') + '_training_points.csv'),
      uploadTrainCsv: async (e) => {
        const file = e.target.files?.[0];
        if (!file) return;
        e.target.value = '';
        try {
          const lines = (await file.text()).replace(/^\uFEFF/, '').split(/\r\n|\n|\r/).filter((line) => line.trim());
          const cells = (line) => line.split(',').map((v) => v.trim().replace(/^"([^"]*)"$/, '$1'));
          const header = cells(lines.shift() || '');
          if (header.length !== queryColumns.length || header.some((v, i) => v !== queryColumns[i].l)) throw new Error('Use the CSV template and keep the column headers in order.');
          const rows = lines.map(cells), bad = rows.findIndex((r) => !validPoint(r));
          if (!rows.length) throw new Error('Add at least one parameter row to the CSV.');
          if (bad >= 0) throw new Error('CSV data row ' + (bad + 1) + ' must contain one finite number per parameter.');
          commitTrain(rows, 'Loaded ' + rows.length + ' row(s) from ' + file.name + '.', rows.map(() => null));
        } catch (error) { set({ trainDraft: Object.assign({}, trainDraft, { notice: error.message }) }); }
      },
      setRuns: (e) => { const n = parseInt(e.target.value, 10);
        if (!SD || !(n >= (isSplitD ? 3 : 2))) { set({ _t: Date.now() }); return; }
        if (isSplitD) return window.STUDIO.edit(PB.study, () => { SD.run = SD.run || {}; SD.run.n_runs = n; });
        window.STUDIO.edit(PB.study, () => { SD.run = SD.run || {}; SD.run.n_snapshots = Math.ceil(n / 2); });
        if (n % 2) window.STUDIO.push('Full-model runs: ' + n + ' rounded up to ' + 2 * Math.ceil(n / 2) + ' (equal training and test sets)', 'color: #9a6700'); },
      workers: RUN.parallel ? String(RUN.workers || 'auto') : '1', parallelOn: !!RUN.parallel && (RUN.workers || 0) > 1,
      pModeOpts: [['auto', 'Auto (processes if nonlinear)'], ['threads', 'Threads'], ['processes', 'Processes']].map((o) => ({ v: o[0], l: o[1] })), pModeVal: RUN.mode || 'auto',
      setPMode: (e) => { if (SD) window.STUDIO.edit(PB.study, () => { SD.run = SD.run || {}; SD.run.mode = e.target.value; }); },
      setWorkers: (e) => { const w = parseInt(e.target.value, 10); if (!SD) return;
        window.STUDIO.edit(PB.study, () => { SD.run = SD.run || {}; SD.run.parallel = w > 1; SD.run.workers = w > 1 ? w : null; }); },
      cachedTxt: FOM ? FOM.n_samples + ' in ROM_data' : 'none for this mesh yet',
      dataLine: DATA.fingerprint ? 'Data fingerprint ' + DATA.fingerprint + ' (mesh, element, equation, boundaries, parameter names). Runs are stored per (mu, fingerprint) in ckpt/: '
        + (DATA.n_planned ? DATA.n_stored + ' of the ' + DATA.n_planned + ' planned runs are stored and will be loaded, not solved. ' : '') + DATA.n_files + ' stored runs on disk (' + DATA.mb + ' MB), for this and earlier versions of the study.' : '',
      recomputeAll: () => { window.STUDIO.run(PB.study, 'fom', stageOpts('fom', 'Recompute all')); set({ tab: 'msg' }); },
      clearResults: () => clearData('results', 'Delete the results of this study (ROM_data/, results/ and the basis, ROM, split and query results)? The stored full-model runs in ckpt/ stay, so Run full model loads them again.'),
      eraseAllResults: () => clearData('all', 'Erase all results for ' + (PB.study || PB.name) + '? This removes stored full-model runs, basis and reduced-model results, plots, and generated exports in the study folder. The study definition and Python files are kept. This cannot be undone.'),
      clearRuns: () => clearData('checkpoints', 'Delete all ' + (DATA.n_files || 0) + ' stored full-model runs (ckpt/, ' + (DATA.mb || 0) + ' MB), for every version of this study? The next run solves everything again. This cannot be undone.'), cachedBar: 'height: 8px; width: ' + (FOM ? 100 : 0) + '%; background: #1f5f8b',
      ipOpts: [['euclidean', 'Euclidean (dof vectors)'], ['l2', 'L2 (mass matrix)'], ['h1_semi', 'H1 seminorm (grad u . grad v)'], ['h1', 'H1 (mass + stiffness)']].map((o) => ({ v: o[0], l: o[1] })),
      ipVal: ROMC.inner_product || 'euclidean',
      setIP: (e) => { if (SD) window.STUDIO.edit(PB.study, () => { SD.rom = SD.rom || {}; SD.rom.inner_product = e.target.value; }); },
      ipNote: STG.basis && (STG.basis.inner_product || 'euclidean') !== (ROMC.inner_product || 'euclidean') ? 'The stored basis used ' + (STG.basis.inner_product || 'euclidean') + '; press Compute SVD to apply this choice.' : STG.basis ? 'The stored basis used this inner product.' : '',
      greedy, runsLabel: greedy ? 'Test runs (Results)' : 'Full-model runs', trainAdj: curSplit.adj && !greedy,
      queryMethod, queryMethods: M.filter((m) => !m.na).map((m) => ({ id: m.id, label: m.id === 'none' ? 'Galerkin ROM' : m.id.toUpperCase() + (trainedFor(m.id) ? ' ROM' : ' ROM (train first)'), disabled: m.id !== 'none' && !trainedFor(m.id) })),
      setQueryMethod: (e) => set({ onlineMethod: e.target.value, savedPlot: '', savedGfx: '', oplot: st.oplot === 'eff' ? 'est' : st.oplot }),
      queryIsGalerkin: queryMethod === 'none',
      est: curEst.id, setEst: (e) => set({ est: e.target.value, oplot: e.target.value === 'off' && st.oplot === 'eff' ? 'est' : st.oplot }),
      estOpts: EST.filter((x) => residOK || !['resid', 'both'].includes(x.id)).map((x) => ({ id: x.id, label: x.label })), estDesc: curEst.desc, estOn, scOn: ['resid', 'both'].includes(curEst.id),
      scOpts: ['skrom.workflow.stability_constant (smallest singular value of K_ff)'],
      estRows: (query ? [[estimateName + ' (%)', qVal !== null ? qVal.toExponential(2) : 'Unavailable'],
        ['Effectivity', measured > 0 && qVal !== null && Number.isFinite(qVal / measured) ? (qVal / measured).toFixed(1) + 'x' : '—'],
        ['Indicator cost', curEst.id === 'hier' ? (qVal !== null ? 'one extra reduced solve' : '—') : Number.isFinite(query.residual_seconds) ? (query.residual_seconds * 1000).toFixed(2) + ' ms' : '—'],
        ['Query inside parameter domain', query.inside ? 'yes' : 'no (' + (query.outside_by || 0).toFixed(2) + ')'],
        ['Nearest training point', Number.isFinite(query.nearest_training) ? query.nearest_training.toFixed(3) + (Number.isFinite(query.typical_spacing) ? ' (typical spacing ' + query.typical_spacing.toFixed(3) + ')' : '') + (query.sparse ? ': far' : '') : '—']] : [[estimateName, '—'], ['Effectivity', '—'], ['Indicator cost', '—'],
        ['Query inside training range', FOM ? (inRange ? 'yes' : 'no (far from training)') : '—']]).map((r) => ({ k: r[0], v: r[1], c: r[0] === 'Query inside parameter domain' && qOut ? 'color: #b42318' : r[0] === 'Nearest training point' && query?.sparse ? 'color: #c4661f' : '' })),
      trust: !query ? 'Press Solve to evaluate the current parameters.'
        : qOut ? 'Outside the parameter domain. Tick FOM Run for a measured error or add training points near this query.'
        : query.sparse ? 'Far from the nearest training point. Tick FOM Run for a measured error or add training points nearby.'
        : qVal === null ? missingEstimate
        : estimateName + (qVal / 100 < TGT ? ' is below ' : ' is above ') + 'the ' + tgtTxt + ' target. Tick FOM Run for a measured error.',
      trustStyle: 'border-radius: 6px; padding: 8px 10px; margin: 10px 0 2px; font-size: 12.5px; line-height: 1.45; ' + (qOut ? 'background: #fdeceb; color: #b42318; border: 1px solid #f3c4c0' : 'background: #f7f9fb; color: #5f6872; border: 1px solid #d9dee4'),
      verified: measured !== null || absError !== null,
      verifyTxt: query && (measured !== null || absError !== null) ? (Number.isFinite(query.fom_s) ? 'Full solve ' + query.fom_s.toFixed(3) + ' s · ' : '')
        + (Number.isFinite(query.rom_s) ? 'ROM solve ' + (query.rom_s * 1000).toFixed(2) + ' ms · ' : '')
        + (measured !== null ? 'relative error ' + measured.toExponential(2) + ' %' : 'absolute error ' + absError.toExponential(2) + ' (relative error undefined)') : '',
      oplots: [['est', 'Error vs. parameter'], ['eff', 'Effectivity'], ['runtime', 'Solve time'], ['valid', 'Validity map']].filter(([k]) => estOn || k !== 'eff').map(([k, name]) => ({ name, style: seg(st.oplot === k), go: () => set({ oplot: k }) })),
      qviews, qviewNotice,
      gIndDesc: curGI.desc,
      gTgtTxt: '1e-' + gTgt, gBatch: String(st.gBatch || 1), gPool: String(st.gPool || 2 * N),
      gWorkers: String((SG.workers ?? (RUN.parallel ? RUN.workers : null)) || ''),
      setGWorkers: (e) => {
        const value = e.target.value.trim(), n = Number(value);
        if (!value || (Number.isInteger(n) && n > 0 && n <= 61)) editGreedy('workers', value ? n : 0);
        else set({ _t: Date.now() });
      },
      setGTgt: (e) => { const v = Number(e.target.value); if (v > 0 && v < 1) { const k = Math.max(1, Math.min(12, Math.round(-Math.log10(v)))); editGreedy('tol', Math.pow(10, -k)); set({ gTgt: k }); } else set({ _t: Date.now() }); },
      setGBatch: (e) => { const n = Math.max(1, parseInt(e.target.value, 10) || 1); editGreedy('modes_per_step', n); set({ gBatch: n }); },
      setGPool: (e) => { const n = Math.max(4, parseInt(e.target.value, 10) || 2 * N); editGreedy('pool', n); set({ gPool: n }); },
      gRuns, gMax, setGruns: (e) => { const n = Number(e.target.value); editGreedy('max_iter', n); set({ gRuns: n }); },
      runGreedy: () => { window.STUDIO.run(PB.study, 'greedy', stageOpts('greedy', 'Run greedy')); set({ tab: 'msg' }); },
      greedyStep: 'Greedy needs no earlier runs. It writes ROM_data itself: its full-model solves are the training runs, plus the optional test runs at new points. The test runs also show how closely the estimate follows the true error.',
      step2Title: greedy ? 'Greedy loop' : 'Full-model runs', recomputeStyle: greedy ? 'display: none' : 'border: 1px solid #b9c1ca; background: #fff; padding: 4px 9px; border-radius: 6px; font-size: 12px',
      gFresh: SG.fresh_pool !== false, setGFresh: (e) => editGreedy('fresh_pool', !!e.target.checked),
      gTest: String(SG.n_test !== undefined ? SG.n_test : 4), setGTest: (e) => { const n = parseInt(e.target.value, 10); if (n >= 0) editGreedy('n_test', n); else set({ _t: Date.now() }); },
      fixedOn: !greedy, strategyBtns: [['fixed', 'Fixed sample', false], ['greedy', 'Greedy (adaptive)', true]].map((o) => ({ name: o[1], style: seg(greedy === o[2]), go: () => setStrategy(o[2]) })),
      strategyDesc: greedy ? 'Greedy chooses where to solve the full model. At every candidate point it solves the ROM, lifts the result to the full mesh and measures how far that state is from satisfying the full-order equations (the residual). It solves the full model only where this estimate is worst. Stationary and time-dependent problems alike; it builds the basis itself.'
        : 'Solve the full model at points drawn with the sampler below. The Basis stage then builds a POD basis from the training runs.',
      samplerLabel: greedy ? 'Candidate pool drawn with' : 'Sampler',
      gStat: GR ? ({ target: 'Converged', floor: 'Stopped at the residual of the full model itself (' + (GR.floor || 0).toExponential(1) + '; tighten its Newton tolerance to go further)', captured: 'Stopped: the basis already reproduces the full model (the remaining estimate is round-off)', limit: 'Stopped at the limit' }[GR.stop_reason || (GR.converged ? 'target' : 'limit')]) + ': ' + GR.n_fom_solves + ' full-model solves, ' + GR.n_modes + ' modes; worst estimate ' + (GR.history.length ? GR.history[GR.history.length - 1].max_indicator.toExponential(1) : '-') + ' against the ' + GR.tol.toExponential(0) + ' target.' + ((ef) => !GR.test || !GR.test.length ? '' : !ef.length ? ' On ' + GR.test.length + ' test runs the ROM is exact to round-off.'
          : ' On ' + GR.test.length + ' test runs the estimate is ' + Math.min(...ef).toFixed(2) + ' to ' + Math.max(...ef).toFixed(2) + ' times the true error (1 = exact, above 1 = cautious).')((GR.test || []).map((t) => t.effectivity).filter((v) => v !== null && v !== undefined)) : 'No greedy run yet. Press Run greedy: skrom.workflow.residual_greedy adds one full-model solve at a time, where the residual estimate is worst, and its history is listed here.',
      gStatStyle: 'border-radius: 6px; padding: 8px 10px; margin: 10px 0 2px; font-size: 12.5px; line-height: 1.45; ' + (!GR ? 'background: #f7f9fb; color: #5f6872; border: 1px dashed #b9c1ca' : GR.converged ? 'background: #e8f5ec; color: #1a7f37; border: 1px solid #b4dfc0' : 'background: #fff8e1; color: #9a6700; border: 1px solid #f0d58c'),
      gHist: (GR ? GR.history.slice(-6) : []).map((h) => ({ k: String(h.n_modes), e: h.max_indicator.toExponential(1), mu: h.picked ? '(' + [].concat(h.picked).map(fmtv).join(', ') + ')' : h.monitor_max_pct !== undefined && h.monitor_max_pct !== null ? h.monitor_max_pct.toExponential(1) + ' %' : '',
        style: 'display: grid; grid-template-columns: 44px 1fr 1fr; padding: 4px 8px; border-top: 1px solid #eef1f4; background: #fff' })), hasGHist: !!(GR && GR.history.length),
      splots: [['space', 'Parameter space'], ['greedy', 'Greedy convergence']].map((o) => ({ name: o[1], style: seg(st.splot === o[0]), go: () => set({ splot: o[0] }) })).filter((o, i) => greedy || i === 0),
      split: curSplit.id, setSplit: (e) => { if (isSplitD) editSplit({ method: splitMethod[e.target.value] || 'random' }); set({ split: e.target.value }); }, splitOpts: SPLITS.map((s) => ({ id: s.id, label: s.label })), splitDesc: curSplit.desc, splitAdj: curSplit.adj,
      splitBar: [0, 1, 2].map((i) => { const n = [nTrain, nVal, nTest][i];
        return { n: n > 0 ? String(n) : '', name: SETN[i], pct: Math.round(n / N * 100) + '%', style: 'flex: ' + Math.max(0.0001, n) + ' 0 0; background: ' + SETC[i] + '; display: grid; place-items: center',
          sw: 'width: 9px; height: 9px; border-radius: 2px; background: ' + SETC[i] }; }),
      splitNote: isSplitD ? 'Training builds the basis. Validation helps choose the number of modes. Test is read once, in Results.' : (!FOM && !isKF ? 'Run all uses the split in params.py: ' + nTrain + ' training, ' + nTest + ' test, no validation. Once they exist, Apply split re-divides them with the settings here. ' : SPL ? '' : FOM ? 'Current split: the params.py masks (' + nTrain + ' training, ' + nTest + ' test). ' : '') + (isKF ? nTest + ' runs are held out, the other ' + (N - nTest) + ' rotate through 5 folds of ' + nVal + '. Validation error is the mean over the folds.' : 'Training builds the basis. Validation picks the tolerance, mode count and hyper-reduction settings. Test is read once, in Results.'),
      snapSet: SETN[setOf[st.snap - 1]] || 'Training',
      msel: st.msel, setMsel: (e) => { const v = e.target.value; if (SD) window.STUDIO.edit(PB.study, () => { SD.rom = SD.rom || {}; SD.rom.selection = v; if (v === 'n' && !SD.rom.n_modes) SD.rom.n_modes = (BS && BS.n_sel) || 4; });
        set(v === 'ec' ? { msel: 'ec', bplot: 'ec' } : { msel: v, bplot: st.bplot === 'ec' && !(BS && BS.energy_curve) ? 'sv' : st.bplot }); },
      byVal: st.msel !== 'tol' && st.msel !== 'n', isTolSel: st.msel === 'tol', isNSel: st.msel === 'n',
      nModes: String(ROMC.n_modes || (BS && BS.n_sel) || 4),
      setNModes: (e) => { const n = parseInt(e.target.value, 10); if (!SD || !(n >= 1)) return set({ _t: Date.now() }); window.STUDIO.edit(PB.study, () => { SD.rom = SD.rom || {}; SD.rom.n_modes = n; }); },
      nNote: BS && BS.selection === 'n' ? 'The stored basis keeps the first ' + BS.n_sel + ' POD modes.' + (BS.n_sel < (parseInt(ROMC.n_modes, 10) || 0) ? ' Only ' + BS.n_sel + ' exist (one per independent training snapshot).' : '') : 'Press Compute SVD to keep the first ' + (ROMC.n_modes || 4) + ' POD modes, whatever variance they capture.',
      centOpts: (SD && SD.equation && SD.equation.type === 'eigen' ? [['zero', 'none (mode shapes are not centred)']] : [['mean', 'training mean'], ['initial', 'initial state'], ['zero', 'none']]).map((o) => ({ v: o[0], l: o[1] })), centVal: SD && SD.equation && SD.equation.type === 'eigen' ? 'zero' : ROMC.reference || 'mean',
      setCent: (e) => { if (SD) window.STUDIO.edit(PB.study, () => { SD.rom = SD.rom || {}; SD.rom.reference = e.target.value; }); },
      algoOpts: [['svd', 'SVD (svd_mode_selector)'], ['variance', 'SVD, variance criterion'], ['randomized', 'randomized POD'], ['incremental', 'incremental POD'], ['hierarchical', 'hierarchical POD']].map((o) => ({ v: o[0], l: o[1] })), algoVal: ROMC.algorithm || 'svd', algoOff: !ipEuclid, algoTip: ipEuclid ? 'POD algorithm used by Compute SVD' : 'Not used with the ' + ROMC.inner_product + ' inner product: Compute SVD runs weighted_pod, which has its own algorithm. Choose the Euclidean inner product to use this.', basisNote,
      setAlgo: (e) => { if (SD) window.STUDIO.edit(PB.study, () => { SD.rom = SD.rom || {}; SD.rom.algorithm = e.target.value; }); },
      fromGreedy: !!(BS && BS.algorithm === 'greedy'),
      greedyBasisNote: BS && BS.algorithm === 'greedy' ? 'This basis was built by the greedy loop (' + BS.n_sel + ' modes from ' + BS.n_train_rows + ' full-model solves). You can go straight to Online or Results. Compute SVD would replace it with a POD of the fixed sample runs.' : '',
      mselOpts: [['tol', 'Variance tolerance'], ['n', 'Fixed number of modes'], ['val', 'Lowest validation error'], ['elbow', 'Validation elbow (1-SE)']].concat(ecOK ? [['ec', 'Energy closure (experimental)']] : []).map((o) => ({ id: o[0], label: o[1] })),
      isEC: st.msel === 'ec', ecTolTxt: EC_TOL.toExponential(0).replace('e-', 'e-'), setEcTol: (e) => { const v = Number(e.target.value); if (v > 0 && v < 1) set({ ecTol: v }); else set({ _t: Date.now() }); },
      valPick: st.msel === 'ec' ? (selApplied && BS.energy ? 'Energy closure keeps ' + BS.n_sel + ' modes: the smallest subspace on which ' + (BS.energy.forced === false ? 'the energy dissipated has' : 'the energy dissipated and the work input have both') + ' converged to within ' + BS.energy.tol.toExponential(0) + ' of their values at P = ' + BS.energy.p_max + '. The variance criterion at ' + (BS.tolerance || 0).toExponential(0) + ' gives ' + BS.n_from_tolerance + ' modes. Validated for the steady-state vibration of structures; experimental for transient responses such as this study.'
        : (BS ? 'The stored basis has ' + BS.n_sel + ' modes. ' : '') + 'Press Compute SVD: the ' + (/dynamic/.test(SD.equation.type) ? 'velocity' : 'solution') + ' histories are projected on the POD modes and the smallest dimension with converged dissipated energy and work input is kept (Bhattacharyya and Cusumano, 2025). Validated for the steady-state vibration of structures; experimental for transient responses such as this study.')
        : st.msel === 'n' ? '' : !BS ? (isSplitD ? 'No basis yet. The training / validation / test split is set in Snapshots > 1 and applied when the full model runs; press Compute SVD.' : 'No basis yet. Apply split (for a validation set), then press Compute SVD.') : selApplied ? (st.msel === 'val' ? 'Validation error is lowest at ' + BS.n_sel + ' modes (select_modes, rule "min").' : 'The elbow rule keeps ' + BS.n_sel + ' modes: the smallest basis within one standard error of the best validation score (select_modes, rule "1se").')
        : 'The stored basis has ' + BS.n_sel + ' modes, chosen by ' + ({ tol: 'the variance tolerance', val: 'the lowest validation error', '1se': 'the validation elbow', energy: 'energy closure' }[BS.selection || 'tol'] || BS.selection) + '. Press Compute SVD to apply this rule.',
      trainPct: st.trainPct, valPct: st.valPct,
      setTrainPct: (e) => { const v = Number(e.target.value); if (isSplitD) editSplit({ train: v / 100 }); set({ trainPct: v, valPct: Math.min(st.valPct, 95 - v) }); },
      setValPct: (e) => { const v = Number(e.target.value); if (isSplitD) editSplit({ val: v / 100 }); set({ valPct: v, trainPct: Math.min(st.trainPct, 95 - v) }); },
      bplots: [['sv', 'Singular values'], ['conv', 'Convergence'], ['learn', 'Learning curve']].concat(st.msel === 'ec' || (BS && BS.energy_curve) ? [['ec', 'Energy closure']] : []).map((o) => ({ name: o[1], style: seg(st.bplot === o[0]), go: () => set({ bplot: o[0] }) })),
      testNote: 'The test set is scored once, after tuning. Use the validation set while you are still changing settings.',
      verdict: !RES || !rel.length ? 'No test results yet' : nUndefined ? 'Relative error unavailable for ' + nUndefined + ' of ' + nEval + ' test runs'
        : nOver === 0 ? 'All ' + nEval + ' test runs meet the ' + tgtTxt + ' target' : nOver + ' of ' + nEval + ' test runs exceed the ' + tgtTxt + ' target',
      verdictStyle: 'margin-left: auto; font-size: 13px; padding: 4px 10px; border-radius: 6px; ' + (!RES || !rel.length ? 'background: #f7f9fb; color: #5f6872' : nOver === 0 && !nUndefined ? 'background: #e8f5ec; color: #1a7f37' : 'background: #fff8e1; color: #9a6700'),
      rtabs: [['report', 'Accuracy report'], ['parity', 'Parity'], ['dist', 'Error distribution'], ['speed', 'Speed-up'], ['param', isTr ? 'By parameter and step' : 'By test run']].concat(isTr ? [['time', 'Over time']] : []).concat([['tradeoff', 'Error vs. speed-up'], ['cmp', 'Method comparison'], ['exp', 'Experiments']]).map((r) => ({ name: r[1], go: () => set({ rtab: r[0] }),
        style: 'border: 0; background: none; padding: 7px 12px; cursor: pointer; font-size: 13px; border-bottom: 2px solid ' + (st.rtab === r[0] ? A : 'transparent') + '; color: ' + (st.rtab === r[0] ? '#1f2328' : '#5f6872') + '; font-weight: ' + (st.rtab === r[0] ? '600' : '400') })),
      errScale: [['log', 'log10'], ['lin', 'linear']].map((o) => ({ name: o[1], style: seg(st.escale === o[0]), go: () => set({ escale: o[0] }) })),
      distOpts: [['rain', 'Raincloud'], ['box', 'Box plot']].map((o) => ({ name: o[1], style: seg(st.dist === o[0]), go: () => set({ dist: o[0] }) })),
      resultMethods: M.filter((m) => !m.na || methodResults[m.id] || trainedMethods[m.id]).map((m) => ({
        name: m.id === 'none' ? 'Galerkin' : m.id.toUpperCase(),
        selected: String(st.method === m.id), style: seg(st.method === m.id),
        go: () => set({ method: m.id, savedGfx: '', savedPlot: '' })
      })),
      rviews: resultViews.map((view) => ({
        name: view.label, help: 'Show ' + view.title + ' on the mesh for the selected test run.', style: seg(resultView.id === view.id), go: () => set({ rview: view.id, savedGfx: '' })
      })),
      physOpts, physId: physKey, setPhys, fields: ph.fields, studies: ph.studies, bcs, params: pr.map((p) => ({ l: p.l, min: p.min, max: p.max, unit: p.unit })), plots: ph.plots, derived, isVector: ph.vector, perRun: ph.perRun,
      energyIP: ph.vector ? 'Energy (stiffness K)' : 'Energy (K)', unit, schemaCode: '# ' + PB.rel + '/problem_def.py   (read by get_problem / register_problem)\n' + ph.schema,
      steps, phaseTabs, openHelp: () => window.STUDIO_HELP && window.STUDIO_HELP.open(), ribbon: R[id], tree, samplers, methodBtns, rows, fnRows, slots, hasSlots: slots.length > 0, phaseName: PH[curPhase],
      probDoc: PB.problem_class + ' · ' + PB.mesh_class + ', ' + PB.element + ', ' + PB.n_dofs + ' dofs', pTabs, pRows, pfLabel,
      gfxKey: GK ? JSON.stringify(GK) : '', gfxRealStyle: GK ? 'position: relative; height: 480px; background: #fbfcfd; border: 1px solid #e3e7eb; border-radius: 6px; overflow: hidden' : 'display: none',
      svgDisplay: 'display: none;',
      gfxEmpty: GK ? '' : isRes && resultViewNotice ? resultViewNotice :
        'No mesh yet. Press load_domain (Preprocessing): scikit-fem builds the mesh, and the mesh, snapshots, modes and errors are then drawn here.',
      gfxEmptyStyle: GK ? 'display: none' : 'height: 220px; display: grid; place-items: center; text-align: center; padding: 0 24px; color: #5f6872; font-size: 13px; line-height: 1.5; background: #fbfcfd; border: 1px dashed #b9c1ca; border-radius: 6px',
      exportNotebook: () => { if (PB.study) { window.STUDIO.run(PB.study, 'export', { kind: 'notebook' }); set({ tab: 'msg' }); } },
      showPython: () => set({ tab: 'code' }),
      undo: () => PB.study && window.STUDIO.undo(PB.study), redo: () => PB.study && window.STUDIO.redo(PB.study),
      newStudy, openStudy, saveModel, saveAs, ...EDV, hasSk: !EDV.hasEd && skOpts.length > 0, skOpts, skHead: st.pfile === 'params' ? 'scikit-rom' : 'scikit-fem', skVer: st.pfile === 'params' ? 'skrom.rom.rom_utils' : 'version ' + SKFEM.version,
      skNote: st.pfile === 'domain' ? 'Lists come from the installed scikit-fem: meshes with the same dimension, elements on the same reference cell. Changing them writes a domain.py edit in the Python tab; the saved snapshots then no longer match.' : st.pfile === 'forms' ? 'Everything the installed scikit-fem offers for writing forms; the example folder decides which it uses.' : 'Solvers come from scikit-fem and scikit-rom; the example\'s own choice is in problem_def.py.',
      hasPfns: pFns.length > 0, pFns, meshLines, outline, hasCurve: curve !== '', curve,
      gfxSource: 'Data: ' + (mode === 'mode' ? 'POD modes from svd_mode_selector' : mode === 'mesh' ? (PB.edges ? 'scikit-fem mesh (' + PB.edges_shown + ' of ' + PB.n_facets + ' facets drawn)' : PB.dim === 3 ? 'scikit-fem ' + PB.mesh_class + ', ' + PB.n_elements + ' elements (slice coverage shown)' : 'scikit-fem ' + PB.mesh_class + ', ' + PB.n_elements + ' elements') : 'ROM_data snapshot, probed with basis.probes') + (PB.slice ? ' · slice ' + PB.slice.through : '') + ' · ' + PB.rel,
      isProblem: id === 'problem', isSnap: id === 'snap', isBasis: id === 'basis', isHyper: id === 'hyper', isOnline: id === 'online', isResults: id === 'results', isHooks: id === 'hooks',
      showGfx: id !== 'hooks', showPlot: id !== 'hyper' || hCub, showTimeline: id === 'hooks',
      title: T.title, lead: T.lead, gfxTitle: T.gfx, computeTxt: T.compute, code: T.code, plotLabel: plotLabels[mode],
      nextTxt: st.stage === 2 ? 'Next: Online query (hyper-reduction is optional)' : st.stage === 6 ? 'Back to Geometry and physics' : 'Next: ' + stepDefs[st.stage + 1][1],
      next: () => set({ stage: st.stage === 2 ? 4 : (st.stage + 1) % 7, view: 'field' }),
      hasRuns: !!FOM, noRuns: !FOM, footCompute: id !== 'snap', computeDisabled: !!evaluationNote,
      showNext: stageDone && !stageBusy, nextWait: !stageDone || stageBusy,
      nextWaitTxt: stageBusy ? 'The next step opens when the run finishes.' : 'The next step opens once ' + ({ problem: 'the problem builds (Check)', snap: 'the full-model runs exist', basis: 'the basis is computed', online: 'a query is solved' }[id] || 'this step is done') + '.',
      showSpace: () => { set({ splot: 'space' }); if (!FOM || splitPending) fetchPlan(true); }, showSpaceTxt: !FOM || splitPending ? 'Show parameter space (planned runs)' : 'Show parameter space',
      manyParams: pr.filter((q) => !q.none).length >= 3,
      pViewBtns: [['pair', 'One pair', !st.pPairs], ['all', 'All pairs', !!st.pPairs]].map((o) => ({ name: o[1], style: seg(o[2]), go: () => set({ pPairs: o[0] === 'all' }) })),
      pairOne: !st.pPairs,
      pAxOpts: pr.filter((q) => !q.none).map((q, k) => ({ v: String(k), l: q.l })),
      pxVal: String(st.pX || 0), pyVal: String(st.pY === undefined ? 1 : st.pY),
      setPx: (e) => set({ pX: Number(e.target.value), splot: 'space' }), setPy: (e) => set({ pY: Number(e.target.value), splot: 'space' }),
      legacySplit: !isSplitD && !!FOM, applySplit: act('Apply split'), applySplitTip: FOM ? 'Re-divide the stored runs into training, validation and test sets with the settings above' : 'Needs the full-model runs first (Run full model)',
      compute: () => { if (id === 'hooks') return checkHooks();
        if (isRes) return evaluate(cur);
        if (id === 'online') return runOnline('Solve');
        if (id === 'hyper' && noHR) return set({ stage: 4, view: 'field' });
        const sname = { problem: 'load_domain', snap: 'Resume', basis: 'Compute SVD', hyper: 'Train', online: 'Solve' }[id];
        window.STUDIO.run(PB.study, ACT[sname], stageOpts(ACT[sname], sname)); set({ tab: 'msg' }); },
      msg: stageMsg.t,
      msgStyle: 'border-radius: 6px; padding: 8px 10px; margin-top: 10px; font-size: 13px; ' + stageMsg.style,
      hCub, hModes: hK ? String(hK) : '',
      hModesTip: { ecsw: 'skrom hyperreduce(svd=True, n_components=k): randomized SVD of the training matrix, NNLS on its k leading rows. Blank: NNLS on the whole matrix.',
        ecm: 'skrom ECM(n_components=k): the empirical cubature integrates the k leading left singular vectors. Blank: every singular value above round-off relative to the largest (numerical rank), as ECSW.',
        deim: 'skrom deim(n_modes=k): k POD modes of the nonlinear-term snapshots (plus extra_modes), then DEIM / S-OPT sampling. Blank: tol_f decides.',
        gnat: 'skrom GNAT(n_modes=k): k POD modes of the residual snapshots. Blank: tol decides.' }[cur.id] || '',
      setHModes: (e) => { if (!SD) return; const v = String(e.target.value).trim(), k = parseInt(v, 10);
        if (v && !(k >= 1)) return set({ _t: Date.now() });
        window.STUDIO.edit(PB.study, () => { const t = hTrain();
          if (!v) { delete t[hKey]; if (cur.id === 'ecsw') delete t.svd; } else { t[hKey] = k; if (cur.id === 'ecsw') t.svd = true; } }); },
      hModesNote: (() => {
        if (!HSVD) return 'Compute SVD draws the singular values of the ' + ({ deim: 'nonlinear-term snapshots', gnat: 'residual snapshots' }[cur.id] || 'training matrix') + '; then pick the modes.'
          + (cur.id === 'ecsw' || cur.id === 'ecm' ? ' Training reuses that SVD, so the matrix is built only once.' : '');
        const SV = HSVD.singular_values, UC = hUncaptured(SV);
        const at = (k) => { const e = UC[Math.min(k, SV.length) - 1]; return k + ' modes leave ' + (e > 1e-16 ? e.toExponential(1) : 'below 1e-16') + ' of the variance'; };
        const sug = [1e-4, 1e-6, 1e-8].map((t) => { const i = UC.findIndex((e) => e <= t); return i >= 0 ? 'uncaptured ≤ ' + t.toExponential(0) + ': ' + (i + 1) : null; }).filter(Boolean);
        return (hK ? at(hK) + '. ' : '') + (sug.length ? sug.join(', ') + ' modes' : 'all ' + SV.length + ' computed modes leave ' + UC[SV.length - 1].toExponential(1)) + ' (of the ' + SV.length + ' singular values computed).';
      })(),
      hSvd: () => { if (!PB.study || !hCub) return; window.STUDIO.run(PB.study, 'hyper', Object.assign(stageOpts('hyper', 'Train'), { svd_only: true })); set({ tab: 'msg' }); },
      hyperData: st.method === 'gnat' ? 'residual snapshots of the training runs' : st.method === 'deim' ? 'nonlinear-term snapshots of the training runs' : 'element contributions of the training snapshots',
      testSetTxt: FOM ? nTest + ' held-out test runs' + (isSplitD ? ' (split set before the runs, Snapshots > 1)' : STG.split ? ' (Apply split)' : ' (params.py masks)') : 'no snapshots yet (' + nTest + ' test runs planned)', tgtTxt, setTgt,
      hasHR: !noHR, romLabel: resultModelName,
      tris, ghost, edges, arrows, showBar, cbar, cticks,
      stats: S, plotTitle, xLabel, yLabel, bars, dots, hlines, labels, line, showLine, chartPts, bands, tl,
      plotLegend, plotViewBox: '0 0 760 ' + (230 + (plotLegend.length ? 8 + 20 * plotLegend.length : 0)),
      gfxBtns, gfxOpts, hasGfxOpts: gfxOpts.length > 0, clipOn, clipPos: st.clipPos, clipTxt: clipOn ? st.clipAx + ' at ' + st.clipPos + '% of the extent' : '', setClipPos: (e) => set({ clipPos: Number(e.target.value) }), tabs, tabCode: st.tab === 'code' && !codeBlocks.length && !fEditing, fileBtns, hasFileBtns: fileBtns.length > 0, editedNote, hasEditedNote: !!editedNote, fEditing, fEdit, tabBlocks: st.tab === 'code' && codeBlocks.length > 0 && !fEditing, codeBlocks, tabMap: st.tab === 'map', mapRows, mapCounts, mapLead, mapEx, mapToggle: () => set({ mapAll: !st.mapAll }), mapToggleTxt: st.mapAll ? 'Show this stage only' : 'Show all stages', adv, hasAdv: adv.length > 0, tabSchema: st.tab === 'schema', tabMsg: st.tab === 'msg', tabProg: st.tab === 'prog', log, prog,
      fnName: curFn.name, fnSig: curFn.sig, fnSlot: curFn.slot || curFn.file || '',
      editHooks, fnCode, lineNums: nums.join('\n'),
      testFn: () => checkHooks(),
      testOut: (() => { const S_ = window.STUDIO || {}, f = (S_.failed || {})[PB.study + '/check'];
        if (S_.runningFor?.(PB.study) === PB.study + ' / check') return 'Checking: building the problem and registering the hooks...';
        if (f) return 'Check failed: ' + f;
        const LG = S_.log || [], k0 = LG.map((l) => l.m).lastIndexOf(LG.map((l) => l.m).filter((m) => m.indexOf('check started for ' + PB.study) >= 0).pop());
        const reg = k0 < 0 ? [] : LG.slice(k0).filter((l) => /hook registered/.test(l.m)).map((l) => l.m.replace(/.*hook registered: /, ''));
        return st.tested ? 'Check done. Hooks registered by skrom.workflow.hooks: ' + (reg.length ? Array.from(new Set(reg)).join(', ') : 'none (define after_* functions in Python hooks)') + '.'
          : 'Check builds this problem and registers the after_* functions from the study\'s Python hooks with skrom.workflow.hooks.'; })(),
      testStyle: 'margin-top: 8px; padding: 8px 10px; border-radius: 6px; font-family: Consolas, monospace; font-size: 12.5px; ' + (st.tested ? 'background: #e8f5ec; color: #1a7f37; border: 1px solid #b4dfc0' : 'background: #eef1f4; color: #5f6872; border: 1px solid #d9dee4'),
      snap: Math.min(st.snap, Math.max(1, N)), snapN: Math.min(st.snap, Math.max(1, N)), setSnap: (e) => set({ snap: Number(e.target.value) }),
      tolExp: st.tol, tolTxt: SD && Number(ROMC.tolerance) > 0 ? Number(ROMC.tolerance).toExponential().replace('e-', 'e-') : '1e-' + st.tol, modes: Math.max(1, modeMax), modeN, modeOf: BS ? modeN + ' of ' + modeMax : 'no basis yet',
      setTol: (e) => { const v = Number(e.target.value); if (SD) window.STUDIO.edit(PB.study, () => { SD.rom = SD.rom || {}; SD.rom.tolerance = Math.pow(10, -v); }); set({ tol: v }); }, setMode: (e) => set({ mode: Number(e.target.value), view: 'field' }),
      methodDesc: cur.desc,
      queryHeaders: queryColumns.map((q) => q.l),
      queryGrid: 'min-width: ' + (239 + 64 * queryColumns.length) + 'px; grid-template-columns: 30px ' + (queryColumns.length ? 'repeat(' + queryColumns.length + ', minmax(58px, 1fr)) ' : '') + 'minmax(59px, .8fr) 106px 26px',
      queryRows: queryTable.rows.map((row, i) => {
        const saved = STG.query;
        const mu = row.map(Number), valid = validPoint(row);
        const samePoint = (values) => valid && values?.length === mu.length && values.every((v, j) => v === mu[j]);
        const matches = (r) => (saved?.method || 'none') === queryMethod && samePoint(r?.mu);
        const result = saved?.rows?.find(matches) || (matches(saved) ? saved : null);
        const fomSaved = (PB.query_fom_points || []).some(samePoint);
        return { index: i + 1, selected: String(i === queryTable.selected), select: () => updateQueryTable({ selected: i, notice: '' }),
          remove: () => updateQueryTable({ rows: queryTable.rows.filter((_, j) => j !== i), fomRows: queryFomFlags.filter((_, j) => j !== i), selected: Math.max(0, Math.min(queryTable.selected - (i < queryTable.selected ? 1 : 0), queryTable.rows.length - 2)), notice: '' }),
          runFom: queryFomFlags[i], tickFom: (e) => updateQueryTable({ fomRows: queryFomFlags.map((flag, j) => i === j ? e.target.checked : flag) }),
          fomSaved, fomDisabled: !valid || !!window.STUDIO?.runningFor?.(PB.study), fomLabel: 'Run FOM for row ' + (i + 1), deleteFomLabel: 'Delete saved FOM data for row ' + (i + 1),
          deleteFom: () => {
            if (!valid || window.STUDIO?.runningFor?.(PB.study) || !window.confirm('Delete the shared FOM reference at (' + mu.join(', ') + ')?')) return;
            updateQueryTable({ fomRows: queryFomFlags.map((flag, j) => samePoint(queryTable.rows[j].map(Number)) ? false : flag) });
            window.STUDIO.run(PB.study, 'delete_query_fom', { mu });
            this.setState({ tab: 'msg' });
          },
          only: queryTable.rows.length === 1, timing: result ? fmtv(result.rom_seconds) + ' s' : '—',
          cells: row.map((value, j) => ({ value, label: queryColumns[j].l + ', row ' + (i + 1), edit: (e) => updateQueryTable({ rows: queryTable.rows.map((r, k) => k === i ? r.map((v, col) => col === j ? e.target.value : v) : r), notice: '' }) })) };
      }),
      addQueryRow: () => updateQueryTable({ rows: [...queryTable.rows, queryColumns.map(() => '')], notice: '' }),
      queryNotice: queryTable.notice,
      // rows outside the sampled parameter range: the ROM extrapolates there (said before Solve, not only after)
      queryRangeWarn: (() => {
        const fmt = (v) => +(+v).toPrecision(4);
        const bad = queryTable.rows.map((r, i) => queryColumns.map((q, j) => { const v = Number(r[j]);
          return Number.isFinite(v) && (v < Math.min(q.min, q.max) || v > Math.max(q.min, q.max)) ? q.l + ' = ' + fmt(v) + ' (range ' + fmt(q.min) + ' to ' + fmt(q.max) + ')' : null; })
          .filter(Boolean).map((t) => 'row ' + (i + 1) + ': ' + t)).flat();
        return bad.length ? 'Outside the training range, the ROM extrapolates and its error is unknown: ' + bad.slice(0, 4).join('; ') + (bad.length > 4 ? '; ...' : '') + '. Tick Run in the FOM column to check it.' : '';
      })(),
      exportQueryFields: () => { window.STUDIO.run(PB.study, 'export', { kind: 'query' }); set({ tab: 'msg' }); },
      exportQueryNpz: () => { window.STUDIO.run(PB.study, 'export', { kind: 'query_npz' }); set({ tab: 'msg' }); },
      noQueryFields: !query && !(savedQueryRows || []).some(Boolean),
      qexpStyle: seg(false),
      queryExportNote: query || (savedQueryRows || []).some(Boolean) ? 'ROM fields; full model and error where Run was ticked.' : 'Solve first.',
      downloadQueryTemplate: () => window.STUDIO_UI.save(new Blob([queryColumns.map((q) => q.l).join(',') + '\r\n' + defaultPoint.join(',') + '\r\n'], { type: 'text/csv;charset=utf-8' }), (PB.study || 'study') + '_query_template.csv'),
      uploadQueryCsv: async (e) => {
        const file = e.target.files?.[0];
        if (!file) return;
        e.target.value = '';
        try {
          const lines = (await file.text()).replace(/^\uFEFF/, '').split(/\r\n|\n|\r/).filter((line) => line.trim());
          const cells = (line) => line.split(',').map((v) => v.trim().replace(/^"([^"]*)"$/, '$1'));
          const header = cells(lines.shift() || '');
          if (header.length !== queryColumns.length || header.some((v, i) => v !== queryColumns[i].l)) throw new Error('Use the CSV template and keep the column headers in order.');
          const rows = lines.map(cells), bad = rows.findIndex((r) => !validPoint(r));
          if (!rows.length) throw new Error('Add at least one parameter row to the CSV.');
          if (bad >= 0) throw new Error('CSV data row ' + (bad + 1) + ' must contain one finite number per parameter.');
          updateQueryTable({ rows, fomRows: [], selected: 0, notice: 'Loaded ' + rows.length + ' row(s).' });
        } catch (error) { updateQueryTable({ notice: error.message }); }
      },
      sweepNote: pr[0].none ? '' : 'Sweep varies ' + pr[0].l + ' over 15 points. Verify sweep also solves the full model at each point.',
      status: PH[curPhase] + ' · ' + ph.file + ' (' + ph.label + '): ' + (PB.n_elements ? PB.n_elements.toLocaleString() + ' elements' : 'mesh not built') + ', ' + (BS ? BS.n_sel + '-mode basis' : 'no basis yet') + ', ' + (noHR ? 'no hyper-reduction' : cur.name) + ', ' + hookNames.length + ' Python hook' + (hookNames.length === 1 ? '' : 's')
    };
  }
}
