/* Study editor for the workbench problem panels. Every field edits the study JSON; the bridge
   saves it, the server writes the scikit-rom problem folder (codegen.py), and the record is rebuilt.
   Works for any problem, not only the bundled examples. */
'use strict';

const TEMPLATES = {
  // no example: a unit square, P1 elements and nothing else; parameters, weak forms and boundary conditions are added
  // in Preprocessing (the checks list what is still missing)
  blank: { blank: true, label: 'Blank study', desc: 'Start from nothing: no parameters, no weak forms, no boundary conditions. Add your own in Preprocessing.', study: {
    title: 'New study', mesh: { source: 'constructor', class: 'MeshTri', constructor: 'init_sqsymmetric', args: '', refine: 3 },
    element: { name: 'ElementTriP1' }, parameters: [],
    equation: { type: 'linear', terms: [], dirichlet: [] }, run: { n_snapshots: 16 } } },
  poisson: { group: 'Thermal', label: 'Poisson equation on a square', desc: 'Steady diffusion with a source; Galerkin POD on affine terms. The usual starting point for heat or potential problems.', study: {
    title: 'Poisson problem', mesh: { source: 'constructor', class: 'MeshTri', constructor: 'init_sqsymmetric', args: '', refine: 4 },
    element: { name: 'ElementTriP1' }, parameters: [{ name: 'k', low: 1, high: 10 }, { name: 'f0', low: 0.5, high: 2 }],
    equation: { type: 'linear', terms: [
      { id: 'a', form: 'bilinear', integrand: 'dot(grad(u), grad(v))', on: 'all', coef: 'k', label: 'diffusion' },
      { id: 'l', form: 'linear', integrand: 'np.sin(np.pi * x[0]) * v', on: 'all', coef: 'f0', label: 'source' }],
      dirichlet: [{ on: 'whole boundary', preset: 'all', value: '0.0' }] },
    rom: { reference: 'mean', tolerance: 1e-6 }, run: { n_snapshots: 16 } } },
  elasticity: { group: 'Solid', label: 'Cantilever in plane strain', desc: 'Vector displacement field with Lame terms and a clamped edge; parameters E and nu.', study: {
    title: 'Plane-strain cantilever', mesh: { source: 'constructor', class: 'MeshQuad', constructor: 'init_tensor', args: 'np.linspace(0, 5, 41), np.linspace(0, 1, 9)' },
    boundaries: [{ name: 'left', expr: 'np.isclose(x[0], 0)' }, { name: 'right', expr: 'np.isclose(x[0], 5)' }],
    element: { name: 'ElementQuad1', vector: true }, parameters: [{ name: 'E', low: 1, high: 10 }, { name: 'nu', low: 0.2, high: 0.4 }],
    definitions: 'from skfem.models.elasticity import lame_parameters',
    equation: { type: 'linear', terms: [
      { id: 'Klam', form: 'bilinear', integrand: 'trace(sym_grad(u)) * trace(sym_grad(v))', on: 'all', coef: 'lame_parameters(E, nu)[0]' },
      { id: 'Kmu', form: 'bilinear', integrand: '2.0 * ddot(sym_grad(u), sym_grad(v))', on: 'all', coef: 'lame_parameters(E, nu)[1]' },
      { id: 'traction', form: 'linear', integrand: '-1e-2 * v[1]', on: 'boundary:right', coef: '1.0' }],
      dirichlet: [{ on: 'left', value: '0.0', components: 'all' }] },
    rom: { reference: 'mean', tolerance: 1e-6 }, run: { n_snapshots: 16 } } },
  transient: { group: 'Thermal', label: 'Transient heat conduction', desc: 'Mass and stiffness terms integrated with the theta method; snapshots are whole time histories.', study: {
    title: 'Transient heat', mesh: { source: 'constructor', class: 'MeshTri', constructor: 'init_sqsymmetric', refine: 4 },
    element: { name: 'ElementTriP1' }, parameters: [{ name: 'k', low: 0.1, high: 2 }],
    equation: { type: 'transient', terms: [
      { id: 'mass', form: 'bilinear', integrand: 'u * v', role: 'mass', coef: '1.0' },
      { id: 'diffusion', form: 'bilinear', integrand: 'dot(grad(u), grad(v))', role: 'stiffness', coef: 'k' },
      { id: 'source', form: 'linear', integrand: '1.0 * v', coef: '1.0' }],
      dirichlet: [{ on: 'lambda x: np.isclose(x[0], 0) | np.isclose(x[0], 1)', preset: 'left+right', value: '0.0' }],
      initial: '0.0', time: { t_end: 0.5, n_steps: 50, theta: 1.0 } },
    rom: { reference: 'initial', tolerance: 1e-4 }, run: { n_snapshots: 8 } } },
  nonlinear: { group: 'Thermal', label: 'Nonlinear diffusion (Newton)', desc: 'Residual and Jacobian solved by Newton; ready for ECSW, ECM or DEIM hyper-reduction.', study: {
    title: 'Nonlinear diffusion', mesh: { source: 'constructor', class: 'MeshTri', constructor: 'init_sqsymmetric', refine: 4 },
    element: { name: 'ElementTriP1' }, parameters: [{ name: 'beta', low: 0.1, high: 2 }],
    equation: { type: 'nonlinear', residual: '(1 + beta * u**2) * dot(grad(u), grad(v)) - 10.0 * v',
      jacobian: '(1 + beta * u**2) * dot(grad(du), grad(v)) + 2 * beta * u * du * dot(grad(u), grad(v))',
      dirichlet: [{ on: 'whole boundary', preset: 'all', value: '0.0' }],
      initial_guess: '0.0', newton: { tol: 1e-8, maxit: 30, alpha: 1.0 } },
    rom: { reference: 'mean', tolerance: 1e-6, start: 'reference', newton: { tol: 1e-8, maxit: 30 } },
    hyper: { ecsw: { train: { const_tol: 1e-8, zero_tol: 1e-8, plot: false } } }, run: { n_snapshots: 12 } } },
  nonlinear_transient: { group: 'Thermal', label: 'Nonlinear transient diffusion', desc: 'Edit the time grid, volume residual and Jacobian, and boundary integrals.', study: {
    title: 'Nonlinear transient diffusion',
    mesh: { source: 'constructor', class: 'MeshTri', constructor: 'init_sqsymmetric', refine: 2 },
    element: { name: 'ElementTriP1' }, parameters: [{ name: 'k', low: 0.1, high: 2 }],
    equation: { type: 'nonlinear_transient',
      residual: '(u - uprev) * v / dt + (k + u**2) * dot(grad(u), grad(v)) - v',
      jacobian: 'du * v / dt + (k + u**2) * dot(grad(du), grad(v)) + 2 * u * du * dot(grad(u), grad(v))',
      dirichlet: [{ on: 'whole boundary', preset: 'all', value: '0.0' }],
      initial: '0.0', time: { t_end: 0.5, n_steps: 20 } },
    rom: { reference: 'initial', tolerance: 1e-4 }, run: { n_snapshots: 8 } } },
  stokes: { group: 'Fluid', label: 'Stokes flow over a backward-facing step', desc: 'Incompressible creeping flow: velocity and pressure on P1 with Brezzi-Pitkaranta stabilisation, a parabolic inflow whose peak speed U is a parameter, no-slip walls and a free outflow. The ROM is nearly exact with three modes.', study: {
    title: 'Stokes flow over a backward-facing step',
    mesh: { source: 'script', class: 'MeshTri', script: 'mesh = MeshTri.init_tensor(np.linspace(0, 6, 61), np.linspace(0, 1, 21))\nmid = mesh.p[:, mesh.t].mean(axis=1)                 # element centres\nmesh = mesh.remove_elements(np.nonzero((mid[0] < 1.0) & (mid[1] < 0.5))[0])   # the step' },
    boundaries: [{ name: 'inlet', expr: 'np.isclose(x[0], 0.0)' }, { name: 'outlet', expr: 'np.isclose(x[0], 6.0)' },
      { name: 'walls', expr: '~np.isclose(x[0], 0.0) & ~np.isclose(x[0], 6.0)' }],
    element: { name: 'ElementTriP1', fields: ['ux', 'uy', 'p'], tests: ['vx', 'vy', 'q'] },
    parameters: [{ name: 'nu', low: 0.5, high: 2 }, { name: 'U', low: 0.5, high: 2 }],
    equation: { type: 'linear', terms: [
      { id: 'viscous', form: 'bilinear', integrand: 'dot(grad(ux), grad(vx)) + dot(grad(uy), grad(vy))', on: 'all', coef: 'nu', label: 'nu grad u : grad v' },
      { id: 'pressure', form: 'bilinear', integrand: '-p * (grad(vx)[0] + grad(vy)[1]) - q * (grad(ux)[0] + grad(uy)[1])', on: 'all', coef: '1.0', label: '-p div v - q div u' },
      { id: 'stabilisation', form: 'bilinear', integrand: '-0.1 * w.h**2 * dot(grad(p), grad(q))', on: 'all', coef: '1.0 / nu', label: 'Brezzi-Pitkaranta pressure stabilisation' },
      { id: 'body_force', form: 'linear', integrand: '0.0 * vx', on: 'all', coef: '1.0', label: 'body force (none)' }],
      dirichlet: [{ on: 'walls', value: '0.0', components: '0,1' },
        { on: 'inlet', value: 'U * 16.0 * (x[1] - 0.5) * (1.0 - x[1])', components: '0' },
        { on: 'inlet', value: '0.0', components: '1' }] },
    rom: { reference: 'mean', tolerance: 1e-8 }, run: { n_snapshots: 8 } } },
};
window.STUDY_TEMPLATES = TEMPLATES;

// Dirichlet "fixed on" choices for the chosen domain: [key, label, lambda]. The keys (left, right, ...)
// carry over when the domain changes, so "left side" of a square becomes "left half" of a circle.
// Lambdas get facet midpoints x and only see boundary facets (codegen: facets_satisfying(..., boundaries_only=True)).
window.dirichletPresets = function (m, PB) {
  const g = (v) => String(Number(Number(v).toPrecision(6)));
  const cls = String(m.class || ''), ctor = String(m.constructor || ''), dim = /^MeshLine/.test(cls) ? 1 : /^Mesh(Tet|Hex|Wedge)/.test(cls) ? 3 : 2;
  const built = PB && String(PB.mesh_class || '').replace(/1$/, '') === cls.replace(/1$/, '') && Array.isArray(PB.bbox) && PB.bbox.length === dim && PB.n_vertices > 0;
  const round = m.source === 'constructor' && /^init_(circle|ball)$/.test(ctor);
  const W = [['all', round ? (dim === 3 ? 'whole surface (the sphere)' : 'whole periphery (the circle)') : 'whole boundary', 'whole boundary']];
  const iso = (i, v) => 'np.isclose(x[' + i + '], ' + g(v) + ')';
  if (m.source === 'constructor' && /^init_(circle|ball)$/.test(ctor)) {
    const ax = [['left', 'right', 'x'], ['bottom', 'top', 'y'], ['back', 'front', 'z']].slice(0, dim);
    const part = dim === 3 ? ' hemisphere of the surface' : ' arc of the circle';   // pieces of the periphery, never the interior
    return W.concat(ax.flatMap((a, i) => [[a[0], a[0] + part + ' (' + a[2] + ' < 0)', 'lambda x: x[' + i + '] < 0'], [a[1], a[1] + part + ' (' + a[2] + ' > 0)', 'lambda x: x[' + i + '] > 0']]));
  }
  if (m.source === 'constructor' && ctor === 'init_lshaped')        // [-1, 1]^2 without the quadrant x > 0, y > 0
    return W.concat([['left', 'left side (x = -1)', 'lambda x: ' + iso(0, -1)], ['right', 'right side (x = 1)', 'lambda x: ' + iso(0, 1)],
      ['bottom', 'bottom side (y = -1)', 'lambda x: ' + iso(1, -1)], ['top', 'top side (y = 1)', 'lambda x: ' + iso(1, 1)],
      ['left+right', 'left and right sides', 'lambda x: ' + iso(0, -1) + ' | ' + iso(0, 1)], ['bottom+top', 'bottom and top sides', 'lambda x: ' + iso(1, -1) + ' | ' + iso(1, 1)],
      ['notch', 're-entrant corner edges (x = 0, y = 0)', 'lambda x: ' + iso(0, 0) + ' | ' + iso(1, 0)]]);
  if (m.source === 'constructor' && ctor === 'init_refdom' && /^Mesh(Tri|Tet)/.test(cls)) {   // reference triangle / tetrahedron
    const ax = ['x', 'y', 'z'].slice(0, dim), nm = ['left', 'bottom', 'back'];
    return W.concat(ax.map((a, i) => [nm[i], (dim === 2 ? nm[i] + ' side' : a + ' = 0 face') + ' (' + a + ' = 0)', 'lambda x: ' + iso(i, 0)]))
      .concat([['slant', (dim === 2 ? 'hypotenuse' : 'slanted face') + ' (' + ax.join(' + ') + ' = 1)', 'lambda x: np.isclose(' + ax.map((a, i) => 'x[' + i + ']').join(' + ') + ', 1)']]);
  }
  // boxes: the unit square / cube constructors, or the bounding box of the built mesh (init_tensor, files, scripts)
  const known = m.source === 'constructor' && /^(init|init_sqsymmetric|init_symmetric|init_refdom)$/.test(ctor);
  const bb = known ? Array.from({ length: dim }, () => [0, 1]) : built ? PB.bbox : null;
  if (!bb) return W;
  const side = m.source === 'constructor' ? '' : ' of the bounding box';
  if (dim === 1) return [['left', 'left end (x = ' + g(bb[0][0]) + ')', 'lambda x: ' + iso(0, bb[0][0])], ['right', 'right end (x = ' + g(bb[0][1]) + ')', 'lambda x: ' + iso(0, bb[0][1])],
    ['all', 'both ends', 'lambda x: ' + iso(0, bb[0][0]) + ' | ' + iso(0, bb[0][1])]];
  const N = [['left', 'right', 'x'], ['bottom', 'top', 'y'], ['back', 'front', 'z']].slice(0, dim);
  const one = N.flatMap((n, i) => [[n[0], n[0] + ' side' + side + ' (' + n[2] + ' = ' + g(bb[i][0]) + ')', 'lambda x: ' + iso(i, bb[i][0])],
    [n[1], n[1] + ' side' + side + ' (' + n[2] + ' = ' + g(bb[i][1]) + ')', 'lambda x: ' + iso(i, bb[i][1])]]);
  const two = N.map((n, i) => [n[0] + '+' + n[1], n[0] + ' and ' + n[1] + ' sides', 'lambda x: ' + iso(i, bb[i][0]) + ' | ' + iso(i, bb[i][1])]);
  return W.concat(one, two);
};

// One function of a generated forms file: the decorated def of term `id` (blocks are separated by blank lines).
window.formChunks = (text) => String(text || '').split(/\n\n+(?=@|FORMS = )/);
window.formChunk = (text, id) => window.formChunks(text).find((b) => new RegExp('^def ' + id + '\\(', 'm').test(b)) || '';

const PRESETS = [
  ['Diffusion  ∇u·∇v', 'bilinear', 'dot(grad(u), grad(v))'], ['Mass / reaction  u v', 'bilinear', 'u * v'],
  ['Advection  (a·∇u) v', 'bilinear', '(1.0 * grad(u)[0] + 0.0 * grad(u)[1]) * v'],
  ['Elasticity λ  tr ε(u) tr ε(v)', 'bilinear', 'trace(sym_grad(u)) * trace(sym_grad(v))'], ['Elasticity μ  2 ε(u):ε(v)', 'bilinear', '2.0 * ddot(sym_grad(u), sym_grad(v))'],
  ['Unit source  v', 'linear', '1.0 * v'], ['Source f(x) v', 'linear', 'np.sin(np.pi * x[0]) * v'], ['Traction y  v[1]', 'linear', '1.0 * v[1]'],
];

window.studyEditor = function (PB, st, set, SKFEM) {
  const S = window.STUDIO, name = PB.study, sd = S.studies[name];
  const NOFIX = { pyFixStyle: 'display: none', pyInstall: () => {}, pyInstallTxt: '', pyOpts: [], pySel: '', pyPick: () => {}, pyNote: '' };
  if (!sd) return Object.assign({ hasEd: false, edSecs: [], edErr: '', edErrStyle: 'display: none' }, NOFIX);
  const edit = (fn) => S.edit(name, fn);
  const opt = (o) => (Array.isArray(o) ? { v: String(o[0]), l: o[1] } : { v: String(o), l: String(o) });
  const F = (label, obj, key, kind, x) => {
    x = x || {};
    const val = obj[key];
    let opts = (x.opts || []).map(opt);
    if (kind === 'sel' && val != null && !opts.some((o) => o.v === String(val))) opts = [{ v: String(val), l: String(val) }].concat(opts);
    // code boxes take the full panel width, with the label above them
    return { label, api: x.api || '', ph: x.ph || '', rows: x.rows || 6, cols: kind === 'area' ? 'minmax(0, 1fr)' : '128px minmax(0, 1fr)', font: x.mono ? 'Consolas, monospace' : 'inherit',
      // an unset choice shows the default scikit-rom uses (the first option), never an empty box
      v: kind === 'check' ? !!val : kind === 'sel' && (val == null || val === '') && opts.length ? opts[0].v : val == null ? '' : typeof val === 'object' ? JSON.stringify(val) : String(val),
      isSel: kind === 'sel', isText: kind === 'text' || kind === 'num' || kind === 'json', isArea: kind === 'area' || kind === 'jsonarea', isCheck: kind === 'check', isFile: false, isBtn: false, isRO: false, opts,
      on: (e) => {
        let v = kind === 'check' ? e.target.checked : e.target.value;
        // keep a half-typed number ("0.", "1e-") as text so the re-render does not swallow the "." or "e"
        if (kind === 'num') { const t = v.trim(); v = t === '' ? null : (Number.isFinite(Number(t)) && String(Number(t)) === t) ? Number(t) : (Number.isFinite(Number(t)) ? t : (/^[-+]?\d*\.?\d*(e[-+]?\d*)?$/i.test(t) ? t : Number(t))); }
        if (kind === 'json' || kind === 'jsonarea') { try { v = v.trim() ? JSON.parse(v) : {}; } catch (err) { S.flag(name, 'JSON: ' + err.message); return; } }
        edit(() => { obj[key] = v; if (x.after) x.after(v); });
      } };
  };
  const B = (label, text, go) => ({ label, v: text, isBtn: true, cols: '128px minmax(0, 1fr)', on: go, api: '', ph: '', opts: [], isSel: false, isText: false, isArea: false, isCheck: false, isFile: false, isRO: false });
  const petsc = (state, activate, deactivate) => ({
    label: 'PETSc', cols: '128px minmax(0, 1fr)', isPetsc: true,
    active: String(state === 'active'), inactive: String(state === 'inactive'),
    activate: () => { if (state !== 'active') edit(activate); },
    deactivate: () => { if (state !== 'inactive') edit(deactivate); },
  });
  const petscBackend = (config, key, automatic = 'auto') => {
    const backend = config[key] || automatic;
    return petsc(backend === 'petsc' ? 'active' : backend === 'auto' ? 'auto' : 'inactive',
      () => { config[key] = 'petsc'; }, () => { config[key] = 'scipy'; });
  };
  const sec = (title, note, fields, btns) => ({ title, note: note || '', fields, btns: btns || [] });
  const m = sd.mesh = sd.mesh || {};
  m.repair = m.repair || { merge_duplicates: false, remove_flat: false, smooth: 0, orient: false };
  const el = sd.element = sd.element || {}, eq = sd.equation = sd.equation || { type: 'linear', terms: [], dirichlet: [] };
  eq.terms = eq.terms || []; eq.dirichlet = eq.dirichlet || []; sd.boundaries = sd.boundaries || []; sd.domains = sd.domains || [];
  sd.parameters = sd.parameters || []; sd.sampling = sd.sampling || { sampler: 'generate_sobol', train_seed: 0, test_seed: 1 };
  sd.rom = sd.rom || {}; sd.run = sd.run || { n_snapshots: 16 };
  const C = (SKFEM.compat && SKFEM.compat.meshes) || {};
  const meshes = Object.keys(SKFEM.meshes).filter((k) => !Object.keys(C).length || C[k]);
  const ctors = C[m.class] ? Object.keys(C[m.class]) : ((SKFEM.meshes[m.class] || {}).init || []);
  const ck = C[m.class] && (C[m.class][m.constructor] || C[m.class].init_refdom || C[m.class][Object.keys(C[m.class])[0]]);
  const elements = ck ? ck.elements : Object.keys(SKFEM.elements);
  const bnames = Array.from(new Set((PB.boundaries || []).concat(sd.boundaries.map((b) => b.name))));
  const boundaryChoices = [['whole boundary', 'Whole exterior boundary']].concat(bnames.filter((b) => b !== 'whole boundary').map((b) => [b, b]));
  const onOpts = [['all', 'Whole domain']].concat(sd.domains.map((d) => ['domain:' + d.name, 'domain: ' + d.name]))
    .concat(boundaryChoices.map(([key, label]) => ['boundary:' + key, label]));
  // "fixed on": a side of the chosen domain, a named boundary, or your own lambda / mesh tag
  const DP = window.dirichletPresets(m, PB), DPk = {};
  DP.forEach((p) => { DPk[p[0]] = p; });
  const dKey = (d) => {
    if (d.preset === 'custom') return 'custom';
    if (d.preset && DPk[d.preset]) return d.preset;
    const hit = DP.find((p) => p[2] === String(d.on || '').trim());
    return hit ? hit[0] : bnames.indexOf(d.on) >= 0 ? 'name:' + d.on : 'custom';
  };
  // a preset follows the domain: change the mesh and "left side" is rewritten for the new geometry
  // studies made from the earlier templates carry their unit-square lambdas: read them as the presets they were
  const LEGACY = { 'lambda x: np.isclose(x[0], 0) | np.isclose(x[0], 1) | np.isclose(x[1], 0) | np.isclose(x[1], 1)': 'all',
    'lambda x: np.isclose(x[0], 0) | np.isclose(x[0], 1)': 'left+right', 'lambda x: np.full(x.shape[1], True)': 'all' };
  const legacy = eq.dirichlet.filter((d) => (!d.preset || d.preset === 'all') && LEGACY[String(d.on || '').trim()] && DPk[LEGACY[String(d.on).trim()]]);
  const stale = eq.dirichlet.filter((d) => d.preset && DPk[d.preset] && DPk[d.preset][2] !== d.on);
  if (legacy.length || stale.length) setTimeout(() => edit(() => {
    legacy.forEach((d) => { const k = LEGACY[String(d.on).trim()]; if (!DPk[k] || DPk[k][2] === d.on) return; const was = d.preset;
      d.preset = k; d.on = DPk[k][2];
      if (!was) S.push('Dirichlet condition ' + (eq.dirichlet.indexOf(d) + 1) + ' was the unit-square template; it is now "' + DPk[k][1] + '" of this domain.', 'color: #1f5f8b'); });
    stale.forEach((d) => { if (DPk[d.preset]) d.on = DPk[d.preset][2]; });
  }), 0);
  if (eq.type === 'eigen' && sd.rom.reference !== 'zero') setTimeout(() => edit(() => { sd.rom.reference = 'zero'; }), 0);   // eigen: no centering (codegen.normalize)
  const secs = [];
  const tab = st.pfile;
  if (tab === 'domain') {
    const src = [F('Source', m, 'source', 'sel', { opts: [['constructor', 'scikit-fem constructor'], ['file', 'mesh file (meshio)'], ['script', 'Python mesh script']] }),
      F('Mesh class', m, 'class', 'sel', { opts: meshes, api: 'skfem.' + m.class })];
    if (m.source === 'file') src.push(F('File', m, 'file', 'text', { ph: 'mesh.msh' }), { label: 'Upload', isFile: true, cols: '128px minmax(0, 1fr)', on: (e) => S.upload(name, e.target.files[0]), v: '', opts: [], api: '' });
    else if (m.source === 'script') src.push(F('Script', m, 'script', 'area', { rows: 10, api: 'Python that sets mesh (numpy as np, scikit-fem classes)' }));
    else src.push(F('Constructor', m, 'constructor', 'sel', { opts: ctors }), F('Arguments', m, 'args', 'text', { mono: true, ph: m.constructor === 'init_tensor' ? 'np.linspace(0, 1, 21), np.linspace(0, 1, 21)' : '' }));
    src.push(F('Refinements', m, 'refine', 'num', { api: 'mesh.refined(n)' }), F('with_defaults()', m, 'with_defaults', 'check'));
    secs.push(sec('Mesh (scikit-fem)', 'domain.py: domain_() builds this mesh.', src));
    // Mesh repair: skrom.fom.mesh_repair.repair_mesh, applied after refinement and before the named boundaries
    const rp = m.repair, curved = /2$/.test(m.class || ''), simplex = /^Mesh(Tri|Tet|Line)/.test(m.class || '');
    const MS = (PB.stages || {}).mesh || {}, RB = MS.repair, QA = MS.quality || {};
    const g3 = (x) => (Number.isFinite(x) ? Number(x.toPrecision(3)).toString() : '—');
    const worst = (q) => (Number.isFinite(q.shape_min) ? q.shape_min : q.jac_min);
    const repNote = curved ? m.class + ' has curved geometry: repair is skipped for it.'
      : RB ? 'Last load_domain: ' + (RB.steps.join('; ') || 'nothing to do') + '. Poor elements ' + (RB.before.n_poor ?? '—') + ' → ' + (QA.n_poor ?? '—') +
        (Number.isFinite(worst(RB.before)) ? ', worst quality ' + g3(worst(RB.before)) + ' → ' + g3(worst(QA)) : '') + ', flat or folded ' + (RB.before.n_degenerate ?? '—') + ' → ' + (QA.n_degenerate ?? '—') + '.'
        : 'scikit-fem clean-up after refinement; named boundaries and subdomains are kept. Press load_domain to see the quality before and after.';
    secs.push(sec('Mesh repair', repNote, [
      F('Merge duplicate nodes', rp, 'merge_duplicates', 'check', { api: 'mesh.remove_duplicate_nodes(), remove_unused_nodes(): joins glued or imported pieces' }),
      F('Remove flat elements', rp, 'remove_flat', 'check', { api: 'mesh.remove_elements(): zero-area elements, e.g. collapsed by merging' }),
      F('Smoothing passes', rp, 'smooth', 'num', { api: 'mesh.smoothed(): Laplacian, boundary nodes fixed; stops before folding an element', ph: '0' })]
      .concat(simplex ? [F('Fix orientation', rp, 'orient', 'check', { api: 'mesh.oriented(): positive Jacobian on every element' })] : [])));
    secs.push(sec('Element and basis', '', [F('Element', el, 'name', 'sel', { opts: elements, api: 'elements scikit-fem accepts on ' + m.class }), F('Arguments', el, 'args', 'text', { ph: (SKFEM.compat && SKFEM.compat.element_args || {})[el.name] ? 'order, e.g. 2' : '' }),
      F('Vector field', el, 'vector', 'check', { api: 'ElementVector(...)' }), F('Quadrature order', el, 'intorder', 'num', { ph: 'default' })]));
    secs.push(sec('Boundaries', 'Facet selections, expression in facet midpoints x; empty = tag from the mesh file.',
      sd.boundaries.flatMap((b, i) => [F('name', b, 'name', 'text'), F('expression', b, 'expr', 'text', { mono: true, ph: 'np.isclose(x[0], 0)' }), B('', 'Remove ' + b.name, () => edit(() => sd.boundaries.splice(i, 1)))]),
      [{ name: '+ boundary', go: () => edit(() => sd.boundaries.push({ name: 'b' + (sd.boundaries.length + 1), expr: 'np.isclose(x[0], 0)' })) }]));
    secs.push(sec('Domains', 'Element sets for region-wise terms; in nonlinear integrands use inside(\'name\').',
      sd.domains.flatMap((d, i) => [F('name', d, 'name', 'text'), F('rule', d, 'rule', 'sel', { opts: [['all_nodes', 'all nodes satisfy'], ['centroid', 'centroid satisfies'], ['tag', 'mesh tag'], ['complement', 'complement of']] }),
        F('expression', d, 'expr', 'text', { mono: true, ph: 'x[0] < 0.5' }), B('', 'Remove ' + d.name, () => edit(() => sd.domains.splice(i, 1)))]),
      [{ name: '+ domain', go: () => edit(() => sd.domains.push({ name: 'region_' + (sd.domains.length + 1), rule: 'all_nodes', expr: 'x[0] < 0.5' })) }]));
    const counts = PB.dirichlet_counts || [];
    const where = m.source === 'constructor' ? m.class + '.' + m.constructor + '()' : m.source === 'file' ? 'the mesh file' : 'the mesh script';
    secs.push(sec('Dirichlet conditions', 'Pick a side of ' + where + ', a named boundary, or "your own": a lambda x: ... over boundary facet midpoints, or a mesh tag. The value may use x (dof locations) and parameters.',
      eq.dirichlet.flatMap((d, i) => {
        const pk = { k: dKey(d) };
        const opts = DP.map((p) => [p[0], p[1]]).concat(bnames.map((b) => ['name:' + b, 'boundary: ' + b])).concat([['custom', 'your own (lambda or mesh tag)']]);
        const rows = [F('fixed on', pk, 'k', 'sel', { after: (v) => {
          if (v === 'custom') { d.preset = 'custom'; return; }
          if (v.indexOf('name:') === 0) { d.on = v.slice(5); delete d.preset; return; }
          d.preset = v; d.on = DPk[v][2]; }, opts, api: counts[i] !== undefined ? counts[i] + ' dofs fixed' + (counts[i] === 0 ? ': nothing on this mesh matches' : '') : '' })];
        rows.push(pk.k === 'custom' ? F('on', d, 'on', 'text', { mono: true, ph: 'lambda x: np.isclose(x[0], 0)' })
          : Object.assign(F('selects', d, 'on', 'text', { mono: true }), { isText: false, isSel: false, isRO: true, v: (d.on === 'whole boundary' ? 'basis.get_dofs(): every boundary facet' : 'boundary facets where ' + String(d.on || '').replace(/^lambda x:\s*/, '')) + (counts[i] !== undefined ? '   (' + counts[i] + ' dofs)' : '') }));
        return rows.concat([F('components', d, 'components', 'text', { ph: 'all' }), F('value', d, 'value', 'text', { mono: true }),
          B('', 'Remove', () => edit(() => eq.dirichlet.splice(i, 1)))]);
      }),
      [{ name: '+ Dirichlet', go: () => edit(() => { const p = DP[DP.length > 1 ? 1 : 0]; eq.dirichlet.push({ on: p[2], preset: p[0], value: '0.0', components: 'all' }); }) }]));
  } else if (tab === 'params') {
    secs.push(sec('Parameters', 'params.py: training samples first, then the same number of test samples.',
      sd.parameters.flatMap((p, i) => [F('name', p, 'name', 'text'), F('low', p, 'low', 'num'), F('high', p, 'high', 'num'), B('', 'Remove ' + p.name, () => edit(() => sd.parameters.splice(i, 1)))]),
      [{ name: '+ parameter', go: () => edit(() => sd.parameters.push({ name: 'p' + (sd.parameters.length + 1), low: 0, high: 1 })) }]));
    const smp = sd.sampling;
    const SMPN = { generate_sobol: 'Sobol', generate_lhs: 'Latin hypercube', generate_gaussian_samples: 'Gaussian', python: 'Python (my_sampler)' };
    const nr = sd.run.n_runs || 2 * (sd.run.n_snapshots || 16), listed = smp.use_points && (smp.points || []).length && smp.strategy !== 'greedy';
    const pc = (f) => Math.round(100 * f) + '%';
    secs.push(sec('Sampling', 'Set in Snapshots > 1 Parameter samples: ' + (listed ? smp.points.length + ' listed points, Train / Test per row'
      : (smp.strategy === 'greedy' ? 'greedy over a pool drawn with ' : '') + (SMPN[smp.sampler] || smp.sampler)
      + ', ' + nr + ' runs: ' + pc(Number(smp.train_share) || 0.8) + ' training, the rest test, each set drawn on its own (seeds ' + (smp.train_seed || 0) + ' / ' + (smp.test_seed === undefined ? 1 : smp.test_seed) + ')')
      + '. params.py is written from those settings.',
      smp.sampler === 'python' ? [F('my_sampler', smp, 'python', 'area', { rows: 6, api: 'def my_sampler(param_ranges, n, seed=0) -> array (n, n_params)' })] : [],
      [{ name: 'Open Snapshots', go: () => set({ stage: 1 }) }]));
  } else if (tab === 'properties') {
    secs.push(sec('Definitions', 'properties.py: your own Python. Constants and functions defined here can be used in coefficients, in expressions and in Python-function terms, e.g. def kappa(x): return 1.0 + x[0] ** 2, then the expression kappa(x) * dot(grad(u), grad(v)). numpy (np) and skfem.helpers are imported.', [F('Python', sd, 'definitions', 'area', { rows: 14, mono: true })]));
  } else if (tab === 'forms') {
    secs.push(sec('Equation', '', [F('Type', eq, 'type', 'sel', { after: (v) => { if (v === 'eigen') sd.rom.reference = 'zero'; }, opts: [['linear', 'stationary, linear (affine)'], ['eigen', 'eigenproblem K φ = λ M φ'], ['transient', 'time dependent, first order'], ['dynamic', 'time dependent, second order'], ['nonlinear', 'stationary, nonlinear (Newton)'], ['nonlinear_transient', 'time dependent, nonlinear (Newton per step)'], ['nonlinear_dynamic', 'second order, nonlinear (generalized-alpha, Newton per step)']] })]));
    if (eq.type === 'nonlinear' || eq.type === 'nonlinear_transient' || eq.type === 'nonlinear_dynamic') {
      // several unknowns (element fields): one initial expression per field
      const FL = (sd.element || {}).fields || [];
      const perField = (key, label) => {
        if (!FL.length) return [F(label, eq, key, 'text', { mono: true, ph: '0.0' })];
        if (!eq[key] || typeof eq[key] !== 'object') { const v = eq[key] || '0.0'; eq[key] = Object.fromEntries(FL.map((f) => [f, v])); }
        return FL.map((f) => F(label + ': ' + f, eq[key], f, 'text', { mono: true, ph: '0.0' }));
      };
      const DYN = eq.type === 'nonlinear_dynamic';
      if (DYN) {
        eq.time = eq.time || { t_end: 1, n_steps: 100, rho_inf: 1 }; eq.damping = eq.damping || {};
        secs.push(sec('Time', 'skrom generalized_alpha_nonlinear: M u\'\' + C u\' + r(u, t) = 0, Newton at every step. rho_inf = 1 is the trapezoidal rule; below 1 it damps the highest frequencies. The residual may use t.',
          [F('End time', eq.time, 't_end', 'num'), F('dt (optional)', eq.time, 'dt', 'num'), F('Steps', eq.time, 'n_steps', 'num'), F('rho_inf', eq.time, 'rho_inf', 'num', { ph: '1.0' }),
            F('Rayleigh mass a (C = a M + b K)', eq.damping, 'mass', 'num', { ph: '0' }), F('Rayleigh stiffness b (K at u0)', eq.damping, 'stiffness', 'num', { ph: '0' })]
            .concat(perField('initial', 'Initial displacement'), perField('initial_velocity', 'Initial velocity'))));
      }
      if (eq.type === 'nonlinear_transient') { eq.time = eq.time || { t_end: 1, n_steps: 50 }; secs.push(sec('Time', 'The forms can use uprev, dt, theta and the weighted step time t.', [F('End time', eq.time, 't_end', 'num'), F('dt (optional)', eq.time, 'dt', 'num'), F('Steps', eq.time, 'n_steps', 'num'), F('Theta (default 1)', eq.time, 'theta', 'num'), F('Initial value', eq, 'initial', 'text', { mono: true })])); }
      const names = FL.length ? 'States ' + FL.join(', ') + ', increments ' + FL.map((f) => 'd' + f).join(', ') + ', tests ' + (((sd.element || {}).tests) || FL.map((f) => f + '_t')).join(', ') : 'State u, trial du, test v';
      secs.push(sec(DYN ? 'Static residual, tangent and mass' : 'Residual and Jacobian', (DYN ? 'r(u) = internal minus external force; the integrator adds the inertia M u\'\'. ' : '') + names + '; x, parameters, Definitions, skfem.helpers, inside(\'domain\'). A nonlinear part, when given, is all that ECSW / ECM sample; the rest of R is projected once.', [
        F('Residual R(u; v)', eq, 'residual', 'area', { rows: 4, mono: true, api: 'expression, or a body ending in return' }), F('Jacobian (du, v)', eq, 'jacobian', 'area', { rows: 4, mono: true, api: 'expression, or a body ending in return' })].concat((eq.energy || '').trim() ? [] : [
        F('Nonlinear part of R (optional)', eq, 'nonlinear_residual', 'area', { rows: 2, mono: true, api: 'ECSW / ECM sample only this part; the rest of R must be linear in u and uprev, with coefficients that do not depend on the parameters or t, and is projected once. Leave empty to sample all of R' }),
        F('Its Jacobian', eq, 'nonlinear_jacobian', 'area', { rows: 2, mono: true, api: 'Jacobian of the nonlinear part, in du' })]).concat(eq.type === 'nonlinear' ? [F('DEIM term (optional)', eq, 'deim_form', 'area', { rows: 2, api: 'needed for DEIM' }),
        F('Initial guess', eq, 'initial_guess', 'text', { mono: true, ph: '0.0' })] : []).concat(DYN ? [F('Mass form M (increments, tests)', eq, 'mass', 'area', { rows: 2, mono: true, api: 'bilinear: e.g. rho * du * v, or one term per field' }),
          F('Load f(t) (optional)', eq, 'load', 'area', { rows: 2, mono: true, api: 'linear form in the tests; may use t, x and the parameters. Kept apart from r so energy closure gets the work input' })] : [])));
      if (DYN) {
        secs.push(sec('Boundary integrals', 'Not available for nonlinear dynamics yet: write loads into the residual (inside() selects a region).', []));
      } else if (!(eq.energy || '').trim() || (eq.boundary_terms || []).length) {
        const facets = eq.boundary_terms || [];
        secs.push(sec('Boundary integrals', 'Integrate over the whole exterior or select a named boundary.', [], [{ name: '+ Boundary integral', go: () => edit(() => {
          eq.boundary_terms = eq.boundary_terms || [];
          eq.boundary_terms.push({ boundary: 'whole boundary', residual: '0.0 * v' });
        }) }, { name: 'Define a named boundary', go: () => set({ pfile: 'domain' }) }]));
        facets.forEach((term, i) => secs.push(sec('Boundary integral ' + (i + 1), '', [
          F('Boundary', term, 'boundary', 'sel', { opts: boundaryChoices }),
          F('Residual', term, 'residual', 'area', { rows: 3, mono: true }),
          F('Jacobian (blank for state-independent loads)', term, 'jacobian', 'area', { rows: 3, mono: true })
        ], [{ name: 'Remove integral', go: () => edit(() => facets.splice(i, 1)) }])));
      } else {
        secs.push(sec('Boundary integrals', 'For nonlinear boundary integrals, define the equation with residual and Jacobian forms.', []));
      }
    } else {
      const roles = eq.type === 'linear' ? [['stiffness', 'operator']] : eq.type === 'eigen' ? [['stiffness', 'stiffness K'], ['mass', 'mass M']] : eq.type === 'transient' ? [['stiffness', 'stiffness K'], ['mass', 'mass M']] : [['stiffness', 'stiffness K'], ['mass', 'mass M'], ['damping', 'damping C']];
      const formFile = (t) => PB.files[t.form === 'bilinear' ? 'bilinear_forms.py' : 'linear_forms.py'];
      // affine or not, per term: the server runs the generator's own test (follows properties.py functions)
      const tKey = JSON.stringify([eq.terms, sd.definitions || '', sd.parameters.map((p) => p.name)]);
      S.termInfo = S.termInfo || {};
      const TI = S.termInfo[name];
      if ((!TI || TI.key !== tKey) && S.termBusy !== tKey) {
        S.termBusy = tKey;
        fetch('/api/study/' + name + '/terms', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(sd) })
          .then((r) => r.json()).then((j) => { S.termInfo[name] = { key: tKey, by: Object.fromEntries((j.terms || []).map((x) => [x.id, x])), error: j.error }; })
          .catch((e) => { S.termInfo[name] = { key: tKey, by: {}, error: e.message }; })
          .finally(() => { S.termBusy = null; S.redraw(); });
      }
      const romMark = (t) => {
        const x = TI && TI.key === tKey ? TI.by[t.id] : null;
        const v = !x ? (TI && TI.error ? 'not checked: ' + (TI.error === 'unknown endpoint' ? 'restart the studio' : TI.error) : 'checking...')
          : x.affine ? '✓ affine: assembled and projected once' + (x.coef_params.length ? '; θ(' + x.coef_params.join(', ') + ') is applied online' : '') + '. Fast online.'
          : '⚠ not affine: the form reads ' + x.form_params.concat(x.form_t ? ['t'] : []).join(', ') + ', so it is reassembled on the full mesh at every ROM solve' + (x.form_t ? ' (every time step)' : '') + (x.form_params.length ? '. Move ' + x.form_params.join(', ') + ' into the coefficient if you can (split into terms), or use hyper-reduction.' : '') + (x.form_t ? (t.form === 'bilinear' ? ' t is not allowed in an operator term (assembled at t = 0).' : '') : '');
        return Object.assign(F('ROM', t, 'id', 'text'), { isText: false, isRO: true, v });
      };
      // Python mode starts from the function the expression generated, so nothing changes until you edit it
      const toPython = (t) => { if (!(t.python || '').trim()) t.python = window.formChunk(formFile(t), t.id) || (t.form === 'bilinear' ? '@BilinearForm\ndef ' + t.id + '(u, v, w):\n    return dot(grad(u), grad(v))' : '@LinearForm\ndef ' + t.id + '(v, w):\n    return 1.0 * v'); };
      const addBoundaryTerm = (form) => edit(() => {
        let i = 1;
        const prefix = form === 'bilinear' ? 'boundary_operator_' : 'boundary_load_';
        while (eq.terms.some((term) => term.id === prefix + i)) i++;
        eq.terms.push({ id: prefix + i, form, integrand: form === 'bilinear' ? 'u * v' : '1.0 * v',
          on: 'boundary:whole boundary', coef: '1.0', role: 'stiffness' });
      });
      secs.push(sec('Boundary integrals', 'Add a boundary term, then choose its integration region in “over”.', [], [
        { name: '+ Boundary load', go: () => addBoundaryTerm('linear') },
        { name: '+ Boundary operator', go: () => addBoundaryTerm('bilinear') },
        { name: 'Define a named boundary', go: () => set({ pfile: 'domain' }) }
      ]));
      secs.push(sec('Weak-form terms', 'Σ θᵢ(μ) aᵢ(u, v) = Σ φⱼ(μ, t) lⱼ(v). Write each term one of two ways. Expression: type one expression in the box (u, v, x, t, the parameters, skfem.helpers and your properties.py functions are in scope); the code pane shows the scikit-fem form it becomes. Python: for anything an expression cannot say, write the whole @BilinearForm / @LinearForm function yourself in the code pane; the studio keeps it as written. Terms that use no parameter and not t are assembled once and pre-projected.',
        eq.terms.flatMap((t, i) => {
          const py = t.mode === 'python';
          return [F('name', t, 'id', 'text'), F('form', t, 'form', 'sel', { opts: [['bilinear', 'BilinearForm (u, v)'], ['linear', 'LinearForm (v)']] })]
            .concat(t.form === 'bilinear' && eq.type !== 'linear' ? [F('role', t, 'role', 'sel', { opts: roles })] : [])
            .concat([F('write as', t, 'mode', 'sel', { opts: [['expression', 'Expression'], ['python', 'Python function']], after: (v) => { if (v === 'python') toPython(t); } })])
            .concat(py ? [B('Python', 'Edit ' + t.id + ' in the code pane', () => set({ tab: 'code' }))]
              : [F('integrand', t, 'integrand', 'text', { mono: true, api: t.form === 'bilinear' ? 'def ' + t.id + '(u, v, w): return <expression>' : 'def ' + t.id + '(v, w): return <expression>' })])
            .concat([F('over', t, 'on', 'sel', { opts: onOpts }), F('coefficient', t, 'coef', 'text', { mono: true, api: 'θ(μ' + ((eq.type === 'transient' || eq.type === 'dynamic') && t.form === 'linear' ? ', t' : '') + ')' }),
              romMark(t), B('', 'Remove ' + t.id, () => edit(() => eq.terms.splice(i, 1)))]);
        }),
        [{ name: 'Open properties.py (your own functions)', go: () => set({ pfile: 'properties' }) }].concat(PRESETS.map((p) => ({ name: '+ ' + p[0], go: () => edit(() => eq.terms.push({ id: (p[1] === 'bilinear' ? 'a' : 'l') + (eq.terms.length + 1), form: p[1], integrand: p[2], on: 'all', coef: '1.0', role: 'stiffness' })) })))));
      if (eq.type === 'transient' || eq.type === 'dynamic') {
        eq.time = eq.time || { t_end: 1, n_steps: 50 };
        secs.push(sec('Time', '', [F('End time', eq.time, 't_end', 'num'), F('Steps', eq.time, 'n_steps', 'num'), F('Initial value', eq, 'initial', 'text', { mono: true, ph: '0.0' })]
          .concat(eq.type === 'transient' ? [F('theta (1 = backward Euler)', eq.time, 'theta', 'num')] : [F('Newmark beta', eq.time, 'beta', 'num'), F('Newmark gamma', eq.time, 'gamma', 'num'),
            F('Rayleigh mass', eq.time, 'rayleigh_mass', 'num'), F('Rayleigh stiffness', eq.time, 'rayleigh_stiffness', 'num')])));
      }
    }
  } else if (tab === 'solver') {
    if (eq.type === 'nonlinear_dynamic') {
      eq.newton = eq.newton || {};
      secs.push(sec('Newton at every time step', 'skrom generalized_alpha_nonlinear: the full model, the Galerkin ROM and ECSW / ECM use the same integrator',
        [F('rtol (residual / its largest part)', eq.newton, 'rtol', 'num', { ph: '1e-8' }), F('maxit', eq.newton, 'maxit', 'num', { ph: '20' }),
          F('Full-order linear solve', eq.newton, 'linear_backend', 'sel', { opts: [['', 'direct (SciPy spsolve)'], ['petsc', 'PETSc (petsc4py KSP)']] })]
          .concat(eq.newton.linear_backend === 'petsc' ? [F('Krylov method', eq.newton, 'linear_method', 'sel', { opts: [['', 'gmres (default)'], ['cg', 'cg (symmetric tangent)'], ['preonly', 'preonly (PC = lu)']] }),
            F('Preconditioner', eq.newton, 'petsc_pc', 'sel', { opts: [['', 'ilu (default)'], ['gamg', 'gamg'], ['hypre', 'hypre'], ['lu', 'lu']] }), F('Linear rtol', eq.newton, 'linear_rtol', 'num', { ph: '1e-10' })] : [])));
    } else if (eq.type === 'nonlinear' || eq.type === 'nonlinear_transient') {
      eq.newton = eq.newton || {}; sd.rom.newton = sd.rom.newton || {};
      const NT = eq.type === 'nonlinear_transient', CONT = !NT && !!eq.continuation;
      secs.push(sec('Full-order Newton', NT ? 'Newton at every time step (problem_def.py)' : CONT ? 'skrom solve_newton_continuation (equation.continuation overrides these)' : 'skrom solve_fom_newton', [F('tol', eq.newton, 'tol', 'num'), F('maxit', eq.newton, 'maxit', 'num')].concat(NT || CONT ? [] : [F('alpha', eq.newton, 'alpha', 'num')])
        .concat(eq.newton.ksp_type ? [F('ksp_type (legacy, overrides Krylov method)', eq.newton, 'ksp_type', 'text', { ph: 'gmres' })] : [])));
      // the linear solve inside every Newton step: skrom solve_fom_newton(linear_backend, linear_method, petsc_pc, linear_rtol)
      const backend = CONT && Object.hasOwn(eq.continuation, 'linear_backend') ? eq.continuation : eq.newton;
      const nb = backend.linear_backend || '';
      secs.push(sec('Newton linear solver', 'skrom solve_fom_newton: linear_backend, linear_method, petsc_pc, linear_rtol',
        [petscBackend(backend, 'linear_backend', NT ? 'scipy' : 'auto'),
          F('Backend', backend, 'linear_backend', 'sel', { opts: NT ? [['', 'auto (direct below 5000 dofs, else SciPy Krylov + pyamg)'], ['petsc', 'PETSc (petsc4py KSP)'], ['scipy', 'SciPy (same as auto)']] : [['', 'auto (PETSc if installed, else SciPy)'], ['petsc', 'PETSc (petsc4py KSP)'], ['scipy', 'SciPy']] }),
          F('Krylov method', eq.newton, 'linear_method', 'sel', { opts: [['', 'gmres (default)'], ['gmres', 'gmres'], ['cg', 'cg (symmetric tangent only)'], ['bicgstab', 'bicgstab'], ['preonly', 'preonly (direct, with PC = lu)']] })]
          .concat(nb !== 'scipy' ? [F('Preconditioner (PETSc)', eq.newton, 'petsc_pc', 'sel', { opts: [['', 'ilu (default)'], ['ilu', 'ilu'], ['gamg', 'gamg (algebraic multigrid)'], ['hypre', 'hypre (BoomerAMG)'], ['jacobi', 'jacobi'], ['lu', 'lu (direct)']] })] : [])
          .concat([F('Linear rtol', eq.newton, 'linear_rtol', 'num', { ph: '1e-8' })])));
      if (!NT) secs.push(sec('Reduced Newton', 'skrom solve_rom_newton', [petscBackend(sd.rom.newton, 'linear_backend'),
        F('Linear backend', sd.rom.newton, 'linear_backend', 'sel', { opts: ['auto', 'petsc', 'scipy'] }),
        F('tol', sd.rom.newton, 'tol', 'num'), F('maxit', sd.rom.newton, 'maxit', 'num'), F('line search', sd.rom.newton, 'line_search', 'check'),
        F('start', sd.rom, 'start', 'sel', { opts: [['reference', 'reference state'], ['nearest', 'nearest training snapshot']] })]));
    } else {
      eq.solver = eq.solver || { linear: 'solve' };
      const fullPetsc = petsc(eq.solver.linear === 'petsc_solve_csr' ? 'active' : 'inactive',
        () => { eq.solver.linear = 'petsc_solve_csr'; eq.solver.method ||= 'gmres'; },
        () => { eq.solver.linear = 'solve'; });
      if (eq.type === 'linear') secs.push(sec('Full-order linear solver', 'condense(K, f, x, I=free_dofs), then:', [fullPetsc, F('Solver', eq.solver, 'linear', 'sel', { opts: [['solve', 'skfem.solve (direct)'], ['solver_iter_pcg', 'skfem.solver_iter_pcg (CG)'], ['solver_iter_krylov', 'skfem.solver_iter_krylov (GMRES)'], ['petsc_solve_csr', 'skrom petsc_solve_csr (PETSc KSP)']] })]
        .concat(eq.solver.linear === 'solver_iter_pcg' || eq.solver.linear === 'solver_iter_krylov' ? [F('Preconditioner', eq.solver, 'pc', 'sel', { opts: [['none', 'none'], ['build_pc_ilu', 'skfem build_pc_ilu'], ['build_pc_diag', 'skfem build_pc_diag'], ['build_pc_amgsa', 'skrom build_pc_amgsa (pyamg)']] }), F('rtol', eq.solver, 'rtol', 'num', { ph: '1e-8' })] : [])
        .concat(eq.solver.linear === 'petsc_solve_csr' ? [F('KSP', eq.solver, 'method', 'sel', { opts: ['cg', 'gmres', 'bicg', 'preonly'] }), F('PC', eq.solver, 'petsc_pc', 'sel', { opts: ['ilu', 'gamg', 'jacobi', 'lu', 'hypre'] }), F('rtol', eq.solver, 'rtol', 'num', { ph: '1e-8' })] : [])));
      sd.rom.linear = sd.rom.linear || {};
      const reduced = sd.rom.linear;
      const reducedPetsc = reduced.solver === 'solve_linear'
        ? petscBackend(reduced, 'backend')
        : petsc('inactive', () => {
          reduced.solver = 'solve_linear';
          reduced.backend = 'petsc';
          reduced.method ||= 'gmres';
        }, () => {});
      if (eq.type === 'linear') secs.push(sec('Reduced linear solver', '', [reducedPetsc, F('Solver', sd.rom.linear, 'solver', 'sel', { opts: [['numpy', 'numpy (dense LU)'], ['solve_linear', 'skrom solve_linear (Krylov, PETSc / SciPy)']] })]
        .concat(sd.rom.linear.solver === 'solve_linear' ? [F('Backend', sd.rom.linear, 'backend', 'sel', { opts: ['auto', 'petsc', 'scipy'] }), F('Method', sd.rom.linear, 'method', 'sel', { opts: ['cg', 'gmres'] })] : [])));
      if (eq.type === 'dynamic') { eq.time = eq.time || {}; secs.push(sec('Time integrator', 'skrom.utils.dynamics.integrators', [F('Scheme', eq.time, 'scheme', 'sel', { opts: [['newmark', 'newmark_with_damping'], ['wbz_alpha', 'wbz_alpha (WBZ-alpha)']] })].concat(eq.time.scheme === 'wbz_alpha' ? [F('alpha_m', eq.time, 'alpha_m', 'num')] : []))); }
      if (eq.type === 'eigen') { eq.eigen = eq.eigen || {}; secs.push(sec('Eigen solver', 'skrom.utils.dynamics.eigen.solve_eigen (shift-invert) / reduced_eigen', [F('Eigenpairs', eq.eigen, 'n_eig', 'num'), F('Mode followed', eq.eigen, 'mode', 'num', { ph: '0 = lowest' }), F('Normalize on field', eq.eigen, 'normalize_field', 'num')])); }
    }
    // POD settings (centering, algorithm, tolerance or number of modes, inner product): Basis panel
    secs.push(sec('Custom metrics (register_metric)', 'Functions name(u, u_rom) -> float, evaluated on the test set after every ROM / hyper-reduction run; numpy is np.', [F('Python', sd, 'metrics', 'area', { rows: 6 })]));
    secs.push(sec('Python hooks (skrom.workflow.hooks)', 'Define any of: after_mesh(mesh, basis, problem), after_snapshot(index, param, solution, seconds, problem), after_basis(V, singular_values, n_modes), after_hyperreduction(method, data), after_online(param, solution, seconds), after_results(metrics, rom). Output goes to Messages. derived_quantities(u, domain, mu) returns {name: scalar or array} computed from a solution vector (stress from displacement, flux, reaction, max temperature); Evaluate ROM applies it to the full model and the ROM on every test run and compares them, the online query applies it to the ROM, and the report plots it. Example: def derived_quantities(u, domain, mu): g = domain["basis"].interpolate(u).grad; return {"max |grad u|": np.sqrt((g ** 2).sum(0)).max()}', [F('Python', sd, 'hooks', 'area', { rows: 10 })]));
  } else if (tab === 'hyper') {
    sd.hyper = sd.hyper || {};
    secs.push(sec('Hyper-reduction settings', 'Per method: train = keyword arguments of skrom train_hyperreduction; also compress_rows, state_scales.',
      ['ecsw', 'ecm', 'deim', 'gnat'].map((k) => F(k.toUpperCase(), sd.hyper, k, 'jsonarea', { rows: 3 }))));
  }
  const probs = (S.problems[name] || []).map((m) => (m.level === 'error' ? '✖ ' : '⚠ ') + m.message);
  if (PB.stale) probs.push('⚠ ' + PB.stale);
  (PB.dirichlet_counts || []).forEach((c, i) => { if (c === 0 && eq.dirichlet[i]) probs.push('⚠ Dirichlet condition ' + (i + 1) + ' fixes no dofs on this mesh (' + eq.dirichlet[i].on + '). Pick a side of this domain under Dirichlet conditions.'); });
  const msg = [S.flags[name], PB.error ? 'Record: ' + PB.error : ''].concat(probs).filter(Boolean).join(String.fromCharCode(10));
  // the message box is always in the DOM (hidden when empty): dc.js patches by position, so a box that
  // appears mid-typing would shift every field row and rebind the focused input to its neighbour
  // a missing module (record or a failed stage): install it into the jobs' Python, or pick another environment
  const failMsgs = Object.keys(S.failed).filter((k) => k.indexOf(name + '/') === 0).map((k) => String(S.failed[k]));
  const modM = [String(PB.error || '')].concat(failMsgs).map((m) => m.match(/No module named '([\w.]+)'/)).find(Boolean);
  let fix = NOFIX;
  if (modM) {
    if (!S.py) S.loadPython();
    const P = S.py || { environments: [] }, mod = modM[1];
    fix = { pyFixStyle: 'display: flex', pyInstallTxt: 'Install ' + mod + (P.name ? ' into ' + P.name : ''),
      pyInstall: () => (S.running ? S.push('Busy: ' + S.running + ' is still running.', 'color: #b26a00') : S.install(name, mod)),
      pyOpts: (P.environments || []).map((e) => ({ id: e.path, label: e.name + (e.path === P.server ? ' (studio server)' : '') })),
      pySel: P.current || '', pyPick: (e) => S.choosePython(e.target.value, name),
      pyNote: P.current ? 'Runs use ' + P.current + (P.missing && P.missing.length ? '. Not importable there: ' + P.missing.join(', ') : '')
        + (P.broken && Object.keys(P.broken).length ? ' (installed but failing to load: ' + Object.keys(P.broken).map((m) => m + ': ' + P.broken[m]).join('; ') + ')' : '') : 'Finding the Python environments...' };
  }
  return Object.assign({ hasEd: true, edSecs: secs, edErr: msg, edErrStyle: msg ? 'display: block' : 'display: none' }, fix);
};
