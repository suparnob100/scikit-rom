/* scikit-rom studio: hover help and the Search & Help panel.

   Help text lives where each control is defined: workbench.js gives a control a `help` field, the
   template writes it as data-help, and ribbon commands also get data-hid (stage:group:name).
   workbench.js publishes the commands of the current study in window.STUDIO_HELP_INDEX.

   Hover help: pointing at (or tabbing to) a control shows a "?" badge just outside its top-right
   corner. Point at or click the "?" for the note: the control's live tooltip first (for example why
   it is disabled), then what it does.

   STUDIO_HELP.open(query?)  opens the docked Search & Help panel (also F1, or Ctrl+K outside text fields).
   STUDIO_HELP.badges(on?)   gets or sets whether "?" badges are shown (kept per browser).
*/
window.STUDIO_HELP = (function () {
  const DOCS = 'https://suparnob100.github.io/scikit-rom/';
  const TOPICS = [
    ['Workflow', 'Geometry and physics → Snapshots → Basis → Hyper-reduction (optional) → Online query → Results. A green number means the stage is done.'],
    ['Full model (FOM)', 'The finite-element model (scikit-fem). Accurate but slow; it gives the snapshots and the reference for errors.'],
    ['Reduced model (ROM)', 'Galerkin projection of the full model onto a few POD modes.'],
    ['Parameters μ', 'The inputs that change between runs, defined in params.py.'],
    ['Snapshot', 'A full-model solution at one parameter point: the training data of the ROM.'],
    ['POD basis', 'The leading left singular vectors of the snapshot matrix.'],
    ['Greedy sampling', 'Pick training points one at a time where the residual-based error estimate is worst (skrom.workflow.residual_greedy).'],
    ['Hyper-reduction', 'Assemble the reduced system on a few elements or points, so the ROM cost no longer grows with the mesh.'],
    ['Train / validation / test', 'Training runs build the basis, validation runs drive the learning curve, test runs measure the final error.'],
    ['Hooks', 'after_* functions in problem_def.py that scikit-rom calls at fixed points of a run.'],
    ['Shortcuts', 'F1, or Ctrl+K outside a text field: Search & Help. Esc: close it. Tab to a control to see its help.'],
  ];
  const LINKS = [['Studio guide', 'studio/index.html'], ['Concepts', 'concepts/index.html'], ['Tutorials', 'tutorials/index.html'],
    ['API reference', 'reference/index.html'], ['Glossary', 'appendix/glossary.html']];

  const css = `
  .skh-badge { position: fixed; z-index: 2000; width: 16px; height: 16px; border-radius: 50%; background: #1f5f8b; color: #fff; font: 700 11px/16px 'Segoe UI', sans-serif; text-align: center; cursor: help; box-shadow: 0 1px 3px rgba(0,0,0,.3); display: none; user-select: none }
  .skh-tip { position: fixed; z-index: 2001; max-width: 320px; background: #1f2328; color: #fff; border-radius: 6px; padding: 8px 10px; font: 12.5px/1.45 'Segoe UI', sans-serif; box-shadow: 0 6px 20px rgba(0,0,0,.25); display: none }
  .skh-tip b { display: block; margin-bottom: 2px } .skh-tip .now { color: #ffd77a; margin-bottom: 4px }
  .skh-panel { position: fixed; top: 0; right: 0; bottom: 0; width: min(380px, 100vw); z-index: 1500; background: #fff; border-left: 1px solid #d9dee4; box-shadow: -6px 0 24px rgba(0,0,0,.12); display: flex; flex-direction: column; font: 14px/1.45 'Segoe UI', system-ui, sans-serif; color: #1f2328 }
  .skh-head { display: flex; justify-content: space-between; align-items: center; padding: 14px 16px 0 }
  .skh-head h2 { font-size: 17px; margin: 0 }
  .skh-x { border: 0; background: none; font-size: 20px; cursor: pointer; color: #5f6872 }
  .skh-q { margin: 10px 16px 4px; padding: 8px 10px; border: 1px solid #b9c1ca; border-radius: 6px; font: inherit }
  .skh-q:focus { outline: 2px solid #cfe0ee; border-color: #1f5f8b }
  .skh-body { flex: 1; overflow: auto; padding: 0 16px 12px }
  .skh-body h3 { font-size: 11.5px; text-transform: uppercase; letter-spacing: .04em; color: #5f6872; margin: 14px 0 4px }
  .skh-res { display: block; width: 100%; text-align: left; border: 1px solid #e3e7eb; background: #fff; border-radius: 6px; padding: 6px 9px; margin: 4px 0; font: inherit; color: inherit; cursor: pointer }
  .skh-res:hover, .skh-res:focus { border-color: #1f5f8b; background: #f5f9fc; outline: none }
  .skh-res b { font-weight: 600 } .skh-res span { display: block; color: #5f6872; font-size: 12.5px } .skh-res em { font-style: normal; font-size: 11.5px; color: #1f5f8b; float: right; margin-left: 6px }
  .skh-topic { margin: 6px 0; font-size: 13px } .skh-topic b { margin-right: 4px }
  .skh-links { display: flex; flex-wrap: wrap; gap: 6px } .skh-links a { border: 1px solid #b9c1ca; border-radius: 6px; padding: 3px 9px; text-decoration: none; font-size: 12.5px }
  .skh-note { color: #9a6700; font-size: 12.5px; min-height: 0; padding: 0 16px }
  .skh-opt { display: flex; align-items: center; gap: 6px; font-size: 12.5px; color: #5f6872; padding: 10px 16px; border-top: 1px solid #eef1f4 }
  @keyframes skh-flash { 0%, 100% { box-shadow: 0 0 0 0 rgba(31,95,139,0) } 50% { box-shadow: 0 0 0 4px rgba(31,95,139,.6) } }
  .skh-flash { position: fixed; z-index: 1400; pointer-events: none; border-radius: 6px; animation: skh-flash .6s ease-in-out 3 }`;

  const KEY = 'skrom.studio.helpBadges';
  let badgesOn = true;
  try { badgesOn = localStorage.getItem(KEY) !== 'off'; } catch (e) {}

  const norm = (s) => String(s || '').replace(/\s+/g, ' ').trim().toLowerCase();
  const clean = (s) => String(s || '').replace(/\s+/g, ' ').trim();
  const labelOf = (el) => {
    if (el.tagName === 'SELECT' || el.tagName === 'INPUT' || el.tagName === 'TEXTAREA') {
      const l = el.id && document.querySelector('label[for="' + el.id + '"]');
      if (l) return clean(l.textContent);
      const row = el.closest('div[title]'); const rl = row && row.querySelector('label');
      return clean((rl && rl.textContent) || el.getAttribute('aria-label') || '');
    }
    return clean(el.getAttribute('aria-label') || el.textContent);
  };
  const tipOf = (el) => clean(el.getAttribute('data-skh-title') || el.getAttribute('title'));
  // [heading, live note, what it does]; the live tooltip goes first because it is state-specific
  const helpFor = (el) => {
    const label = labelOf(el), help = clean(el.getAttribute('data-help'));
    let live = tipOf(el);
    if (!live && el.tagName !== 'BUTTON') { const row = el.closest('[title]'); if (row && row !== el) live = clean(row.getAttribute('title')); }
    if (norm(live) === norm(label) || norm(live) === norm(help)) live = '';
    if (!live && !help) return null;
    return [label.length > 60 ? label.slice(0, 57) + '…' : label, live, help];
  };

  // ---- hover badge ---------------------------------------------------------------------
  let badge, tip, target = null, hideT = 0;
  // place a fixed element at viewport point (x, y); corrects for the page zoom (UI_SCALE)
  const zoom = () => parseFloat(document.documentElement.style.zoom) || 1;
  const place = (node, x, y) => {
    node.style.left = x + 'px'; node.style.top = y + 'px';
    const r = node.getBoundingClientRect();
    if (Math.abs(r.left - x) > 2 || Math.abs(r.top - y) > 2) { const z = zoom(); node.style.left = (x / z) + 'px'; node.style.top = (y / z) + 'px'; }
  };
  const restoreTitle = (el) => { if (el && el.hasAttribute('data-skh-title')) { if (!el.hasAttribute('title')) el.setAttribute('title', el.getAttribute('data-skh-title')); el.removeAttribute('data-skh-title'); } };
  const hide = () => { badge.style.display = 'none'; tip.style.display = 'none'; restoreTitle(target); target = null; };
  const showTip = () => {
    if (!target || !document.contains(target)) return hide();
    const h = helpFor(target); if (!h) return hide();
    tip.textContent = '';
    const add = (tag, cls, txt) => { const n = document.createElement(tag); if (cls) n.className = cls; n.textContent = txt; tip.appendChild(n); };
    add('b', '', h[0] || 'Help');
    if (h[1]) add('div', 'now', h[1]);
    if (h[2]) add('div', '', h[2]);
    tip.style.display = 'block';
    const b = badge.getBoundingClientRect(), t = tip.getBoundingClientRect(), vw = window.innerWidth, vh = window.innerHeight;
    let x = Math.min(b.right + 4, vw - t.width - 8), y = b.bottom + 4;
    if (y + t.height > vh - 8) y = Math.max(8, b.top - t.height - 4);
    place(tip, Math.max(8, x), y);
  };
  const SEL = 'button, select, [role="tab"], input, textarea';
  const attach = (el, withTip) => {
    if (el === target) { if (withTip) showTip(); return; }
    if (target) hide();
    if (!helpFor(el)) return;
    target = el;
    if (el.hasAttribute('title')) { el.setAttribute('data-skh-title', el.getAttribute('title')); el.removeAttribute('title'); }
    const r = el.getBoundingClientRect();
    badge.style.display = 'block';
    // just outside the top-right corner, so the badge never covers the control itself
    place(badge, Math.min(window.innerWidth - 18, r.right - 2), Math.max(2, r.top - 13));
    if (withTip) showTip();
  };
  const eligible = (el) => el && !el.closest('.skh-panel, .sp-dlg') && document.getElementById('app').contains(el);
  const onOver = (e) => {
    if (!badgesOn) return;
    if (e.target === badge || tip.contains(e.target)) { clearTimeout(hideT); return; }
    const el = e.target.closest && e.target.closest(SEL);
    if (!eligible(el)) return;
    clearTimeout(hideT);
    attach(el, false);
  };
  const onOut = (e) => {
    if (!target) return;
    const to = e.relatedTarget;
    if (to && (to === badge || tip.contains(to) || target.contains(to))) return;
    clearTimeout(hideT); hideT = setTimeout(hide, 250);
  };
  const onFocus = (e) => {
    if (!badgesOn || !e.target.matches || !e.target.matches(':focus-visible')) return;
    const el = e.target.closest(SEL); if (eligible(el)) attach(el, true);
  };

  // ---- Search & Help panel (docked, the workbench stays usable) ------------------------
  let panel = null;
  const stageButtons = () => [...document.querySelectorAll('nav[aria-label="Stages"] button')];
  const goStage = (i) => { const b = stageButtons()[i]; if (b) b.click(); };
  // a ring drawn over the control: a class on the control itself is lost when the workbench re-renders
  const flash = (target) => {
    target.scrollIntoView({ block: 'nearest' });
    const ring = el('div', 'skh-flash'), r = target.getBoundingClientRect();
    document.body.appendChild(ring);
    ring.style.width = r.width + 'px'; ring.style.height = r.height + 'px';
    place(ring, r.left, r.top);
    if (ring.style.left !== r.left + 'px') { const z = zoom(); ring.style.width = r.width / z + 'px'; ring.style.height = r.height / z + 'px'; }
    setTimeout(() => ring.remove(), 2000);
  };
  // the element may appear only after the stage re-renders: retry for about a second
  const flashWhenShown = (find, onMissing) => {
    let n = 0;
    const tryIt = () => { const el = find(); if (el) return flash(el); if (++n < 20) setTimeout(tryIt, 50); else onMissing(); };
    tryIt();
  };
  const index = () => {
    const out = [];
    stageButtons().forEach((b, i) => out.push({ kind: 'Stage', name: clean(b.textContent).replace(/^[\dfx-]+/, ''), text: b.getAttribute('data-help') || '', stage: i }));
    const cmds = (window.STUDIO_HELP_INDEX && window.STUDIO_HELP_INDEX.commands) || [];
    const stageName = (i) => (out[i] ? out[i].name : '');
    cmds.forEach((c) => out.push({ kind: 'Command', name: c.name, text: c.help, where: stageName(c.stage) + ' › ' + c.group, stage: c.stage, hid: c.hid }));
    // header buttons, tabs and settings on screen now (not ribbon commands, which are indexed above)
    const seen = new Set(out.map((x) => norm(x.name)));
    document.querySelectorAll('#app ' + SEL).forEach((el) => {
      if (el.hasAttribute('data-hid') || el.closest('nav[aria-label="Stages"]')) return;
      const h = helpFor(el); if (!h || !h[0] || seen.has(norm(h[0]))) return;
      seen.add(norm(h[0]));
      out.push({ kind: 'On screen', name: h[0], text: [h[1], h[2]].filter(Boolean).join(' '), where: 'On screen', el });
    });
    TOPICS.forEach(([n, t]) => out.push({ kind: 'Topic', name: n, text: t }));
    return out;
  };
  const score = (it, words) => {
    const n = norm(it.name), t = norm(it.text + ' ' + (it.where || ''));
    let s = 0;
    for (const w of words) { if (n.startsWith(w)) s += 6; else if (n.includes(w)) s += 4; else if (t.includes(w)) s += 1; else return 0; }
    return s + (it.kind === 'Stage' ? 2 : it.kind === 'Command' ? 1 : 0);
  };
  const setNote = (m) => { if (panel) panel.querySelector('.skh-note').textContent = m; };
  const choose = (it) => {
    setNote('');
    if (it.kind === 'Stage') return goStage(it.stage);
    if (it.el) return document.contains(it.el) ? flash(it.el) : setNote('"' + it.name + '" is no longer on screen.');
    if (it.stage >= 0) goStage(it.stage);
    flashWhenShown(() => [...document.querySelectorAll('[data-hid]')].find((x) => x.getAttribute('data-hid') === it.hid),
      () => setNote('"' + it.name + '" is not shown with the current settings.'));
  };
  const el = (tag, cls, txt) => { const n = document.createElement(tag); if (cls) n.className = cls; if (txt != null) n.textContent = txt; return n; };
  const resultButton = (it) => {
    const b = el('button', 'skh-res'); b.type = 'button';
    if (it.where) b.appendChild(el('em', '', it.where));
    b.appendChild(el('b', '', it.name)); if (it.text) b.appendChild(el('span', '', it.text));
    b.onclick = () => choose(it);
    return b;
  };
  const render = (q) => {
    const box = panel.querySelector('.skh-body'); box.textContent = '';
    const words = norm(q).split(' ').filter(Boolean);
    const all = index();
    if (words.length) {
      const hits = all.map((it) => [score(it, words), it]).filter((x) => x[0] > 0).sort((a, b) => b[0] - a[0]).slice(0, 40).map((x) => x[1]);
      box.appendChild(el('h3', '', hits.length + ' result' + (hits.length === 1 ? '' : 's')));
      if (!hits.length) box.appendChild(el('div', 'skh-topic', 'Nothing matches. Try a stage, a command, or a term such as POD, greedy or export.'));
      hits.forEach((it) => box.appendChild(it.kind === 'Topic' ? topic(it.name, it.text) : resultButton(it)));
      return;
    }
    box.appendChild(el('h3', '', 'Stages'));
    all.filter((x) => x.kind === 'Stage').forEach((it) => box.appendChild(resultButton(it)));
    box.appendChild(el('h3', '', 'Help topics'));
    TOPICS.forEach(([n, t]) => box.appendChild(topic(n, t)));
    box.appendChild(el('h3', '', 'Guides on the website (online)'));
    const links = el('div', 'skh-links');
    LINKS.forEach(([n, p]) => { const a = el('a', '', n); a.href = DOCS + p; a.target = '_blank'; a.rel = 'noopener'; links.appendChild(a); });
    box.appendChild(links);
  };
  const topic = (n, t) => { const d = el('div', 'skh-topic'); d.appendChild(el('b', '', n + '.')); d.appendChild(document.createTextNode(t)); return d; };
  let opener = null;
  const close = () => { if (!panel) return; panel.remove(); panel = null; if (opener && document.contains(opener)) opener.focus(); opener = null; };
  const open = (q) => {
    if (panel) { const i = panel.querySelector('.skh-q'); i.focus(); i.select(); return; }
    hide(); opener = document.activeElement;
    panel = el('aside', 'skh-panel'); panel.setAttribute('aria-label', 'Search and help');
    panel.innerHTML = '<div class="skh-head"><h2>Search &amp; Help</h2><button class="skh-x" type="button" aria-label="Close">×</button></div>'
      + '<input class="skh-q" type="search" placeholder="Search stages, commands, topics" aria-label="Search">'
      + '<div class="skh-note" role="status"></div><div class="skh-body"></div>'
      + '<label class="skh-opt"><input type="checkbox"> Show a "?" on controls when pointing at them</label>';
    const inp = panel.querySelector('.skh-q'), cb = panel.querySelector('.skh-opt input');
    cb.checked = badgesOn; cb.onchange = () => badges(cb.checked);
    panel.querySelector('.skh-x').onclick = close;
    inp.addEventListener('input', () => { setNote(''); render(inp.value); });
    inp.addEventListener('keydown', (e) => {
      const first = panel.querySelector('.skh-res');
      if (e.key === 'Enter' && first) first.click();
      if (e.key === 'ArrowDown' && first) { e.preventDefault(); first.focus(); }
    });
    panel.addEventListener('keydown', (e) => {
      if (!e.target.classList.contains('skh-res')) return;
      const all = [...panel.querySelectorAll('.skh-res')], i = all.indexOf(e.target);
      if (e.key === 'ArrowDown' && all[i + 1]) { e.preventDefault(); all[i + 1].focus(); }
      if (e.key === 'ArrowUp') { e.preventDefault(); (all[i - 1] || inp).focus(); }
    });
    document.body.appendChild(panel);
    inp.value = q || ''; render(inp.value); inp.focus();
  };
  const badges = (on) => {
    if (on === undefined) return badgesOn;
    badgesOn = !!on; if (!badgesOn && badge) hide();
    try { localStorage.setItem(KEY, badgesOn ? 'on' : 'off'); } catch (e) {}
    return badgesOn;
  };
  const editing = (n) => n && (n.isContentEditable || n.tagName === 'TEXTAREA' || (n.tagName === 'INPUT' && !/^(checkbox|radio|range|button|file)$/.test(n.type)));

  const init = () => {
    const s = document.createElement('style'); s.textContent = css; document.head.appendChild(s);
    badge = el('div', 'skh-badge', '?'); badge.setAttribute('aria-hidden', 'true');
    tip = el('div', 'skh-tip'); tip.setAttribute('role', 'tooltip');
    document.body.appendChild(badge); document.body.appendChild(tip);
    badge.addEventListener('mouseenter', () => { clearTimeout(hideT); showTip(); });
    badge.addEventListener('click', (e) => { e.stopPropagation(); showTip(); });
    badge.addEventListener('mouseleave', (e) => { if (!tip.contains(e.relatedTarget) && !(target && target.contains(e.relatedTarget))) hideT = setTimeout(hide, 250); });
    tip.addEventListener('mouseenter', () => clearTimeout(hideT));
    tip.addEventListener('mouseleave', () => { hideT = setTimeout(hide, 250); });
    document.addEventListener('mouseover', onOver);
    document.addEventListener('mouseout', onOut);
    document.addEventListener('focusin', onFocus);
    document.addEventListener('focusout', () => { if (target && document.activeElement !== target) hideT = setTimeout(hide, 250); });
    document.addEventListener('scroll', () => { if (target) hide(); }, true);
    window.addEventListener('resize', () => { if (target) hide(); });
    document.addEventListener('mousedown', (e) => { if (target && e.target !== badge && !tip.contains(e.target)) hide(); }, true);
    document.addEventListener('keydown', (e) => {
      if (e.key === 'F1' || ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k' && !editing(e.target))) { e.preventDefault(); open(); }
      else if (e.key === 'Escape') { if (target) hide(); else if (panel) close(); }
    });
  };
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init); else init();

  return { open, close, badges };
})();
