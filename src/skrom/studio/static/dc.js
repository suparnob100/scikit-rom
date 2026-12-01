/* Minimal renderer for the scikit-rom studio template.
   Template syntax: {{a.b}} holes in text and attributes, <sc-for list="{{xs}}" as="x">, <sc-if value="{{c}}">.
   The component is a class with state / setState / props and renderVals() returning the hole values.
   Each render builds new nodes and patches them into the page in place, so focused inputs keep focus. */
'use strict';

class DCLogic {
  constructor(props) { this.props = props || {}; this.state = null; this._queued = false; }
  setState(s) {
    this.state = Object.assign({}, this.state || {}, s);
    if (!this._queued) { this._queued = true; requestAnimationFrame(() => { this._queued = false; this.__render && this.__render(); }); }
  }
}

const DC = (() => {
  const HOLE = /\{\{\s*([^}]+?)\s*\}\}/g;
  const ONE = /^\{\{\s*([^}]+?)\s*\}\}$/;

  function lookup(scope, path) {
    let v = scope;
    for (const k of path.split('.')) { if (v === null || v === undefined) return undefined; v = v[k]; }
    return v;
  }
  function interp(text, scope) {
    return text.replace(HOLE, (_, p) => { const v = lookup(scope, p); return v === undefined || v === null || v === false ? '' : String(v); });
  }
  function evalAttr(text, scope) {
    const m = text.match(ONE);
    return m ? lookup(scope, m[1]) : interp(text, scope);
  }

  // build new DOM nodes for a template node
  function build(node, scope, out) {
    if (node.nodeType === 3) { out.push(document.createTextNode(node.data.indexOf('{{') >= 0 ? interp(node.data, scope) : node.data)); return; }
    if (node.nodeType !== 1) return;
    const tag = node.localName;
    if (tag === 'sc-for') {
      const list = evalAttr(node.getAttribute('list'), scope) || [];
      const as = node.getAttribute('as') || 'item';
      list.forEach((item, i) => {
        const s = Object.create(scope); s[as] = item; s[as + 'Index'] = i;
        for (const c of node.childNodes) build(c, s, out);
      });
      return;
    }
    if (tag === 'sc-if') {
      if (evalAttr(node.getAttribute('value'), scope)) for (const c of node.childNodes) build(c, scope, out);
      return;
    }
    const el = node.namespaceURI === 'http://www.w3.org/2000/svg' ? document.createElementNS(node.namespaceURI, tag) : document.createElement(tag);
    el.__props = {};
    el.__events = {};
    for (const a of node.attributes) {
      const name = a.name, raw = a.value;
      if (name.startsWith('hint-')) continue;
      const v = raw.indexOf('{{') >= 0 ? evalAttr(raw, scope) : raw;
      if (/^on[a-z]+$/i.test(name)) {
        if (typeof v === 'function') {
          let ev = name.slice(2).toLowerCase();
          if (ev === 'change' && (tag === 'input' || tag === 'textarea')) ev = 'input';   // React-style onChange
          el.__events[ev] = v;
        }
        continue;
      }
      if ((name === 'value' || name === 'checked' || name === 'disabled' || name === 'selected') && (tag === 'input' || tag === 'select' || tag === 'textarea' || tag === 'option' || tag === 'button')) {
        el.__props[name] = name === 'value' ? (v === undefined || v === null ? '' : v) : !!v && v !== 'false';
        if (name === 'value' && tag === 'option') el.setAttribute('value', v === undefined || v === null ? '' : String(v));
        continue;
      }
      if (v === undefined || v === null || v === false) continue;
      el.setAttribute(name, v === true ? '' : String(v));
    }
    const kids = [];
    for (const c of node.childNodes) build(c, scope, kids);
    for (const k of kids) el.appendChild(k);
    out.push(el);
  }

  function applyLive(el) {
    if (el.nodeType !== 1) return;
    for (const ev in el.__events) el['on' + ev] = el.__events[ev];
    for (const p in el.__props) {
      if (p === 'value') {
        const v = String(el.__props.value);
        if (el.value !== v) {
          if (el.localName === 'select') { el.value = v; } else if (document.activeElement !== el || el.type === 'range') el.value = v;
        }
      } else if (el[p] !== el.__props[p]) el[p] = el.__props[p];
    }
  }

  function patch(parent, newKids) {
    const old = Array.from(parent.childNodes);
    const n = newKids.length;
    for (let i = 0; i < n; i++) {
      const nw = newKids[i], od = old[i];
      if (!od) { parent.appendChild(nw); finalize(nw); continue; }
      if (od.nodeType !== nw.nodeType || (od.nodeType === 1 && (od.localName !== nw.localName || od.namespaceURI !== nw.namespaceURI))) {
        parent.replaceChild(nw, od); finalize(nw); continue;
      }
      if (od.nodeType === 3) { if (od.data !== nw.data) od.data = nw.data; continue; }
      // attributes
      for (const a of Array.from(od.attributes)) if (!nw.hasAttribute(a.name)) od.removeAttribute(a.name);
      for (const a of nw.attributes) if (od.getAttribute(a.name) !== a.value) od.setAttribute(a.name, a.value);
      // live handlers / properties (clear stale handlers)
      for (const ev in (od.__events || {})) if (!(ev in nw.__events)) od['on' + ev] = null;
      od.__events = nw.__events; od.__props = nw.__props;
      if (!nw.hasAttribute('data-dc-skip')) patch(od, Array.from(nw.childNodes));
      applyLive(od);
    }
    for (let i = old.length - 1; i >= n; i--) parent.removeChild(old[i]);
  }
  function finalize(el) {
    if (el.nodeType !== 1) return;
    for (const c of el.childNodes) finalize(c);
    applyLive(el);
  }

  function mount(host, templateHTML, Component, props) {
    const tpl = document.createElement('template');
    tpl.innerHTML = templateHTML;
    const root = tpl.content;
    const comp = new Component(props || {});
    comp.__render = () => {
      let vals;
      try { vals = comp.renderVals(); } catch (e) {
        console.error(e); host.setAttribute('data-error', String(e));
        // never leave a blank page: say what failed and keep the last good view if there is one
        let box = document.getElementById('dc-render-error');
        if (!box) { box = document.createElement('div'); box.id = 'dc-render-error'; box.setAttribute('role', 'alert');
          box.style.cssText = 'position: fixed; left: 16px; right: 16px; bottom: 16px; z-index: 999; padding: 12px 14px; border-radius: 8px; background: #fdeceb; color: #b42318; border: 1px solid #f3c4c0; font: 13px/1.45 Segoe UI, sans-serif; white-space: pre-wrap';
          document.body.appendChild(box); }
        box.textContent = 'The workbench could not draw this view: ' + (e && e.message ? e.message : e) + '. The browser console has the details. Reload the page, or open another study with Open.';
        return;
      }
      host.removeAttribute('data-error');
      const eb = document.getElementById('dc-render-error'); if (eb) eb.remove();
      const out = [];
      for (const c of root.childNodes) build(c, vals, out);
      patch(host, out);
      if (comp.afterRender) comp.afterRender(host);
    };
    comp.__render();
    return comp;
  }
  return { mount };
})();

window.DCLogic = DCLogic;
window.DC = DC;
