"""Write a scikit-rom problem folder from a studio study.

TL;DR
-----
``render(study)`` returns the text of ``domain.py``, ``params.py``, ``properties.py``,
``bilinear_forms.py``, ``linear_forms.py`` and ``problem_def.py`` for a ``problem_<name>``
folder, written the same way as the folders in ``examples/``: scikit-fem builds the
mesh, basis and forms; scikit-rom's ``Problem`` / ``register_problem`` /
``load_domain`` / ``generate_sobol`` / ``compute_basis_regions`` and its solvers run it.
``write_problem(study, folder)`` writes those files.

Study layout (JSON)
-------------------
- ``mesh``: ``source`` ("constructor" | "file" | "script"), ``class``, ``constructor``,
  ``args``, ``file``, ``script`` (Python that sets ``mesh``), ``refine``, ``with_defaults``,
  ``repair`` (``{merge_duplicates, remove_flat, smooth, orient}``: skrom.fom.mesh_repair.repair_mesh).
- ``boundaries``: ``[{name, expr}]``; ``expr`` uses facet midpoints ``x`` (empty = tag from file).
- ``domains``: ``[{name, rule, expr}]``; rule "all_nodes" | "centroid" | "tag" | "complement".
- ``element``: ``{name, args, vector, intorder}``.
- ``parameters``: ``[{name, low, high}]``; ``sampling``: ``{sampler, train_seed, test_seed}``.
- ``definitions``: Python placed in ``properties.py`` (constants, coefficient functions).
- ``equation``: ``type`` and its terms; see ``FAMILIES``.
- ``rom``: reference, tolerance, modes; ``run``: number of snapshots.
"""

import ast
import hashlib
import json
import re
import textwrap
from pathlib import Path

FAMILIES = {
    "linear": "stationary, linear: sum_i theta_i(mu) a_i(u, v) = sum_j phi_j(mu, t) l_j(v)",
    "transient": "first order in time: M du/dt + K u = f(t), theta method",
    "dynamic": "second order in time: M u'' + C u' + K u = f(t), Newmark",
    "nonlinear": "stationary, nonlinear: R(u; mu) = 0, Newton",
    "eigen": "eigenproblem: K(mu) phi = lambda M(mu) phi, lowest modes",
    "nonlinear_transient": "time dependent, nonlinear: implicit Euler with Newton per step, GNAT",
    "nonlinear_dynamic": "second order in time, nonlinear: M u'' + C u' + r(u) = 0, generalized-alpha with Newton",
}

_WORD = re.compile(r"[A-Za-z_][A-Za-z_0-9]*")


# ----------------------------------------------------------------- defaults
SCHEMA_VERSION = 1


# Dirichlet "on" value meaning every boundary facet: basis.get_dofs()
WHOLE_BOUNDARY = "whole boundary"

def normalize(study):
    s = json.loads(json.dumps(study or {}))
    v = int(s.get("schema_version", SCHEMA_VERSION))
    if v > SCHEMA_VERSION:
        raise ValueError(f"this study was written by a newer scikit-rom studio (schema {v}); update scikit-rom to open it")
    s["schema_version"] = SCHEMA_VERSION
    s.setdefault("title", s.get("name", "untitled"))
    s.setdefault("description", "")
    m = s.setdefault("mesh", {})
    m.setdefault("source", "constructor")
    m.setdefault("class", "MeshTri")
    m.setdefault("constructor", "init_sqsymmetric")
    m.setdefault("args", "")
    m.setdefault("file", "")
    m.setdefault("script", "")
    m.setdefault("refine", 0)
    m.setdefault("with_defaults", False)
    r = m.setdefault("repair", {})
    r.setdefault("merge_duplicates", False)
    r.setdefault("remove_flat", False)
    r.setdefault("smooth", 0)
    r.setdefault("orient", False)
    s.setdefault("boundaries", [])
    s.setdefault("domains", [])
    e = s.setdefault("element", {})
    e.setdefault("name", "ElementTriP1")
    e.setdefault("args", "")
    e.setdefault("vector", False)
    e.setdefault("intorder", None)
    s.setdefault("parameters", [])
    for p in s["parameters"]:            # the editor may hold a number as typed text ("0.20")
        for k in ("low", "high"):
            if isinstance(p.get(k), str):
                try:
                    p[k] = float(p[k])
                except ValueError:
                    pass
    sm = s.setdefault("sampling", {})
    sm.setdefault("sampler", "generate_sobol")
    sm.setdefault("train_seed", 0)
    sm.setdefault("test_seed", 1)
    s.setdefault("definitions", "")
    eq = s.setdefault("equation", {})
    eq.setdefault("type", "linear")
    eq.setdefault("terms", [])
    eq.setdefault("dirichlet", [])
    eq.setdefault("solver", {"linear": "solve"})
    r = s.setdefault("rom", {})
    r.setdefault("reference", "mean")
    r.setdefault("tolerance", 1e-7)
    r.setdefault("extra_modes", 0)
    r.setdefault("n_modes", None)
    r.setdefault("algorithm", "svd")
    if eq["type"] == "eigen":       # the mode is U a: a centred basis misses the mode's own direction (see _family_eigen)
        r["reference"] = "zero"
    run = s.setdefault("run", {})
    run.setdefault("n_snapshots", 32)
    run.setdefault("parallel", False)
    if "design" not in sm:
        # one total and three shares, chosen together before the runs (was: N training + N test, re-split later).
        # A study that names its design ("separate": N + N, "pool") keeps it, so its stored results stay valid.
        sm["design"] = "split"
    if uses_listed_points(s):
        # listed points (Snapshots table or CSV) are one pool cut by the study's shares: the older designs would
        # train on all of them and draw extra test runs, out of step with the shares the Snapshots panel shows
        sm["design"] = "split"
    if sm.get("design") == "split":
        sm["split"] = split_settings(s)
        run.setdefault("n_runs", 2 * int(run["n_snapshots"]))
    return s


SPLIT_DEFAULT = {"train": 0.6, "val": 0.2, "test": 0.2, "method": "random"}
SPLIT_METHODS = ("random", "stratified", "extrapolation", "ordered")     # skrom.workflow.splits.SPLIT_METHODS


def split_settings(study):
    """The study's training / validation / test shares (fractions of all runs, summing to 1) and split method."""
    sp = dict(SPLIT_DEFAULT, **((study.get("sampling") or {}).get("split") or {}))
    tr = min(max(float(sp["train"]), 0.05), 0.95)
    va = min(max(float(sp["val"]), 0.0), 0.95 - tr)
    method = sp["method"] if sp["method"] in SPLIT_METHODS else "random"
    return {"train": round(tr, 4), "val": round(va, 4), "test": round(1.0 - tr - va, 4), "method": method}


def uses_listed_points(study):
    """True when the fixed-sample runs are the points listed in Snapshots (table or uploaded CSV).
    The sampler setting is left alone, so the greedy loop keeps drawing its candidate pool with it."""
    sm = study.get("sampling") or {}
    return bool(sm.get("use_points")) and bool(sm.get("points")) and sm.get("strategy") != "greedy"


def listed_points(study):
    """The study's listed parameter points (Snapshots table or uploaded CSV), as floats."""
    sm = study.get("sampling") or {}
    return [[float(v) for v in row] for row in (sm.get("points") or [])]


# sampling settings that do not decide which parameter points the full model is run at: the greedy loop picks its own
# points, and the split shares are applied to the stored runs by their own step (Snapshots > 1 split, Apply split)
SAMPLING_NOT_POINTS = {"strategy", "greedy", "split"}


def sampling_key(study):
    """Fingerprint of everything that decides the planned parameter points of the fixed-sample runs: the parameter
    names and ranges, the sampler (seeds, Python sampler, listed points), the design and the number of runs.
    Written into params.py; the full-model runs are stamped with it, and lineage.check flags them when it changes."""
    sm = {k: v for k, v in (study.get("sampling") or {}).items() if k not in SAMPLING_NOT_POINTS}
    if not uses_listed_points(study):
        sm.pop("points", None)
        sm.pop("use_points", None)
    ps = [[p.get("name"), _pyval(p.get("low")), _pyval(p.get("high"))] for p in study.get("parameters") or []]
    blob = json.dumps({"parameters": ps, "sampling": sm, "n": n_runs(study)}, sort_keys=True, default=str)
    return hashlib.sha1(blob.encode("utf-8")).hexdigest()[:12]


def n_runs(study):
    """How many runs parameters() is asked for: the total for a split study, N per set for the older designs.
    With listed points (uses_listed_points) it is the number of listed points."""
    run, sm = study.get("run") or {}, study.get("sampling") or {}
    if uses_listed_points(study):
        return len(sm["points"])
    if sm.get("design") == "split":
        return max(3, int(run.get("n_runs") or 2 * int(run.get("n_snapshots") or 16)))
    return int(run.get("n_snapshots") or 16)


# ----------------------------------------------------------------- helpers
def _names(expr):
    """Identifiers a piece of code reads (string contents count, so w['mu'] names mu; comments do not).
    For a function body, names it assigns before use are its own locals and are left out."""
    code = _strip_comments(expr or "")
    try:
        tree = ast.parse(textwrap.dedent(code).strip("\n"))
    except SyntaxError:
        return set(_WORD.findall(code))
    if len(tree.body) == 1 and isinstance(tree.body[0], ast.Expr):
        return set(_WORD.findall(code))
    first = {}                      # name -> context of its first occurrence in source order
    for n in sorted((n for n in ast.walk(tree) if isinstance(n, ast.Name)), key=lambda n: (n.lineno, n.col_offset)):
        first.setdefault(n.id, n.ctx)
    stored = {k for k, ctx in first.items() if isinstance(ctx, ast.Store)}
    loads = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
    keys = {n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str) and _WORD.fullmatch(n.value)}
    return (loads - stored) | keys


def _strip_comments(code):
    import io
    import tokenize
    try:
        toks = [t for t in tokenize.generate_tokens(io.StringIO(code).readline) if t.type != tokenize.COMMENT]
        return tokenize.untokenize(toks)
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return code


def _is_expression(code):
    """True for a single Python expression, False for a block of statements (a function body)."""
    try:
        ast.parse((code or "").strip(), mode="eval")
        return True
    except SyntaxError:
        return False


def _returning(code):
    """Function-body lines for an integrand: ``return <expr>``, or the user's own body (which returns)."""
    code = textwrap.dedent(code or "").strip("\n")
    if _is_expression(code):
        return [f"return {code.strip()}"]
    return code.splitlines()


def _definition_names(study):
    """{function name: names its source uses} for every top-level function in Definitions (properties.py)."""
    src = textwrap.dedent(study.get("definitions") or "")
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return {}
    out = {}
    for n in tree.body:
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)):
            out[n.name] = _names(ast.get_source_segment(src, n) or "")
    return out


def _deps(study, code):
    """Names an integrand depends on, following calls into Definitions functions (so a function that reads
    w['mu'] makes the term parameter dependent)."""
    defs = _definition_names(study)
    used, todo = set(), list(_names(code))
    while todo:
        n = todo.pop()
        if n in used:
            continue
        used.add(n)
        todo += list(defs.get(n, ()))
    return used


def _pnames(study):
    return [p["name"] for p in study["parameters"]]


def _indent(code, n=4):
    return textwrap.indent(textwrap.dedent(code).strip("\n"), " " * n)


def _pyval(v):
    return repr(float(v)) if isinstance(v, (int, float)) else str(v)


def _element_expr(el):
    base = f"{el['name']}({el.get('args') or ''})"
    if el.get("fields"):                       # several unknowns on the same element: ElementComposite
        return " * ".join([base] * len(el["fields"]))
    return f"ElementVector({base})" if el.get("vector") else base


def _sig(study, kind):
    """Form signature and the name of its w argument (renamed when a field is called w)."""
    el = study["element"]
    trial = el.get("fields") or ["u"]
    test = el.get("tests") or (["v"] if not el.get("fields") else [f + "_t" for f in el["fields"]])
    wname = "w" if "w" not in trial + test else "w_"
    args = (trial + test if kind == "bilinear" else test) + [wname]
    return "(" + ", ".join(args) + ")", wname


def _header(study, what):
    return f'"""{what} for {study["title"]} (written by scikit-rom studio from {study["name"]}.study.json)."""\n'


# ----------------------------------------------------------------- domain.py
def repair_args(m):
    """Keyword arguments of repair_mesh for the study's Mesh repair settings ('' when nothing is switched on)."""
    r = m.get("repair") or {}
    out = [f"{k}=True" for k in ("merge_duplicates", "remove_flat") if r.get(k)]
    if int(r.get("smooth") or 0) > 0:
        out.append(f"smooth={int(r['smooth'])}")
    if r.get("orient"):
        out.append("orient=True")
    return ", ".join(out)


def render_domain(study):
    m, el = study["mesh"], study["element"]
    imports = {m["class"], "Basis", "FacetBasis", el["name"]}
    if el.get("vector"):
        imports.add("ElementVector")
    L = [_header(study, "Mesh, basis, selections and Dirichlet dofs"),
         "import numpy as np",
         "from skfem import " + ", ".join(sorted(imports)),
         "from skrom.fom.fem_utils import compute_basis_regions"]
    if repair_args(m):
        L.append("from skrom.fom.mesh_repair import repair_mesh")
    L += ["", ""]
    L.append("def domain_():")
    body = ["# ---- mesh (scikit-fem)"]
    if m["source"] == "file":
        body.append(f"mesh = {m['class']}.load({m['file']!r})")
    elif m["source"] == "script":
        body.append(textwrap.dedent(m["script"]).strip())
    else:
        body.append(f"mesh = {m['class']}.{m['constructor']}({m.get('args') or ''})")
    if m.get("with_defaults"):
        body.append("mesh = mesh.with_defaults()")
    if int(m.get("refine") or 0):
        body.append(f"mesh = mesh.refined({int(m['refine'])})")
    rep = repair_args(m)
    if rep:
        body.append(f"mesh = repair_mesh(mesh, {rep})      # skrom.fom.mesh_repair: scikit-fem clean-up, tags kept")
    named = [b for b in study["boundaries"] if (b.get("expr") or "").strip()]
    if named:
        body.append("mesh = mesh.with_boundaries({")
        for b in named:
            body.append(f"    {b['name']!r}: lambda x: {b['expr']},")
        body.append("})")
    body += ["", "# ---- element and basis", f"element = {_element_expr(el)}",
             "basis = Basis(mesh, element" + (f", intorder={int(el['intorder'])}" if el.get("intorder") else "") + ")"]
    # element selections
    body += ["", "# ---- element selections (boolean masks over elements)", "domains = {}"]
    if study["domains"]:
        body.append("xe = mesh.p[:, mesh.t]                     # (dim, nodes per element, elements)")
    for d in study["domains"]:
        rule, expr, nm = d.get("rule", "all_nodes"), d.get("expr", ""), d["name"]
        if rule == "all_nodes":
            body.append(f"x = xe; domains[{nm!r}] = np.all({expr}, axis=0)")
        elif rule == "centroid":
            body.append(f"x = xe.mean(axis=1); domains[{nm!r}] = np.asarray({expr}, dtype=bool)")
        elif rule == "tag":
            body.append(f"domains[{nm!r}] = np.isin(np.arange(mesh.nelements), mesh.subdomains[{nm!r}])")
        elif rule == "complement":
            body.append(f"domains[{nm!r}] = ~(" + " | ".join(f"domains[{o.strip()!r}]" for o in expr.split(",")) + ")")
    body.append("domain_bases = compute_basis_regions(basis, domains)")
    # facet bases for boundary terms
    facet_on = sorted({t["on"].split(":", 1)[1] for t in study["equation"]["terms"] if t.get("on", "all").startswith("boundary:")})
    if study["equation"]["type"] in ("nonlinear", "nonlinear_transient"):
        facet_on = sorted(set(facet_on) | {t["boundary"] for t in study["equation"].get("boundary_terms", [])})
    body += ["", "# ---- facet bases for boundary integrals", "facet_bases = {"]
    for f in facet_on:
        io = f", intorder={int(el['intorder'])}" if el.get("intorder") else ""
        facets = "mesh.boundary_facets()" if f == WHOLE_BOUNDARY else f"mesh.boundaries[{f!r}]"
        body.append(f"    {f!r}: FacetBasis(mesh, element, facets={facets}{io}),")
    body.append("}")
    # Dirichlet
    body += ["", "# ---- Dirichlet dofs (values are set in problem_def.py)", "dirichlet_sets = []"]
    for i, bc in enumerate(study["equation"]["dirichlet"]):
        on = bc["on"]
        # a lambda picks boundary facets only: on a circle, np.isclose(x[0], 0) must not fix the interior line x = 0
        # "whole boundary": every boundary facet (the periphery of a circle, the surface of a ball)
        sel = ("basis.get_dofs()" if on.strip() == WHOLE_BOUNDARY
               else f"basis.get_dofs({on!r})" if not on.startswith("lambda")
               else f"basis.get_dofs(mesh.facets_satisfying({on}, boundaries_only=True))")
        comps = (bc.get("components") or "all").strip()
        if comps in ("all", ""):
            body.append(f"dirichlet_sets.append({sel}.all())")
        else:
            labels = [f"u^{int(c) + 1}" for c in comps.split(",")]
            body.append(f"dirichlet_sets.append({sel}.all({labels!r}))")
    body += ["dirichlet_boundary_dofs = (np.unique(np.concatenate(dirichlet_sets)).astype(np.int64)",
             "                           if dirichlet_sets else np.zeros(0, dtype=np.int64))",
             "free_dofs = basis.complement_dofs(dirichlet_boundary_dofs)", "",
             "return {", "    'mesh': mesh,", "    'basis': basis,", "    'free_dofs': free_dofs,",
             "    'dirichlet_boundary_dofs': dirichlet_boundary_dofs,", "    'dirichlet_sets': dirichlet_sets,",
             "    'dirichlet_boundary_value': 0.0,", "    'domains': domains,", "    'domain_bases': domain_bases,",
             "    'facet_bases': facet_bases,", "}"]
    L.append(_indent("\n".join(body)))
    return "\n".join(L) + "\n"


# ----------------------------------------------------------------- params.py
def render_params(study):
    """params.py with scikit-rom samplers; designs: separate train/test draws or one pool split by a skrom splitter."""
    ps, sm = study["parameters"], study["sampling"]
    rng = ", ".join(f"({_pyval(p['low'])}, {_pyval(p['high'])})" for p in ps)
    names = [p["name"] for p in ps]
    smp = sm.get("sampler", "generate_sobol")
    custom = smp == "python"
    listed = uses_listed_points(study)       # points typed in the Snapshots table or uploaded as CSV
    design = "split" if listed else sm.get("design", "separate")   # listed points: one pool cut by the shares (normalize)
    imports = [] if custom or listed else [smp]
    if design == "pool":
        imports.append(sm.get("splitter", "train_test_split"))

    def draw(n, seed):
        if listed:
            return f"np.asarray(LISTED_POINTS, dtype=float)[:{n}]"
        if custom:
            return f"my_sampler(param_ranges, {n}, seed={seed})"
        if smp == "generate_sobol":
            return f"generate_sobol(len(param_ranges), {n}, param_ranges, seed={seed})"
        if smp in ("generate_lhs", "generate_gaussian_samples"):   # seeded: the same study draws the same mu
            return f"{smp}(len(param_ranges), {n}, param_ranges, seed={seed})"
        return f"{smp}(len(param_ranges), {n}, param_ranges)"

    head = _header(study, "Parameter samples") + "import numpy as np\n"
    if imports:
        head += f"from skrom.rom.rom_utils import {', '.join(sorted(set(imports)))}\n"
    if listed:
        pts = listed_points(study)
        head += ("\n# the parameter points listed in Snapshots > 1 (table or uploaded CSV), one row per run\n"
                 "LISTED_POINTS = [\n" + "".join("    [" + ", ".join(repr(v) for v in row) + "],\n" for row in pts) + "]\n")
    if custom:
        default = ("def my_sampler(param_ranges, n, seed=0):\n"
                   "    rng = np.random.default_rng(seed)\n"
                   "    lo, hi = np.asarray(param_ranges, float).T\n"
                   "    return lo + (hi - lo) * rng.random((n, len(param_ranges)))")
        head += "\n\n" + textwrap.dedent(sm.get("python") or default).strip() + "\n"
    if design == "split":                    # one pool of runs, cut into training / validation / test by the study's shares
        s = split_settings(study)
        head += "from skrom.workflow import train_val_test_split\n"
        body = f"""    params = np.asarray({draw("N_runs", int(sm.get("train_seed", 0)))}, dtype=float)
    train_mask, val_mask, test_mask = split_masks(params, param_ranges)
    # validation runs (val_mask) are in neither mask: the studio reads them with split_masks"""
        return f'''{head}
PARAMETER_NAMES = {names!r}
SAMPLING_KEY = {sampling_key(study)!r}   # which points are run (the studio flags stored runs made with another)
# training {s["train"]:g}, validation {s["val"]:g}, test {s["test"]:g} of the runs ({s["method"]} split)
SPLIT = {{"val_fraction": {s["val"]!r}, "test_fraction": {s["test"]!r}, "method": {s["method"]!r}, "seed": {int(sm.get("train_seed", 0))}}}


def split_masks(params, param_ranges):
    """Training, validation and test masks of the runs (skrom.workflow.train_val_test_split)."""
    sp = train_val_test_split(np.asarray(params, float).reshape(len(params), -1), **SPLIT,
                              param_range=np.asarray(param_ranges, float))
    return sp.as_tuple()


def parameters(N_runs={n_runs(study)}):
    """Parameter samples (N_runs runs in all) and the training / test masks."""
    param_ranges = [{rng}]
{body}
    return params, param_ranges, train_mask, test_mask
'''
    if design == "pool":
        sp = sm.get("splitter", "train_test_split")
        pct = float(sm.get("train_percentage", 0.5))
        body = f"""    params = {draw("2 * N_snap", int(sm.get("train_seed", 0)))}
    train_mask, test_mask = {sp}(len(params), train_percentage={pct!r})"""
    else:
        body = f"""    params_train = {draw("N_snap", int(sm.get("train_seed", 0)))}
    params_test = {draw("N_snap", int(sm.get("test_seed", 1)))}
    params = np.vstack([params_train, params_test])
    train_mask = np.zeros(len(params), dtype=bool)
    train_mask[:N_snap] = True
    test_mask = ~train_mask"""
    return f'''{head}
PARAMETER_NAMES = {names!r}
SAMPLING_KEY = {sampling_key(study)!r}   # which points are run (the studio flags stored runs made with another)


def parameters(N_snap={int(study["run"]["n_snapshots"])}):
    """Parameter samples and train / test masks ({"one pool split by " + sm.get("splitter", "train_test_split") if design == "pool" else "training samples first, then test samples"})."""
    param_ranges = [{rng}]
{body}
    return np.asarray(params, dtype=float), param_ranges, train_mask, test_mask
'''


# ----------------------------------------------------------------- properties.py
def render_properties(study):
    return (_header(study, "Constants and coefficient functions") +
            "import numpy as np\nfrom skfem.helpers import *  # noqa: F401,F403\n\n" +
            (textwrap.dedent(study["definitions"]).strip() + "\n" if study["definitions"].strip() else ""))


# ----------------------------------------------------------------- forms
def _form_body(study, integrand, *, linear, wname="w"):
    """Lines that bind the names an integrand uses, then return it (an expression or a function body)."""
    used = _names(integrand)
    lines = []
    if "x" in used:
        lines.append(f"x = {wname}.x")
    for p in _pnames(study):
        if p in used:
            lines.append(f"{p} = {wname}[{p!r}]")
    if "t" in used:
        lines.append(f"t = {wname}['t']")
    lines += _returning(integrand)
    return lines


def is_python_term(t):
    """A term written as a whole Python function (in the forms file) rather than as an expression."""
    return t.get("mode") == "python" and bool((t.get("python") or "").strip())


def _term_code(t):
    """The source the term's dependencies are read from: its Python function, or its expression."""
    return t["python"] if is_python_term(t) else t.get("integrand", "")


def _term_function(study, t, kind):
    """Lines of the scikit-fem form for one term: the user's own function verbatim (Python mode), or the
    function written from the expression."""
    if is_python_term(t):
        return textwrap.dedent(t["python"]).strip("\n").splitlines()
    deco = "BilinearForm" if kind == "bilinear" else "LinearForm"
    sig, wname = _sig(study, kind)
    out = [f"@{deco}", f"def {t['id']}{sig}:"]
    if t.get("label"):
        out.append(f"    \"\"\"{t['label']}\"\"\"")
    return out + ["    " + l for l in _form_body(study, t.get("integrand", ""), linear=kind == "linear", wname=wname)]


def render_forms(study, kind):
    terms = [t for t in study["equation"]["terms"] if t["form"] == kind]
    deco = "BilinearForm" if kind == "bilinear" else "LinearForm"
    out = [_header(study, ("Bilinear" if kind == "bilinear" else "Linear") + " forms"),
           "import numpy as np", f"from skfem import {deco}", "from skfem.helpers import *  # noqa: F401,F403",
           "from properties import *  # noqa: F401,F403", ""]
    for t in terms:
        out += [""] + _term_function(study, t, kind)
    out.append("")
    out.append(f"FORMS = [{', '.join(t['id'] for t in terms)}]")
    return "\n".join(out) + "\n"


def term_status(study):
    """For the editor: each term's form is affine in the parameters (assembled and projected once) or not.
    Same test as _term_table: what the form itself reads, following properties.py functions."""
    P = set(_pnames(study))
    out = []
    for t in study["equation"]["terms"]:
        used = _deps(study, _term_code(t))
        coef_used = _deps(study, t.get("coef") or "1.0") & (P | {"t"})
        out.append({"id": t["id"], "affine": not (used & P) and "t" not in used,
                    "form_params": sorted(used & P), "form_t": "t" in used, "coef_params": sorted(coef_used)})
    return out


# ----------------------------------------------------------------- problem_def.py
def _term_table(study):
    """(id, form kind, basis attribute, coefficient expression, assembled once?, role, uses t?)."""
    P = set(_pnames(study))
    rows = []
    for t in study["equation"]["terms"]:
        on = t.get("on", "all")
        if on == "all":
            b = "basis"
        elif on.startswith("domain:"):
            b = f"domain_bases[{on.split(':', 1)[1]!r}]"
        else:
            b = f"facet_bases[{on.split(':', 1)[1]!r}]"
        used = _deps(study, _term_code(t))
        tdep = "t" in used
        once = not (used & P) and not tdep
        role = t.get("role") or ("stiffness" if t["form"] == "bilinear" else "load")
        rows.append((t["id"], t["form"], b, (t.get("coef") or "1.0").strip(), once, role, tdep))
    return rows


def _dirichlet_values(study):
    """Lines computing u[D] for each Dirichlet set; values may use parameters and x (dof locations)."""
    out = []
    P = _pnames(study)
    for i, bc in enumerate(study["equation"]["dirichlet"]):
        v = (bc.get("value") or "0.0").strip()
        used = _names(v)
        pre = "".join(f"{p} = p[{p!r}]; " for p in P if p in used)
        if "x" in used:
            out.append(f"dofs = self.dirichlet_sets[{i}]; x = self.basis.doflocs[:, dofs]; {pre}u[dofs] = {v}")
        else:
            out.append(f"{pre}u[self.dirichlet_sets[{i}]] = {v}")
    return out


def _initial_values(study, key="initial"):
    v = study["equation"].get(key) or "0.0"
    if isinstance(v, dict):         # several unknowns: one expression per field (missing fields start at 0)
        fields = study["element"].get("fields") or []
        lines, P = ["u = np.zeros(self.basis.N)", "parts = self.basis.split_indices()"], _pnames(study)
        for i, f in enumerate(fields):
            e = str(v.get(f) or "0.0").strip()
            used = _names(e)
            lines += [f"{q} = p[{q!r}]" for q in P if q in used]
            lines.append(f"x = self.basis.doflocs[:, parts[{i}]]")
            lines.append(f"u[parts[{i}]] = np.broadcast_to(np.asarray({e}, dtype=float), (parts[{i}].size,))   # {f}")
        return lines
    v = v.strip()
    used = _names(v)
    lines = [f"{p} = p[{p!r}]" for p in _pnames(study) if p in used]
    if "x" in used:
        lines.append("x = self.basis.doflocs")
        lines.append(f"u = np.broadcast_to(np.asarray({v}, dtype=float), (self.basis.N,)).copy()")
    else:
        lines.append(f"u = np.full(self.basis.N, float({v}))")
    return lines


def _linear_solve_lines(study):
    """Solve the condensed system A x_I = b with the solver chosen in the study."""
    sv = study["equation"].get("solver") or {}
    lin, pc = sv.get("linear", "solve"), sv.get("pc", "none")
    method, rtol = sv.get("method", "cg"), float(sv.get("rtol", 1e-8))
    pcx = {"build_pc_ilu": "build_pc_ilu(A)", "build_pc_diag": "build_pc_diag(A)", "build_pc_amgsa": "build_pc_amgsa(A)"}.get(pc)
    if lin == "petsc_solve_csr":
        return f"x[I] = petsc_solve_csr(A.tocsr(), b, ksp_type={method!r}, pc_type={sv.get('petsc_pc', 'ilu')!r}, rtol={rtol!r})"
    if lin in ("solver_iter_pcg", "solver_iter_krylov"):
        mx = f"M={pcx}, " if pcx else ""
        kr = "krylov=gmres, " if lin == "solver_iter_krylov" else ""      # scikit-fem's krylov default is CG
        return f"x[I] = solve(A, b, solver={lin}({kr}{mx}rtol={rtol!r}))"
    return "x[I] = solve(A, b)"


def _rom_solve_expr(study, A, b):
    """Reduced linear solve of A x = b: numpy (dense LU) or skrom.rom.rom_utils.solve_linear (PETSc / SciPy Krylov)."""
    rs = (study.get("rom") or {}).get("linear") or {}
    if rs.get("solver") == "solve_linear":
        return (f"solve_linear({A}, {b}, backend={rs.get('backend', 'auto')!r}, "
                f"method={rs.get('method', 'cg')!r}, rtol={float(rs.get('rtol', 1e-10))!r})")
    return f"np.linalg.solve({A}, {b})"


def _family_linear(study):
    return f'''
    # ------------------------------------------------------------ full-order solver
    def fom_solver(self, cls, param):
        p = self.assemble_kwargs(param)
        K = self.matrices(cls, p)["stiffness"]
        f = self.load(cls, p)
        A, b, x, I = condense(K, f, x=self.dirichlet_vector(param), I=self.free_dofs)
        {_linear_solve_lines(study)}
        return x

    # ------------------------------------------------------------ ROM: Galerkin with affine pre-projection
    def rom_solver(self, cls, param):
        """Galerkin on the free dofs; the Dirichlet values of mu are imposed through a = a_D + Z b."""
        p = self.assemble_kwargs(param)
        red = self.reduced_matrices(cls, p)
        Kr, Kref = red["stiffness"]
        g = self.reduced_load(cls, p) - Kref
        aD, Z = self.dirichlet_coordinates(cls, param)
        if Z is None:
            return {_rom_solve_expr(study, "Kr", "g")}
        return aD + Z @ {_rom_solve_expr(study, "Z.T @ Kr @ Z", "Z.T @ (g - Kr @ aD)")}

    # ------------------------------------------------------------ residual greedy (skrom.workflow.residual_greedy)
    greedy_norm = "stiffness"           # X = K(mu0); with the min-theta alpha(mu): ||e||_K0 <= ||r||_(K0^-1) / alpha(mu)

    def greedy_operator(self, cls, param, U=None):
        return self.matrices(cls, self.assemble_kwargs(param))["stiffness"]

    def greedy_residual(self, cls, param, U):
        """f - K u on the free dofs, for a full-space state u (zero for the full-order solution)."""
        p = self.assemble_kwargs(param)
        u = np.array(U, dtype=float).reshape(-1)
        D = self.dirichlet_boundary_dofs
        u[D] = self.dirichlet_vector(param)[D]
        r = self.load(cls, p) - self.matrices(cls, p)["stiffness"] @ u
        return np.asarray(r)[self.free_dofs][None, :]
'''


def _time_lines(study):
    tm = study["equation"].get("time") or {}
    t_end = float(tm.get("t_end", 1.0))
    n = int(tm.get("n_steps", 10))
    return t_end, n


def _family_transient(study):
    tm = study["equation"].get("time") or {}
    theta = float(tm.get("theta", 1.0))
    return f'''
    # ------------------------------------------------------------ full-order solver: theta method
    def fom_solver(self, cls, param):
        """M du/dt + K u = f(t); skrom theta_method (theta = {theta}), history (n_t, N) with t = 0."""
        p = self.assemble_kwargs(param)
        mats = self.matrices(cls, p)
        u_dir = self.dirichlet_vector(param)
        u0 = self.initial_vector(param)
        u0[self.dirichlet_boundary_dofs] = u_dir[self.dirichlet_boundary_dofs]
        lift = np.zeros(self.basis.N)
        lift[self.dirichlet_boundary_dofs] = u_dir[self.dirichlet_boundary_dofs]
        return theta_method(mats["mass"], mats["stiffness"], lambda t: self.load(cls, p, t), u0, DT, NT,
                            theta={theta}, free_dofs=self.free_dofs, u_dirichlet=lift)

    # ------------------------------------------------------------ ROM: Galerkin, same theta method on reduced matrices
    def rom_solver(self, cls, param):
        p = self.assemble_kwargs(param)
        red = self.reduced_matrices(cls, p)
        Mr, _ = red["mass"]
        Kr, Kref = red["stiffness"]
        u0 = self.initial_vector(param)
        u_dir = self.dirichlet_vector(param)
        u0[self.dirichlet_boundary_dofs] = u_dir[self.dirichlet_boundary_dofs]
        a0 = self.coordinates(cls, u0)
        aD, Z = self.dirichlet_coordinates(cls, param, u_dir)
        if Z is None:
            hist = theta_method(Mr, Kr, lambda t: self.reduced_load(cls, p, t) - Kref, a0, DT, NT, theta={theta})
            return hist.T
        # a = a_D + Z b: the Dirichlet values of mu stay fixed, b carries the free dofs
        fD = Kref + Kr @ aD
        hist = theta_method(Z.T @ Mr @ Z, Z.T @ Kr @ Z, lambda t: Z.T @ (self.reduced_load(cls, p, t) - fD),
                            Z.T @ (a0 - aD), DT, NT, theta={theta})
        return aD[:, None] + Z @ hist.T

    # ------------------------------------------------------------ residual greedy (skrom.workflow.residual_greedy)
    greedy_norm = "stiffness"           # X = K: with theta = 1 the estimate bounds the error in L2(0, T; K)

    def greedy_operator(self, cls, param, U=None):
        return self.matrices(cls, self.assemble_kwargs(param))["stiffness"]

    def greedy_residual(self, cls, param, U):
        """Theta-method residual of a full-space history (n_t, N), free dofs; row 0 is the initial-state mismatch."""
        p = self.assemble_kwargs(param)
        mats = self.matrices(cls, p)
        A = (mats["mass"] / DT + {theta} * mats["stiffness"]).tocsr()
        B = (mats["mass"] / DT - (1.0 - {theta}) * mats["stiffness"]).tocsr()
        H = np.array(U, dtype=float).reshape(NT, -1)
        D, free = self.dirichlet_boundary_dofs, self.free_dofs
        H[:, D] = self.dirichlet_vector(param)[D]
        u0 = self.initial_vector(param)
        u0[D] = H[0, D]
        out = np.zeros((NT, len(free)))
        out[0] = (mats["mass"] @ (u0 - H[0]) / DT)[free]
        f_prev = self.load(cls, p, 0.0)
        for n in range(NT - 1):
            f_next = self.load(cls, p, (n + 1) * DT)
            f = {theta} * f_next + (1.0 - {theta}) * f_prev
            out[n + 1] = (f + B @ H[n] - A @ H[n + 1])[free]
            f_prev = f_next
        return out
'''


def _dynamic_header(study):
    tm = study["equation"].get("time") or {}
    beta, gamma = float(tm.get("beta", 0.25)), float(tm.get("gamma", 0.5))
    if tm.get("scheme") == "wbz_alpha":
        return (f"from skrom.utils.dynamics.integrators import wbz_alpha as INTEGRATOR\n"
                f"INTEGRATOR_OPTIONS = dict(beta={beta!r}, gamma={gamma!r}, alpha_m={float(tm.get('alpha_m', 0.0))!r})\n")
    return (f"from skrom.utils.dynamics.integrators import newmark_with_damping as INTEGRATOR\n"
            f"INTEGRATOR_OPTIONS = dict(beta={beta!r}, gamma={gamma!r})\n")


def _family_dynamic(study):
    tm = study["equation"].get("time") or {}
    beta, gamma = float(tm.get("beta", 0.25)), float(tm.get("gamma", 0.5))
    am, bk = float(tm.get("rayleigh_mass", 0.0)), float(tm.get("rayleigh_stiffness", 0.0))
    return f'''
    # ------------------------------------------------------------ full-order solver: Newmark
    def damping(self, mats):
        """Rayleigh damping {am} M + {bk} K, plus any damping terms of the study."""
        C = {am} * mats["mass"] + {bk} * mats["stiffness"]
        return C + mats["damping"] if "damping" in mats else C

    def fom_solver(self, cls, param):
        """M u'' + C u' + K u = f(t); skrom newmark_with_damping (beta={beta}, gamma={gamma})."""
        p = self.assemble_kwargs(param)
        mats = self.matrices(cls, p)
        M, K = mats["mass"], mats["stiffness"]
        C = self.damping(mats)
        free, fixed = self.free_dofs, self.dirichlet_boundary_dofs
        u_dir = self.dirichlet_vector(param)
        lift = K[free][:, fixed] @ u_dir[fixed] if len(fixed) else 0.0
        force = lambda i, times: self.load(cls, p, times[i])[free] - lift
        u0 = self.initial_vector(param)
        U, _, _ = INTEGRATOR(M[free][:, free], C[free][:, free], K[free][:, free], force, TIMES,
                             u0[free], np.zeros(len(free)), **INTEGRATOR_OPTIONS)
        hist = np.tile(u_dir, (NT, 1))
        hist[:, free] = U.T
        return hist

    # ------------------------------------------------------------ ROM: Galerkin, Newmark on reduced matrices
    def rom_solver(self, cls, param):
        p = self.assemble_kwargs(param)
        red = self.reduced_matrices(cls, p)
        Mr, _ = red["mass"]
        Kr, Kref = red["stiffness"]
        Cr = {am} * Mr + {bk} * Kr + (red["damping"][0] if "damping" in red else 0.0)
        q0 = self.coordinates(cls, self.initial_vector(param))
        aD, Z = self.dirichlet_coordinates(cls, param)
        if Z is None:
            force = lambda i, times: self.reduced_load(cls, p, times[i]) - Kref
            Q, Qd, Qdd = INTEGRATOR(Mr, Cr, Kr, force, TIMES, q0, np.zeros(len(q0)), **INTEGRATOR_OPTIONS)
        else:                           # q = a_D + Z b: the Dirichlet values of mu stay fixed, b carries the free dofs
            fD = Kref + Kr @ aD
            force = lambda i, times: Z.T @ (self.reduced_load(cls, p, times[i]) - fD)
            b0 = Z.T @ (q0 - aD)
            B, Bd, Bdd = INTEGRATOR(Z.T @ Mr @ Z, Z.T @ Cr @ Z, Z.T @ Kr @ Z, force, TIMES, b0, np.zeros(len(b0)),
                                    **INTEGRATOR_OPTIONS)
            Q, Qd, Qdd = aD[:, None] + Z @ np.asarray(B), Z @ np.asarray(Bd), Z @ np.asarray(Bdd)
        cls._rom_rates = (np.asarray(Qd), np.asarray(Qdd))      # velocities and accelerations, for greedy_residual
        return Q

    # ------------------------------------------------------------ residual greedy (skrom.workflow.residual_greedy)
    def greedy_operator(self, cls, param, U=None):
        """The stiffness: the residual is the equation of motion, r = M e'' + C e' + K e for an error e."""
        return self.matrices(cls, self.assemble_kwargs(param))["stiffness"]

    greedy_rates_from_rom = True        # the residual needs velocities and accelerations: only the ROM returns them
    greedy_norm = "stiffness"           # X = K: an indicator here (no dissipation, so no bound of this form)

    def greedy_residual(self, cls, param, U):
        """Equation of motion f - M a - C v - K u at every stored time, free dofs, from the ROM's own rates."""
        p = self.assemble_kwargs(param)
        mats = self.matrices(cls, p)
        M, K = mats["mass"], mats["stiffness"]
        C = self.damping(mats)
        H = np.array(U, dtype=float).reshape(NT, -1)
        D, free = self.dirichlet_boundary_dofs, self.free_dofs
        H[:, D] = self.dirichlet_vector(param)[D]
        V = np.asarray(cls.V_sel)
        rates = getattr(cls, "_rom_rates", None)
        if V.shape[1] and rates is not None and np.shape(rates[0]) == (V.shape[1], NT):
            Vel, Acc = (V @ rates[0]).T, (V @ rates[1]).T
        else:
            Vel = Acc = np.zeros_like(H)
        out = np.zeros((NT, len(free)))
        for n in range(NT):
            out[n] = (self.load(cls, p, TIMES[n]) - M @ Acc[n] - C @ Vel[n] - K @ H[n])[free]
        return out
'''


def _family_eigen(study):
    eg = study["equation"].get("eigen") or {}
    k, mode, field = int(eg.get("n_eig", 1)), int(eg.get("mode", 0)), int(eg.get("normalize_field", 0))
    return f'''
    # ------------------------------------------------------------ eigenproblem K phi = lambda M phi
    def _normalize(self, u):
        """Scale so the largest entry of field {field} is +1 (fixes sign and size of the mode)."""
        idx = self.basis.split_indices()[{field}] if hasattr(self.basis.elem, "elems") else np.arange(self.basis.N)
        j = idx[np.argmax(np.abs(u[idx]))]
        return u / u[j]

    def fom_solver(self, cls, param):
        from skrom.utils.dynamics.eigen import solve_eigen
        p = self.assemble_kwargs(param)
        mats = self.matrices(cls, p)
        lam, modes = solve_eigen(mats["stiffness"], mats["mass"], k={max(k, mode + 1)}, free_dofs=self.free_dofs, sigma=0.0)
        i = {mode}
        u = np.asarray(modes)[:, i] if np.shape(modes)[0] == self.basis.N else np.asarray(modes)[i]
        if not hasattr(cls, "eigenvalues_fom") or cls.cur_itr == 0:
            cls.eigenvalues_fom = []
        cls.eigenvalues_fom.append(float(lam[i]))
        return self._normalize(u)

    def rom_solver(self, cls, param):
        from scipy.linalg import eigh
        p = self.assemble_kwargs(param)
        red = self.reduced_matrices(cls, p)
        if np.abs(cls._rom_ref).max(initial=0.0) > 0.0:
            # the mode is U a; a centred basis adds the reference to it and misses the mode's own direction
            raise ValueError("An eigen study needs the basis without centering: set Centering to 'none' (zero) "
                             "in the Basis panel and compute the basis again.")
        Kr, Mr = red["stiffness"][0], red["mass"][0]
        Z = cls._rom_split[0]
        if Z is not None:               # coordinates that keep the mode zero on the Dirichlet dofs
            Kr, Mr = Z.T @ Kr @ Z, Z.T @ Mr @ Z
        lam, vec = eigh(0.5 * (Kr + Kr.T), 0.5 * (Mr + Mr.T))
        a = vec[:, {mode}] if Z is None else Z @ vec[:, {mode}]
        U = np.asarray(cls.V_sel)
        u = U @ a
        idx = self.basis.split_indices()[{field}] if hasattr(self.basis.elem, "elems") else np.arange(self.basis.N)
        a = a / u[idx[np.argmax(np.abs(u[idx]))]]
        if not hasattr(cls, "eigenvalues_rom") or cls.cur_itr == 0:
            cls.eigenvalues_rom = []
        cls.eigenvalues_rom.append(float(lam[{mode}]))
        return a
'''


_FAMILY = {"eigen": _family_eigen, "linear": _family_linear, "transient": _family_transient, "dynamic": _family_dynamic}


def _greedy_affine(study):
    """Offline / online split of the greedy residual, for problems whose terms are all affine (assembled once) and
    whose Dirichlet (and initial) values do not depend on the parameters. The residual of a lifted ROM state is then
    P @ w: P (free dofs x m) is assembled once per basis, w (m) comes from theta(mu) and the reduced solution."""
    kind = study["equation"]["type"]
    if kind not in ("linear", "transient", "dynamic"):
        return "\n    greedy_affine = False\n"
    P = set(_pnames(study))
    ok = all(r[4] for r in _term_table(study))
    ok = ok and not any(_names(d.get("value") or "0") & P for d in study["equation"]["dirichlet"])
    if kind != "linear":
        ok = ok and not (_names(study["equation"].get("initial") or "0") & P)
    if not ok:
        return "\n    greedy_affine = False               # a term, Dirichlet or initial value depends on the parameters\n"
    tm = study["equation"].get("time") or {}
    theta = float(tm.get("theta", 1.0))
    am, bk = float(tm.get("rayleigh_mass", 0.0)), float(tm.get("rayleigh_stiffness", 0.0))
    common = r'''
    # ------------------------------------------------------------ residual greedy, affine fast path
    greedy_affine = True                # every term assembled once: residual norms independent of the mesh size

    def _greedy_u0(self):
        u0 = self.initial_vector(np.zeros(len(PARAMETER_NAMES)))
        D = self.dirichlet_boundary_dofs
        u0[D] = self.dirichlet_vector(np.zeros(len(PARAMETER_NAMES)))[D]
        return u0

    def greedy_affine_parts(self, cls, ref, V):
        """Columns of P, term by term (same order as greedy_affine_rows), on the free dofs."""
        T = self.fom_operators(cls)
        free = self.free_dofs
        ref = np.asarray(ref, dtype=float).reshape(-1)
        V = np.asarray(V, dtype=float)
        cols = []
        for name, kind, where, once, role, tdep in TERMS:
            if kind == "linear":
                cols.append(np.asarray(T[name], dtype=float).ravel()[free][:, None])
                continue
            A = _ensure_csr(T[name])
            if role == "stiffness":
                cols += [(A @ ref)[free][:, None], (A @ V)[free]]
            elif role == "mass":
                cols += MASS_COLS
            else:
                cols.append((A @ V)[free])
        return np.hstack(cols)
'''
    if kind == "linear":
        common = common.replace("cols += MASS_COLS", "cols.append((A @ V)[free])")
        rows = r'''
    def greedy_affine_rows(self, cls, param, red, r):
        """Coefficients w of each residual row (1 x m), and the reduced states (1 x r)."""
        p = self.assemble_kwargs(param)
        th = self.coefficients(p)
        a = np.asarray(red, dtype=float).reshape(-1)
        w = []
        for name, kind, where, once, role, tdep in TERMS:
            c = float(th[name])
            if kind == "linear":
                w.append([c])
            elif role == "stiffness":
                w += [[-c], -c * a]
            else:
                w.append(np.zeros(r))
        return np.concatenate(w)[None, :], a[None, :]
'''
    elif kind == "transient":
        common = common.replace("cols += MASS_COLS", "cols += [(A @ (self._greedy_u0() - ref))[free][:, None], (A @ V)[free]]")
        rows = r'''
    def greedy_affine_rows(self, cls, param, red, r):
        """Theta-method rows (row 0: initial-state mismatch), as greedy_residual, and the reduced states (n_t x r)."""
        p = self.assemble_kwargs(param)
        th = self.coefficients(p)
        thl = [self.coefficients(p, n * DT) for n in range(NT)]
        Q = np.asarray(red, dtype=float).reshape(r, NT).T
        W = []
        for n in range(NT):
            w = []
            for name, kind, where, once, role, tdep in TERMS:
                c = float(th[name])
                if kind == "linear":
                    w.append([0.0 if n == 0 else THETA_ * float(thl[n][name]) + (1.0 - THETA_) * float(thl[n - 1][name])])
                elif role == "stiffness":
                    w += [[0.0], np.zeros(r)] if n == 0 else [[-c], -c * (THETA_ * Q[n] + (1.0 - THETA_) * Q[n - 1])]
                elif role == "mass":
                    w += [[c / DT], -c / DT * Q[0]] if n == 0 else [[0.0], -c / DT * (Q[n] - Q[n - 1])]
                else:
                    w.append(np.zeros(r))
            W.append(np.concatenate(w))
        return np.asarray(W), Q
'''.replace("THETA_", repr(theta))
    else:
        common = common.replace("cols += MASS_COLS", "cols.append((A @ V)[free])")
        rows = r'''
    def greedy_affine_rows(self, cls, param, red, r):
        """Equation-of-motion rows f - M a - C v - K u at every stored time (C = am M + bk K + damping terms),
        from the ROM's own rates, and the reduced states (n_t x r)."""
        p = self.assemble_kwargs(param)
        th = self.coefficients(p)
        Q = np.asarray(red, dtype=float).reshape(r, NT).T
        Qd, Qdd = (np.asarray(x, dtype=float).reshape(r, NT).T for x in cls._rom_rates)
        W = []
        for n in range(NT):
            thl = self.coefficients(p, TIMES[n])
            w = []
            for name, kind, where, once, role, tdep in TERMS:
                c = float(th[name])
                if kind == "linear":
                    w.append([float(thl[name])])
                elif role == "stiffness":
                    w += [[-c], -c * (Q[n] + BK_ * Qd[n])]
                elif role == "mass":
                    w.append(-c * (Qdd[n] + AM_ * Qd[n]))
                else:
                    w.append(-c * Qd[n])
            W.append(np.concatenate(w))
        return np.asarray(W), Q
'''.replace("AM_", repr(am)).replace("BK_", repr(bk))
    return common + rows


_DIRICHLET_SPLIT = '''
from skrom.rom.problem_mixins import dirichlet_split as _dirichlet_split  # noqa: F401
'''


def render_problem(study):
    eq = study["equation"]
    kind = eq["type"]
    rows = _term_table(study)
    P = _pnames(study)
    coef_lines = [f"{n} = p[{n!r}]" for n in P] + ["return {"] + [f"    {r[0]!r}: {r[3]}," for r in rows] + ["}"]
    terms_txt = ",\n".join(f"    ({r[0]!r}, {r[1]!r}, {r[2]!r}, {r[4]}, {r[5]!r}, {r[6]})" for r in rows)
    dv = _dirichlet_values(study)
    time_block = ""
    if kind in ("transient", "dynamic"):
        t_end, n = _time_lines(study)
        time_block = f"\nT_END = {t_end!r}\nNT = {n + 1}                      # stored states, t = 0 included\nTIMES = np.linspace(0.0, T_END, NT)\nDT = T_END / (NT - 1)\n"
    extra_imports = {"transient": "from skrom.utils.dynamics.integrators import theta_method\n",
                     "dynamic": _dynamic_header(study)}.get(kind, "")
    return f'''{_header(study, "Problem definition")}import os

import numpy as np
from scipy.sparse.linalg import gmres  # noqa: F401
from skfem import asm, build_pc_diag, build_pc_ilu, condense, solve, solver_iter_krylov, solver_iter_pcg  # noqa: F401
from skrom.fom.fem_utils import build_pc_amgsa, load_domain, petsc_solve_csr  # noqa: F401
from skrom.rom.rom_utils import _ensure_csr, solve_linear  # noqa: F401
from skrom.problem_classes.masterclass import register_problem, Problem
{extra_imports}from properties import *  # noqa: F401,F403

PROBLEM_NAME = os.path.basename(os.path.dirname(__file__))
PARAMETER_NAMES = {P!r}
{time_block}
# (form, bilinear | linear, basis, assembled once?, role, uses t?)
TERMS = [
{terms_txt}
]
{_DIRICHLET_SPLIT}

@register_problem(PROBLEM_NAME)
class StudioProblem(Problem):
    """{study["title"]} ({FAMILIES.get(kind, kind)})."""

    def domain(self):
        from domain import domain_
        return domain_()

    def bilinear_forms(self):
        import bilinear_forms
        return bilinear_forms.FORMS

    def linear_forms(self):
        import linear_forms
        return linear_forms.FORMS

    def properties(self):
        return []

    def parameters(self, n_samples):
        from params import parameters
        return parameters(n_samples)

    def assemble_kwargs(self, param):
        return dict(zip(PARAMETER_NAMES, np.asarray(param, dtype=float).ravel().tolist()))

    def coefficients(self, p, t=0.0):
        """theta_i(mu, t) for every term, from the study's coefficient expressions."""
{_indent(chr(10).join(coef_lines), 8)}

    def dirichlet_vector(self, param):
        p = self.assemble_kwargs(param)
        u = self.basis.zeros()
{_indent(chr(10).join(dv) if dv else "pass", 8)}
        return u

    def initial_vector(self, param):
        p = self.assemble_kwargs(param)
{_indent(chr(10).join(_initial_values(study)), 8)}
        return u

    # ------------------------------------------------------------ assembly (scikit-fem)
    def _form(self, name):
        import bilinear_forms
        import linear_forms
        return getattr(bilinear_forms, name, None) or getattr(linear_forms, name)

    def _basis(self, where):
        if where == "basis":
            return self.basis
        attr, key = where.split("[", 1)
        return getattr(self, attr)[key.rstrip("]").strip("'")]

    def fom_operators(self, cls):
        """Assemble every term without parameters once per run (kept on cls, so sample 0 fills the cache)."""
        if not hasattr(cls, "_terms") or not hasattr(self, "free_dofs"):
            load_domain(self)
            cls._terms = {{name: asm(self._form(name), self._basis(where))
                          for name, kind, where, once, role, tdep in TERMS if once}}
        return cls._terms

    def matrices(self, cls, p):
        """Bilinear terms summed by role: {{"stiffness": K, "mass": M, "damping": C}}."""
        terms = self.fom_operators(cls)
        theta = self.coefficients(p)
        out = {{}}
        for name, kind, where, once, role, tdep in TERMS:
            if kind == "bilinear":
                block = terms[name] if once else asm(self._form(name), self._basis(where), **p)
                out[role] = out[role] + theta[name] * block if role in out else theta[name] * block
        return out

    def load(self, cls, p, t=0.0):
        """Sum of the linear terms at time t."""
        terms = self.fom_operators(cls)
        theta = self.coefficients(p, t)
        f = np.zeros(self.basis.N)
        for name, kind, where, once, role, tdep in TERMS:
            if kind == "linear":
                if once:
                    block = terms[name]
                else:
                    block = asm(self._form(name), self._basis(where), **dict(p, t=t) if tdep else p)
                f = f + theta[name] * np.asarray(block).ravel()
        return f

    def greedy_alpha(self, param, param0):
        """Min-theta lower bound of the coercivity of K(mu) relative to K(mu0): min over the stiffness terms of
        theta_q(mu) / theta_q(mu0). Valid when every stiffness term is affine with a positive coefficient; None otherwise."""
        th, th0 = self.coefficients(self.assemble_kwargs(param)), self.coefficients(self.assemble_kwargs(param0))
        ratios = []
        for name, kind, where, once, role, tdep in TERMS:
            if kind != "bilinear" or role != "stiffness":
                continue
            a, b = np.asarray(th[name], dtype=float), np.asarray(th0[name], dtype=float)
            if not once or a.size != 1 or b.size != 1 or float(a) <= 0 or float(b) <= 0:
                return None
            ratios.append(float(a) / float(b))
        return min(ratios) if ratios else None

    # ------------------------------------------------------------ projection onto the reduced basis
    def reduced_operators(self, cls):
        """Project the parameter-free terms once: W^T A U, W^T A u_ref, W^T f. W is U with the Dirichlet rows set to
        zero, so the reduced equations are those of the free dofs (the Dirichlet rows of A hold reactions)."""
        self.fom_operators(cls)
        U = np.asarray(cls.V_sel, dtype=float)
        ref = np.asarray(cls.train_ref, dtype=float)
        ref = ref.reshape(-1, ref.shape[-1])[0] if ref.ndim > 1 else ref
        cls._rom_ref = ref
        W = U.copy()
        W[self.dirichlet_boundary_dofs] = 0.0
        cls._rom_W = W
        cls._rom_split = _dirichlet_split(U, self.dirichlet_boundary_dofs)
        cls._rom_gram = U.T @ U
        cls._rom_terms = {{}}
        for name, kind, where, once, role, tdep in TERMS:
            if not once:
                continue
            block = cls._terms[name]
            if kind == "bilinear":
                A = _ensure_csr(block)
                cls._rom_terms[name] = (W.T @ (A @ U), W.T @ (A @ ref))
            else:
                cls._rom_terms[name] = W.T @ np.asarray(block).ravel()

    def coordinates(self, cls, u):
        """Least-squares reduced coordinates of a full state: exact for any full-rank basis (also an FE-weighted one)."""
        return np.linalg.solve(cls._rom_gram, np.asarray(cls.V_sel).T @ (np.asarray(u, dtype=float) - cls._rom_ref))

    def dirichlet_coordinates(self, cls, param, u_dir=None):
        """(a_D, Z) with reduced coordinates a = a_D + Z b: U a_D + u_ref carries the Dirichlet values of mu
        (U[D] a_D = u_D(mu) - u_ref[D]) and Z spans the coordinates that leave them unchanged (U[D] Z = 0).
        (0, None) when U is zero on the Dirichlet dofs (same values in every training run): plain Galerkin."""
        Z, Cp = cls._rom_split
        if Z is None:
            return np.zeros(np.shape(cls.V_sel)[1]), None
        D = self.dirichlet_boundary_dofs
        u_dir = self.dirichlet_vector(param) if u_dir is None else u_dir
        return Cp @ (np.asarray(u_dir, dtype=float)[D] - cls._rom_ref[D]), Z

    def reduced_matrices(self, cls, p):
        """{{role: (sum theta W^T A U, sum theta W^T A u_ref)}}."""
        key = (id(cls.V_sel), np.shape(cls.V_sel), id(cls.train_ref))
        if getattr(cls, "_rom_key", None) != key:      # new basis (e.g. greedy / RomQuery.set_basis): project again
            self.reduced_operators(cls)
            cls._rom_key = key
        U = np.asarray(cls.V_sel)
        theta = self.coefficients(p)
        out = {{}}
        for name, kind, where, once, role, tdep in TERMS:
            if kind != "bilinear":
                continue
            if once:
                Ar, Aref = cls._rom_terms[name]
            else:
                A = _ensure_csr(asm(self._form(name), self._basis(where), **p))
                Ar, Aref = cls._rom_W.T @ (A @ U), cls._rom_W.T @ (A @ cls._rom_ref)
            prev = out.get(role, (0.0, 0.0))
            out[role] = (prev[0] + theta[name] * Ar, prev[1] + theta[name] * Aref)
        return out

    def reduced_load(self, cls, p, t=0.0):
        W = cls._rom_W
        theta = self.coefficients(p, t)
        g = np.zeros(W.shape[1])
        for name, kind, where, once, role, tdep in TERMS:
            if kind != "linear":
                continue
            if once:
                g = g + theta[name] * cls._rom_terms[name]
            else:
                block = asm(self._form(name), self._basis(where), **dict(p, t=t) if tdep else p)
                g = g + theta[name] * (W.T @ np.asarray(block).ravel())
        return g
{_FAMILY[kind](study)}{_greedy_affine(study)}{_hyper_stubs(study)}'''


def _hyper_stubs(study, implemented=()):
    out = []
    for m in ("deim", "ecsw", "ecm"):
        if m in implemented:
            continue
        out += ["", f"    def hyper_rom_solver_{m}(self, *args, **kwargs):",
                f"        raise NotImplementedError(\"{m.upper()} is not set up for this study (Hyper-reduction node).\")"]
    return "\n".join(out) + "\n"


# ----------------------------------------------------------------- nonlinear (Newton) family
_INSIDE = '''

def _inside(w, name):
    """Element mask of a domain at the quadrature points (respects hyper-reduction elem_indices)."""
    mask = dict(w["domains"])[name]
    idx = w.get("elem_indices")
    if idx is not None:
        mask = mask[np.asarray(idx)]
    return np.asarray(mask, dtype=bool)[:, None]
'''


def _nl_names(study):
    """Unknowns of a nonlinear form: (fields, tests, trial increments, name of the form data argument).
    One scalar or vector unknown: ([], ["v"], ["du"], "w"), the state is u (uprev before the step). Several
    unknowns (element.fields, ElementComposite): each field by its name (and <field>prev), tests element.tests or
    <field>_t, Jacobian increments d<field>; the data argument becomes w_ when a field is called w."""
    el = study["element"]
    fields = list(el.get("fields") or [])
    if not fields:
        return [], ["v"], ["du"], "w"
    tests = list(el.get("tests") or [f + "_t" for f in fields])
    trials = ["d" + f for f in fields]
    return fields, tests, trials, ("w_" if "w" in fields + tests + trials else "w")


def _nl_sig(study, kind):
    """Arguments of a nonlinear residual (kind "linear") or Jacobian (kind "bilinear") form."""
    _, tests, trials, W = _nl_names(study)
    return ", ".join((trials if kind == "bilinear" else []) + tests + [W])


TIME_TYPES = ("nonlinear_transient", "nonlinear_dynamic")      # nonlinear families whose forms may read t


def _nl_body(study, integrand, state="u"):
    used = _names(integrand)
    fields, _, _, W = _nl_names(study)
    lines = []
    if state == "u":
        if fields:
            lines += [f"{f} = {W}[{f!r}]" for f in fields if f in used]
            lines += [f"{f}prev = {W}[{f + 'prev'!r}]" for f in fields if f + "prev" in used]
        else:
            lines.append(f"u = {W}['u']")
    if "uprev" in used and not fields:
        lines.append(f"uprev = {W}['uprev']")
    if "dt" in used:
        lines.append(f"dt = {W}['dt']")
    if "t" in used and study["equation"]["type"] in TIME_TYPES:
        lines.append(f"t = {W}['t']")
    if "theta" in used and study["equation"]["type"] == "nonlinear_transient":
        lines.append(f"theta = {W}['theta']")
    if "lf" in used:
        lines.append(f"lf = {W}['lf']")
    if "x" in used:
        lines.append(f"x = {W}.x")
    for p in _pnames(study):
        if p in used:
            lines.append(f"{p} = {W}[{p!r}]")
    if "inside" in used:
        lines.append(f"inside = lambda name: _inside({W}, name)")
    lines += _returning(integrand)
    return lines


def _nonlinear_part(study):
    """(residual, Jacobian) of the nonlinear part of R, when the study separates it (equation.nonlinear_residual and
    equation.nonlinear_jacobian); ("", "") otherwise. ECSW / ECM then sample only this part, and the rest of R,
    which must be affine in the state, is projected once."""
    eq = study["equation"]
    r, j = (eq.get("nonlinear_residual") or "").strip(), (eq.get("nonlinear_jacobian") or "").strip()
    if bool(r) != bool(j):
        raise ValueError("Give both the nonlinear part of the residual and its Jacobian, or neither.")
    if r and (eq.get("energy") or "").strip():
        raise ValueError("An energy-form study cannot separate a nonlinear part; leave it empty.")
    return r, j


def render_forms_nonlinear(study, kind):
    eq = study["equation"]
    energy = (eq.get("energy") or "").strip()
    if energy:
        if eq.get("boundary_terms"):
            raise ValueError("Boundary integrals for nonlinear equations require a residual and Jacobian.")
        if kind == "bilinear":
            return (_header(study, "Energy form (also the tangent)") + "from linear_forms import E\n\nFORMS = [E]\n")
        out = [_header(study, "Energy form; scikit-fem autodiff gives the residual and the tangent"),
               "import numpy as np", "from skfem.autodiff import NonlinearForm", "from skfem.autodiff.helpers import *  # noqa: F401,F403",
               "from properties import *  # noqa: F401,F403", _INSIDE, "", "@NonlinearForm(hessian=True)", "def E(u, w):",
               "    \"\"\"Stored energy Psi(u); its first and second variations are assembled by scikit-fem.\"\"\""]
        out += ["    " + l for l in _nl_body(study, energy, state=None)]
        out += ["", "FORMS = [E]"]
        return "\n".join(out) + "\n"
    if kind == "linear":
        out = [_header(study, "Residual form"), "import numpy as np", "from skfem import LinearForm",
               "from skfem.helpers import *  # noqa: F401,F403", "from properties import *  # noqa: F401,F403", _INSIDE,
               "", "@LinearForm", f"def R({_nl_sig(study, 'linear')}):", "    \"\"\"Residual <R(u), v>.\"\"\""]
        out += ["    " + l for l in _nl_body(study, eq["residual"])]
        extra = []
        deim_term = (eq.get("deim_form") or "").strip() or _nonlinear_part(study)[0]
        if deim_term and eq["type"] == "nonlinear":
            out += ["", "", "@LinearForm", f"def deim_snapshot({_nl_sig(study, 'linear')}):", "    \"\"\"Nonlinear term sampled by DEIM.\"\"\""]
            out += ["    " + l for l in _nl_body(study, deim_term)]
            extra = ["deim_snapshot"]
        if eq["type"] == "nonlinear_dynamic" and (eq.get("load") or "").strip():
            out += ["", "", "@LinearForm", f"def LOAD({_nl_sig(study, 'linear')}):",
                    "    \"\"\"External load f(t): the equation is M u'' + C u' + r(u) = f(t).\"\"\""]
            out += ["    " + l for l in _nl_body(study, eq["load"], state=None)]
        if _nonlinear_part(study)[0]:
            out += ["", "", "@LinearForm", f"def R_nonlinear({_nl_sig(study, 'linear')}):",
                    "    \"\"\"Nonlinear part of R, sampled by ECSW / ECM; R - R_nonlinear is projected once.\"\"\""]
            out += ["    " + l for l in _nl_body(study, _nonlinear_part(study)[0])]
        out += ["", f"FORMS = [{', '.join(['R'] + extra)}]"]
    else:
        out = [_header(study, "Jacobian form"), "import numpy as np", "from skfem import BilinearForm",
               "from skfem.helpers import *  # noqa: F401,F403", "from properties import *  # noqa: F401,F403",
               "from linear_forms import _inside  # noqa: F401", "", "", "@BilinearForm", f"def J({_nl_sig(study, 'bilinear')}):",
               "    \"\"\"Jacobian <R'(u) du, v>.\"\"\""]
        out += ["    " + l for l in _nl_body(study, eq["jacobian"])]
        if _nonlinear_part(study)[1]:
            out += ["", "", "@BilinearForm", f"def J_nonlinear({_nl_sig(study, 'bilinear')}):", "    \"\"\"Jacobian of R_nonlinear.\"\"\""]
            out += ["    " + l for l in _nl_body(study, _nonlinear_part(study)[1])]
        if eq["type"] == "nonlinear_dynamic":
            out += ["", "", "@BilinearForm", f"def MASS({_nl_sig(study, 'bilinear')}):",
                    "    \"\"\"Mass (inertia) form: M u'' in the equation of motion.\"\"\""]
            out += ["    " + l for l in _nl_body(study, eq.get("mass") or "0.0 * du * v", state=None)]
        out += ["", "FORMS = [J]"]
    if eq["type"] in ("nonlinear", "nonlinear_transient"):
        form, decorator, args, key = ("R", "LinearForm", _nl_sig(study, "linear"), "residual") if kind == "linear" else (
            "J", "BilinearForm", _nl_sig(study, "bilinear"), "jacobian")
        boundary_forms = []
        for index, term in enumerate(eq.get("boundary_terms", [])):
            expression = term.get(key)
            if expression:
                name = f"{form}_boundary_{index}"
                out += ["", f"@{decorator}", f"def {name}({args}):"]
                out += ["    " + line for line in _nl_body(study, expression)]
                boundary_forms.append(f"({term['boundary']!r}, {name})")
        out += ["", f"BOUNDARY_FORMS = [{', '.join(boundary_forms)}]"]
    return "\n".join(out) + "\n"


def _opts(d, keys):
    """Keyword options of a study block as a dict literal (only the keys the study sets)."""
    def num(v):                 # the editor keeps "1e-3" as text (it would display as 0.001): pass a number on
        if isinstance(v, str):
            try:
                f = float(v)
                return int(f) if f.is_integer() and "." not in v and "e" not in v.lower() else f
            except ValueError:
                return v
        return v
    return repr({k: num(d[k]) for k in keys if d.get(k) is not None and d.get(k) != ""})


def render_problem_nonlinear(study):
    eq, rom = study["equation"], study["rom"]
    P = _pnames(study)
    nt = eq.get("newton") or {}
    rn = rom.get("newton") or {}
    cont = eq.get("continuation") or {}
    energy = bool((eq.get("energy") or "").strip())
    keys = ["tol", "maxit", "alpha", "damp_freq", "linear_backend", "linear_method", "linear_rtol", "petsc_pc", "ksp_type"]
    ckeys = ["tol", "maxit", "linear_backend", "linear_method", "linear_rtol", "petsc_pc", "backtrack_factor", "max_backtracks"]
    rkeys = ["tol", "maxit", "alpha", "damp_freq", "linear_backend", "linear_method", "linear_rtol", "petsc_pc",
             "line_search", "max_backtracks", "backtrack_factor"]
    dv = _dirichlet_values(study)
    has_domains = bool(study["domains"])
    has_boundary_forms = bool(eq.get("boundary_terms"))
    if energy:
        fom_ops = '''    def tangent_residual(self, u, param, lf=1.0):
        """Tangent and residual from the energy (scikit-fem autodiff)."""
        K, rhs = self.E.assemble(self.basis, **self.assemble_kwargs(np.asarray(u), param, lf))
        return K, -np.asarray(rhs)

    def fom_jacobian(self, u, param):
        return self.tangent_residual(u, param)[0]

    def fom_residual(self, u, param):
        return self.tangent_residual(u, param)[1]
'''
        setup = '''            self.E = self.linear_forms()[0]'''
        mixins = "LiftedGalerkinROM, EnergyECMHyperROM"
        deim_hook = ""
        state_key = "x"
    else:
        fom_ops = '''    def assemble_form(self, form, boundary_forms, u, param, lf=1.0):
        kw = self.assemble_kwargs(self.basis.interpolate(u), param, lf)
        result = asm(form, self.basis, **kw)
        for name, boundary_form in boundary_forms:
            basis = self.facet_bases[name]
            kw = self.assemble_kwargs(basis.interpolate(u), param, lf)
            result = result + asm(boundary_form, basis, **kw)
        return result

    def tangent_residual(self, u, param, lf=1.0):
        return (self.assemble_form(self.J, self.boundary_jacobians, u, param, lf),
                self.assemble_form(self.R, self.boundary_residuals, u, param, lf))

    def fom_jacobian(self, u, param):
        return self.assemble_form(self.J, self.boundary_jacobians, u, param)

    def fom_residual(self, u, param):
        return self.assemble_form(self.R, self.boundary_residuals, u, param)

    def fom_rhs(self, u, param):
        """Nonlinear term sampled by DEIM (compute_nonlinear_snapshots)."""
        import linear_forms
        form = getattr(linear_forms, "deim_snapshot", self.R)
        return asm(form, self.basis, **self.assemble_kwargs(self.basis.interpolate(u), param))
'''
        setup = '''            self.R = self.linear_forms()[0]
            self.J = self.bilinear_forms()[0]
            from linear_forms import BOUNDARY_FORMS as boundary_residuals
            from bilinear_forms import BOUNDARY_FORMS as boundary_jacobians
            self.boundary_residuals = boundary_residuals
            self.boundary_jacobians = boundary_jacobians
            import bilinear_forms, linear_forms
            self.R_nonlinear, self.J_nonlinear, self.R_rest, self.J_rest = split_forms(
                self.R, self.J, getattr(linear_forms, "R_nonlinear", None), getattr(bilinear_forms, "J_nonlinear", None))'''
        mixins = "LiftedGalerkinROM, SampledResidualHyperROM"
        deim_hook = '''
    def deim_form(self):
        """The term DEIM samples (linear_forms.deim_snapshot)."""
        import linear_forms
        return linear_forms.deim_snapshot
'''
        state_key = "u"
    if cont:
        merit = bool(cont.get("merit"))
        fom_solve = f'''        def prepare(u, lf, param):
            u = np.array(u, dtype=float)
            D = self.dirichlet_boundary_dofs
            u[D] = self.dirichlet_vector(param, lf)[D]
            return u

        def step(u, lf, param):
            K, R = self.tangent_residual(u, param, lf)
            f = self.free_dofs
            return NewtonLinearSystem(K[f][:, f], -np.asarray(R)[f], solution_indices=f)

        def merit(u, lf, param):
            r = np.asarray(self.tangent_residual(u, param, lf)[1])[self.free_dofs]
            return float(np.linalg.norm(r)) if np.all(np.isfinite(r)) else np.inf

        return solve_newton_continuation(step, self.initial_guess(param), param, prepare_step_fn=prepare,
                                         merit_fn={"merit" if merit else "None"}, nsteps={int(cont.get("steps", 10))},
                                         verbose=False, **{_opts({**nt, **cont}, ckeys)})'''
    else:
        fom_solve = '''        D = np.asarray(self.dirichlet_boundary_dofs)
        values = self.dirichlet_vector(param)[D]
        return solve_fom_newton(self.fom_jacobian, self.fom_residual, self.initial_guess(param), D, values, param,
                                rhs_args=(param,), **NEWTON_OPTIONS)'''
    # energy form: ECM on the energy only; DEIM needs the term it samples (equation.deim_form)
    implemented = ("ecm",) if energy else ("ecsw", "ecm") + (
        ("deim",) if (eq.get("deim_form") or "").strip() or _nonlinear_part(study)[0] else ())
    hyper_solvers = "".join(f"\n    def hyper_rom_solver_{m}(self, cls, param):\n        return self._hyper_solve(cls, param, {m!r})\n"
                            for m in ("ecsw", "ecm", "deim") if m in implemented)
    hyper_solvers += _hyper_stubs(study, implemented=implemented + ("gnat",)).replace(
        "is not set up for this study (Hyper-reduction node).",
        "is not available for this study: " + ("an energy-form study uses ECM." if energy else
                                                "DEIM samples the DEIM term (equation.deim_form); set it first."))
    return f'''{_header(study, "Problem definition")}import os

import numpy as np
from skfem import LinearForm, asm
from skrom.fom.fem_utils import load_domain
from skrom.problem_classes.masterclass import register_problem, Problem
from skrom.rom import create_hyperreduced_bilinear_form, create_hyperreduced_linear_form, create_hyperreduced_nonlinear_form  # noqa: F401
from skrom.rom.linear_part import linear_rest_operator, split_forms  # noqa: F401
from skrom.rom.problem_mixins import EnergyECMHyperROM, LiftedGalerkinROM, SampledResidualHyperROM  # noqa: F401
from skrom.rom.rom_utils import reconstruct_solution  # noqa: F401
from skrom.utils import NewtonLinearSystem, solve_fom_newton, solve_newton_continuation, solve_rom_newton  # noqa: F401
from properties import *  # noqa: F401,F403

PROBLEM_NAME = os.path.basename(os.path.dirname(__file__))
PARAMETER_NAMES = {P!r}
NEWTON_OPTIONS = dict({_opts(nt, keys)}, verbose=True)
ROM_NEWTON_OPTIONS = dict({_opts(rn, rkeys)}, verbose=False)
ROM_START = {rom.get("start", "reference")!r}          # "reference" (zero reduced coordinates) or "nearest" training snapshot
STATE = {state_key!r}                                   # keyword under which the state reaches the forms
FIELDS = {_nl_names(study)[0]!r}                       # several unknowns: one keyword per field
{_DIRICHLET_SPLIT}

@register_problem(PROBLEM_NAME)
class StudioProblem({mixins}, Problem):
    """{study["title"]} (stationary, nonlinear{", load continuation" if cont else ""}{", energy form" if energy else ""}).
    Galerkin and hyper-reduced ROMs: skrom.rom.problem_mixins."""

    has_nonlinear_boundary_forms = {has_boundary_forms!r}
    rom_start_mode = ROM_START
    rom_newton_options = ROM_NEWTON_OPTIONS

    def domain(self):
        from domain import domain_
        return domain_()

    def bilinear_forms(self):
        import bilinear_forms
        return bilinear_forms.FORMS

    def linear_forms(self):
        import linear_forms
        return linear_forms.FORMS

    def properties(self):
        return []

    def parameters(self, n_samples):
        from params import parameters
        return parameters(n_samples)

    def params(self, param):
        return dict(zip(PARAMETER_NAMES, np.asarray(param, dtype=float).ravel().tolist()))

    def form_kwargs(self, param, lf=1.0):
        """Parameters, load factor lf{" and domain masks" if has_domains else ""}."""
        kw = self.params(param)
        kw["lf"] = float(lf)
{"        kw['domains'] = tuple(getattr(self, 'domains', {}).items())" if has_domains else ""}
        return kw

    def assemble_kwargs(self, u, param, lf=1.0):
        """Form arguments: the state (dof vector or interpolated field; one per field for several unknowns) plus
        form_kwargs."""
        kw = self.form_kwargs(param, lf)
        if FIELDS and isinstance(u, tuple):
            kw.update(zip(FIELDS, u))
        else:
            kw[STATE] = u
        return kw

    def dirichlet_vector(self, param, lf=1.0):
        p = self.params(param)
        u = self.basis.zeros()
{_indent(chr(10).join(dv) if dv else "pass", 8)}
        return u

    def initial_guess(self, param):
        p = self.params(param)
{_indent(chr(10).join(_initial_values(study, "initial_guess")), 8)}
        return u

    def _setup(self):
        if not hasattr(self, "free_dofs"):
            load_domain(self)
{setup}

{fom_ops}
    # ------------------------------------------------------------ full-order solve
    def fom_solver(self, cls, param):
        self._setup()
{fom_solve}

    # ------------------------------------------------------------ residual greedy (skrom.workflow.residual_greedy)
    def greedy_operator(self, cls, param, U=None):
        """Tangent at the state U (a full-order solution), or at the initial guess."""
        self._setup()
        u = np.array(self.initial_guess(param) if U is None else U, dtype=float).reshape(-1)
        D = self.dirichlet_boundary_dofs
        u[D] = self.dirichlet_vector(param)[D]
        return self.tangent_residual(u, param)[0]

    def greedy_residual(self, cls, param, U):
        """Newton residual R(u) on the free dofs (zero at the full-order solution)."""
        self._setup()
        u = np.array(U, dtype=float).reshape(-1)
        D = self.dirichlet_boundary_dofs
        u[D] = self.dirichlet_vector(param)[D]
        return np.asarray(self.tangent_residual(u, param)[1])[self.free_dofs][None, :]

{deim_hook}{hyper_solvers}'''



# ----------------------------------------------------------------- nonlinear, time dependent (implicit Euler + Newton, GNAT)
def render_problem_nonlinear_transient(study):
    eq, rom = study["equation"], study["rom"]
    P = _pnames(study)
    tm = eq.get("time") or {}
    t_end = float(tm.get("t_end", 1.0))
    if tm.get("dt"):
        dt = float(tm["dt"])
        nt = int(round(t_end / dt)) + 1
    else:
        nt = int(tm.get("n_steps", 10)) + 1
        dt = t_end / (nt - 1)
    nw = eq.get("newton") or {}
    tol, maxit = float(nw.get("tol", 1e-10)), int(nw.get("maxit", 20))
    dv = _dirichlet_values(study)
    has_domains = bool(study["domains"])
    has_boundary_forms = bool(eq.get("boundary_terms"))
    definitions = _definition_names(study)
    has_cubature = has_boundary_forms and "make_boundary_cubature" in definitions
    has_mass_correction = "transient_mass_correction" in definitions
    mass_setup = ("\n            self.mass_correction = transient_mass_correction(self.basis, DT)"
                  if has_mass_correction else "")
    cubature = '''
    def boundary_cubature(self):
        self._setup()
        return make_boundary_cubature(self, TIMES, THETA)

    def _greedy_boundary_adapter(self):
        if not hasattr(self, "_greedy_cubature"):
            self._greedy_cubature = self.boundary_cubature()
        return self._greedy_cubature

    def greedy_rom_solver(self, cls, param):
        basis = cls.V_sel
        if getattr(self, "_greedy_basis", None) is not basis:
            self._rom_setup(cls)
            adapter = self._greedy_boundary_adapter()
            self._greedy_solve = adapter.reduced_solver(basis, self.u_ref, None, tol=TOL, maxit=MAXIT)
            self._greedy_basis = basis
        return self._greedy_solve(param, self.initial_vector(param))

    def _hyper_boundary_solve(self, cls, param):
        data = cls.hyperreduction_data
        if getattr(self, "_cubature_data", None) is not data:
            self._rom_setup(cls)
            self._cubature_solve = self.boundary_cubature().reduced_solver(
                cls.V_sel, self.u_ref, data, tol=TOL, maxit=MAXIT)
            self._cubature_data = data
        return self._cubature_solve(param, self.initial_vector(param))

    def hyper_rom_solver_ecsw(self, cls, param):
        return self._hyper_boundary_solve(cls, param)

    def hyper_rom_solver_ecm(self, cls, param):
        return self._hyper_boundary_solve(cls, param)
''' if has_cubature else ""
    return f'''{_header(study, "Problem definition")}import os

import numpy as np
from scipy.sparse.linalg import spsolve
from skfem import asm
from skrom.fom.fem_utils import load_domain, petsc_solve_csr  # noqa: F401
from skrom.problem_classes.masterclass import register_problem, Problem
from skrom.rom import create_hyperreduced_bilinear_form, create_hyperreduced_linear_form
from skrom.rom.linear_form_rom import LinearFormROM
from skrom.rom.linear_part import linear_rest_columns, linear_rest_operator, split_forms, state_kwargs  # noqa: F401
from skrom.rom.problem_mixins import StepResidualHyperROM  # noqa: F401
from properties import *  # noqa: F401,F403

PROBLEM_NAME = os.path.basename(os.path.dirname(__file__))
PARAMETER_NAMES = {P!r}
T_END = {t_end!r}
DT = {dt!r}
NT = {nt}                       # stored states, t = 0 included
TIMES = np.arange(NT) * DT
TOL = {tol!r}                   # Newton stops when the free residual norm is below TOL
MAXIT = {maxit}
NEWTON_LINEAR = {_opts(nw, ["linear_backend", "linear_method", "linear_rtol", "petsc_pc", "ksp_type"])}   # Newton linear solver
THETA = {float(tm.get("theta", 1.0))!r}
HAS_BOUNDARY_FORMS = {has_boundary_forms!r}
HAS_MASS_CORRECTION = {has_mass_correction!r}
FIELDS = {_nl_names(study)[0]!r}                       # several unknowns: one keyword per field


@register_problem(PROBLEM_NAME)
class StudioProblem({"" if has_cubature else "StepResidualHyperROM, "}Problem):
    """{study["title"]} (time dependent, nonlinear: Newton per step).{"" if has_cubature else " ECSW / ECM: skrom.rom.problem_mixins."}"""

    n_time_states = NT
    step_newton_tol = TOL
    step_newton_maxit = MAXIT

    has_nonlinear_boundary_forms = HAS_BOUNDARY_FORMS
    supports_gnat = not (HAS_BOUNDARY_FORMS or HAS_MASS_CORRECTION)
    supports_boundary_cubature = {has_cubature!r}
    supports_volume_hyper = True        # ECSW / ECM on the volume step residual (hyper_training_blocks)
    mass_correction = None

    def domain(self):
        from domain import domain_
        return domain_()

    def bilinear_forms(self):
        import bilinear_forms
        return bilinear_forms.FORMS

    def linear_forms(self):
        import linear_forms
        return linear_forms.FORMS

    def properties(self):
        return []

    def parameters(self, n_samples):
        from params import parameters
        return parameters(n_samples)

    def params(self, param):
        return dict(zip(PARAMETER_NAMES, np.asarray(param, dtype=float).ravel().tolist()))

    def form_kwargs(self, param):
        kw = self.params(param)
        kw["dt"] = DT
{"        kw['domains'] = tuple(getattr(self, 'domains', {}).items())" if has_domains else ""}
        return kw

    def fields(self, basis, u, uprev, param, step):
        kw = self.form_kwargs(param)
        kw["t"] = (step - 1 + THETA) * DT
        kw.setdefault("theta", THETA)
        kw.update(state_kwargs(basis, u, FIELDS))
        kw.update(state_kwargs(basis, uprev, FIELDS, "prev"))
        return kw

    def assemble_step(self, form, boundary_forms, u, uprev, param, step):
        result = asm(form, self.basis, **self.fields(self.basis, u, uprev, param, step))
        if self.mass_correction is not None:
            if form is self.R:
                result = result + self.mass_correction @ (u - uprev)
            elif form is self.J:
                result = result + self.mass_correction
        for boundary, facet_form in boundary_forms:
            basis = self.facet_bases[boundary]
            result = result + asm(facet_form, basis, **self.fields(basis, u, uprev, param, step))
        return result

    def dirichlet_vector(self, param, lf=1.0):
        p = self.params(param)
        u = self.basis.zeros()
{_indent(chr(10).join(dv) if dv else "pass", 8)}
        return u

    def initial_vector(self, param):
        p = self.params(param)
{_indent(chr(10).join(_initial_values(study)), 8)}
        D = self.dirichlet_boundary_dofs
        u[D] = self.dirichlet_vector(param)[D]
        return u

    def _setup(self):
        if not hasattr(self, "free_dofs"):
            load_domain(self)
            self.R = self.linear_forms()[0]
            self.J = self.bilinear_forms()[0]
            self.boundary_residuals = self.boundary_jacobians = ()
            if HAS_BOUNDARY_FORMS:
                from linear_forms import BOUNDARY_FORMS as boundary_residuals
                from bilinear_forms import BOUNDARY_FORMS as boundary_jacobians
                self.boundary_residuals = boundary_residuals
                self.boundary_jacobians = boundary_jacobians
            self.free_dofs = np.asarray(self.free_dofs, dtype=np.intp){mass_setup}
            import bilinear_forms, linear_forms
            self.R_nonlinear, self.J_nonlinear, self.R_rest, self.J_rest = split_forms(
                self.R, self.J, getattr(linear_forms, "R_nonlinear", None), getattr(bilinear_forms, "J_nonlinear", None))

    # ------------------------------------------------------------ full order: Newton at every implicit Euler step
    def fom_solver(self, cls, param):
        """History (NT, N); training runs also keep the free residual before each Newton update (GNAT)."""
        self._setup()
        if cls.cur_itr == 0 or not hasattr(cls, "gnat_residual_snapshots"):
            cls.gnat_residual_snapshots = []
        collect = self.supports_gnat and bool(np.asarray(cls.train_mask)[cls.cur_itr])
        free = self.free_dofs
        u = self.initial_vector(param)
        hist = np.zeros((NT, self.basis.N))
        hist[0] = u
        J0 = self._frozen_volume_jacobian(param, u)
        self._lin = None                                        # preconditioner, built once per run and reused
        for step in range(1, NT):
            prev = u.copy()
            if J0 is not None:          # volume part affine in u: one assembly per step, boundary terms per iteration
                r_prev = np.asarray(asm(self.R, self.basis, **self.fields(self.basis, prev, prev, param, step)))
            for it in range(MAXIT + 1):
                if J0 is None:
                    r = np.asarray(self.assemble_step(self.R, self.boundary_residuals, u, prev, param, step))
                else:
                    r = r_prev + J0 @ (u - prev) + self._boundary_sum(self.boundary_residuals, u, prev, param, step)
                r = r[free]
                if np.linalg.norm(r) < TOL:
                    break
                if collect:
                    cls.gnat_residual_snapshots.append(r.copy())
                if it == MAXIT:
                    raise RuntimeError(f"Newton did not converge at step {{step}} (residual {{np.linalg.norm(r):.3e}})")
                if J0 is None:
                    Jm = self.assemble_step(self.J, self.boundary_jacobians, u, prev, param, step)
                else:
                    Jm = J0 + self._boundary_sum(self.boundary_jacobians, u, prev, param, step)
                u[free] += self._linear_solve(Jm.tocsr()[free][:, free].tocsr(), -r)
            hist[step] = u
        return hist

    def _boundary_sum(self, boundary_forms, u, prev, param, step):
        out = 0
        for boundary, facet_form in boundary_forms:
            basis = self.facet_bases[boundary]
            out = out + asm(facet_form, basis, **self.fields(basis, u, prev, param, step))
        return out

    def _frozen_volume_jacobian(self, param, u0):
        """The volume Jacobian when it does not depend on u, uprev or t (checked numerically, with the residual
        checked to be affine in u); None otherwise. Then the volume terms are assembled once, as in a hand-written
        theta scheme, and only the boundary terms are re-assembled inside Newton."""
        if getattr(self, "_J0_key", None) == tuple(np.ravel(param)):
            return self._J0
        rng = np.random.default_rng(0)
        scale = 1.0 + np.abs(u0).max()
        ua, ub = u0 + 0.1 * scale * rng.standard_normal(u0.size), u0 + 0.1 * scale * rng.standard_normal(u0.size)
        J0 = None
        try:
            Ja = asm(self.J, self.basis, **self.fields(self.basis, ua, u0, param, 1)).tocsr()
            same = lambda A: abs(A - Ja).max() <= 1e-10 * max(abs(Ja).max(), 1e-300)
            if (same(asm(self.J, self.basis, **self.fields(self.basis, ub, ua, param, 1)))
                    and same(asm(self.J, self.basis, **self.fields(self.basis, ua, u0, param, NT - 1)))):
                ra = np.asarray(asm(self.R, self.basis, **self.fields(self.basis, ua, u0, param, 1)))
                rb = np.asarray(asm(self.R, self.basis, **self.fields(self.basis, ub, u0, param, 1)))
                d = rb - ra - Ja @ (ub - ua)
                if np.linalg.norm(d) <= 1e-8 * max(np.linalg.norm(rb - ra), 1e-300):
                    J0 = Ja if self.mass_correction is None else Ja + self.mass_correction
        except Exception:
            J0 = None
        self._J0_key, self._J0 = tuple(np.ravel(param)), J0
        return J0

    def _linear_solve(self, A, b):
        """Newton correction. Settings from the study (NEWTON_LINEAR); 'petsc' uses a PETSc KSP; 'auto' and 'scipy'
        use the Krylov method (CG / GMRES / BiCGStab; default CG for a symmetric Jacobian, else GMRES) with a pyamg
        smoothed-aggregation preconditioner built once per run (the Jacobian changes only on the boundary),
        and a direct solve for 'preonly', small systems (< 5000 dofs) or when pyamg is missing."""
        o = NEWTON_LINEAR
        backend = o.get("linear_backend", "auto")
        rtol = float(o.get("linear_rtol", 1e-8))
        method = o.get("linear_method") or o.get("ksp_type")
        if backend == "petsc":
            return petsc_solve_csr(A, b, ksp_type=method or "gmres", pc_type=o.get("petsc_pc", "ilu"), rtol=rtol)
        if method == "preonly" or A.shape[0] < 5000:
            return spsolve(A.tocsc(), b)
        try:
            import pyamg
        except ImportError:
            return spsolve(A.tocsc(), b)
        from scipy.sparse.linalg import bicgstab, cg, gmres
        if self._lin is None:
            sym = abs(A - A.T).max() <= 1e-12 * abs(A).max()
            self._lin = (pyamg.smoothed_aggregation_solver(A).aspreconditioner(cycle="V"),
                         method or ("cg" if sym else "gmres"))
        M, meth = self._lin
        x, info = {{"cg": cg, "bicgstab": bicgstab}}.get(meth, gmres)(A, b, M=M, rtol=rtol, atol=0.0, maxiter=500)
        if info != 0:                   # the reused preconditioner no longer fits: rebuild it, then fall back
            self._lin = None
            return spsolve(A.tocsc(), b)
        return x

    # ------------------------------------------------------------ ROM: Galerkin, Newton on the reduced residual
    def _rom_setup(self, cls):
        self._setup()
        V = np.asarray(cls.V_sel)
        self.Uf = V[self.free_dofs]
        self.gram_f = self.Uf.T @ self.Uf
        ref = np.asarray(cls.train_ref, dtype=float)
        self.u_ref = ref.reshape(-1, ref.shape[-1])[0] if ref.ndim > 1 else ref

    def _start(self, param):
        """Fix the Dirichlet values of mu in the reduced states (_state) and return the least-squares coordinates of
        the initial state on the free dofs (exact for any full-rank basis, also an FE-weighted one)."""
        u0 = self.initial_vector(param)
        self._fixed = self.u_ref.copy()
        self._fixed[self.dirichlet_boundary_dofs] = u0[self.dirichlet_boundary_dofs]
        free = self.free_dofs
        return np.linalg.solve(self.gram_f, self.Uf.T @ (u0[free] - self.u_ref[free])), u0

    def _state(self, a):
        u = self._fixed.copy()
        u[self.free_dofs] = self.u_ref[self.free_dofs] + self.Uf @ a
        return u

    def rom_solver(self, cls, param):
        if cls.cur_itr == 0 or not hasattr(self, "Uf"):
            self._rom_setup(cls)
        free, Uf = self.free_dofs, self.Uf
        a, u0 = self._start(param)
        hist = np.zeros((NT, Uf.shape[1]))
        hist[0] = a
        J0 = self._frozen_volume_jacobian(param, u0)
        Jr = Uf.T @ (J0[free][:, free] @ Uf) if J0 is not None else None
        for step in range(1, NT):
            a_prev = hist[step - 1]
            prev = self._state(a_prev)
            if Jr is not None:
                r_prev = asm(self.R, self.basis, **self.fields(self.basis, prev, prev, param, step))
                r_prev = Uf.T @ np.asarray(r_prev)[free]
            for it in range(MAXIT + 1):
                u = self._state(a)
                if Jr is None:
                    rr = Uf.T @ np.asarray(self.assemble_step(self.R, self.boundary_residuals, u, prev, param, step))[free]
                else:
                    rr = r_prev + Jr @ (a - a_prev)
                    if self.boundary_residuals:
                        boundary = self._boundary_sum(self.boundary_residuals, u, prev, param, step)
                        rr += Uf.T @ np.asarray(boundary)[free]
                if np.linalg.norm(rr) < TOL:
                    break
                if it == MAXIT:
                    raise RuntimeError(f"reduced Newton did not converge at step {{step}}")
                tangent = Jr
                if Jr is None:
                    Jm = self.assemble_step(self.J, self.boundary_jacobians, u, prev, param, step)
                    tangent = Uf.T @ (Jm[free][:, free] @ Uf)
                elif self.boundary_jacobians:
                    Jb = self._boundary_sum(self.boundary_jacobians, u, prev, param, step)
                    tangent = Jr + Uf.T @ (Jb[free][:, free] @ Uf)
                a = a + np.linalg.solve(tangent, -rr)
            hist[step] = a
        return hist.T

    # ------------------------------------------------------------ residual greedy (skrom.workflow.residual_greedy)
    greedy_norm = "diagonal"            # only the step Jacobian (mass / dt included) is known: cautious scaling

    def greedy_operator(self, cls, param, U=None):
        """Step Jacobian at the middle of the history U (a full-order solution), or at the initial state."""
        self._setup()
        if U is None:
            u0 = self.initial_vector(param)
            return self.assemble_step(self.J, self.boundary_jacobians, u0, u0, param, 1)
        H = np.asarray(U, dtype=float).reshape(NT, -1)
        n = max(1, NT // 2)
        return self.assemble_step(self.J, self.boundary_jacobians, H[n], H[n - 1], param, n)

    def greedy_residual(self, cls, param, U):
        """Implicit-Euler step residuals R(u_n; u_(n-1)) of a full-space history, free dofs."""
        self._setup()
        H = np.array(U, dtype=float).reshape(NT, -1)
        D, free = self.dirichlet_boundary_dofs, self.free_dofs
        H[:, D] = self.dirichlet_vector(param)[D]
        if self.supports_boundary_cubature:
            adapter = self._greedy_boundary_adapter()
            if getattr(adapter, "full_loads", None) is not None:
                return adapter.full_residual(H, param)[:, free]
        out = np.zeros((NT - 1, len(free)))
        for n in range(1, NT):
            out[n - 1] = np.asarray(self.assemble_step(self.R, self.boundary_residuals, H[n], H[n - 1], param, n))[free]
        return out

    # ------------------------------------------------------------ GNAT: sampled residual / Jacobian, Gauss-Newton
    def hyper_rom_solver_gnat(self, cls, param):
        if not self.supports_gnat:
            raise ValueError("GNAT sampling requires volume forms without a separate mass correction.")
        if cls.cur_itr == 0 or not hasattr(self, "gnat_R"):
            self._rom_setup(cls)
            data = cls.hyperreduction_data
            self.gnat_R = create_hyperreduced_linear_form(self.R, data, self.basis, self.Uf, free_dofs=self.free_dofs)
            self.gnat_J = create_hyperreduced_bilinear_form(self.J, data, self.basis, self.Uf, free_dofs=self.free_dofs)
        data = cls.hyperreduction_data
        active = self.gnat_R.ubasis_rom
        Uf = self.Uf
        a, _ = self._start(param)
        hist = np.zeros((NT, Uf.shape[1]))
        hist[0] = a
        for step in range(1, NT):
            prev = self._state(hist[step - 1])
            for it in range(MAXIT + 1):
                kw = self.fields(active, self._state(a), prev, param, step)
                rs = self.gnat_R.sampled_assembly(**kw)
                if np.linalg.norm(data.interpolation_matrix @ rs) < TOL:
                    break
                Js = self.gnat_J.sampled_projected_assembly(**kw)
                if np.linalg.norm((data.interpolation_matrix @ Js).T @ (data.interpolation_matrix @ rs)) < TOL:
                    break
                if it == MAXIT:
                    raise RuntimeError(f"GNAT Gauss-Newton did not converge at step {{step}}")
                a = a + data.gnat_step(rs, Js)
            hist[step] = a
        return hist.T
{cubature}{_hyper_stubs(study, implemented=("ecsw", "ecm"))}'''


# ----------------------------------------------------------------- nonlinear, second order in time (generalized-alpha + Newton)
def render_problem_nonlinear_dynamic(study):
    """M(mu) u'' + C u' + r(u; mu, t) = 0, r the static residual (internal minus external force) of the study,
    integrated by skrom generalized_alpha_nonlinear (Newton at every step) for the full model, the Galerkin ROM
    and ECSW / ECM (r, or only its nonlinear part, sampled; the mass and a linear rest projected per run)."""
    eq = study["equation"]
    P = _pnames(study)
    tm = eq.get("time") or {}
    t_end = float(tm.get("t_end", 1.0))
    if tm.get("dt"):
        dt = float(tm["dt"])
        nt = int(round(t_end / dt)) + 1
    else:
        nt = int(tm.get("n_steps", 10)) + 1
        dt = t_end / (nt - 1)
    nw = eq.get("newton") or {}
    damping = eq.get("damping") or {}
    dv = _dirichlet_values(study)
    has_domains = bool(study["domains"])
    return f'''{_header(study, "Problem definition")}import os

import numpy as np
from scipy.sparse.linalg import spsolve
from skfem import asm
from skrom.fom.fem_utils import load_domain, petsc_solve_csr  # noqa: F401
from skrom.problem_classes.masterclass import register_problem, Problem
from skrom.rom import create_hyperreduced_bilinear_form, create_hyperreduced_linear_form
from skrom.rom.linear_form_rom import LinearFormROM
from skrom.rom.linear_part import difference_form, linear_rest_operator, split_forms, state_kwargs  # noqa: F401
from skrom.rom.problem_mixins import SecondOrderHyperROM
from skrom.utils.dynamics.integrators import generalized_alpha_nonlinear, generalized_alpha_parameters
from properties import *  # noqa: F401,F403

PROBLEM_NAME = os.path.basename(os.path.dirname(__file__))
PARAMETER_NAMES = {P!r}
T_END = {t_end!r}
DT = {dt!r}
NT = {nt}                       # stored states, t = 0 included
TIMES = np.arange(NT) * DT
RHO_INF = {float(tm.get("rho_inf", 1.0))!r}                 # generalized-alpha: 1 = trapezoidal rule, < 1 damps the highest frequencies
RTOL = {float(nw.get("rtol", 1e-8))!r}                    # Newton: step residual below RTOL x its largest part
MAXIT = {int(nw.get("maxit", 20))}
RAYLEIGH = ({float(damping.get("mass", 0.0))!r}, {float(damping.get("stiffness", 0.0))!r})          # C = a M + b K(u0), K the tangent at the initial state
NEWTON_LINEAR = {_opts(nw, ["linear_backend", "linear_method", "linear_rtol", "petsc_pc", "ksp_type"])}
FIELDS = {_nl_names(study)[0]!r}                       # several unknowns: one keyword per field


@register_problem(PROBLEM_NAME)
class StudioProblem(SecondOrderHyperROM, Problem):
    """{study["title"]} (second order in time, nonlinear: generalized-alpha with Newton per step). ECSW / ECM:
    skrom.rom.problem_mixins."""

    n_time_states = NT
    time_grid = TIMES
    gen_alpha_rho_inf = RHO_INF
    rayleigh_coefficients = RAYLEIGH
    step_newton_rtol = RTOL
    step_newton_maxit = MAXIT

    has_nonlinear_boundary_forms = False
    supports_gnat = False
    supports_boundary_cubature = False
    supports_volume_hyper = True        # ECSW / ECM on the static residual r (hyper_training_blocks)

    def domain(self):
        from domain import domain_
        return domain_()

    def bilinear_forms(self):
        import bilinear_forms
        return bilinear_forms.FORMS

    def linear_forms(self):
        import linear_forms
        return linear_forms.FORMS

    def properties(self):
        return []

    def parameters(self, n_samples):
        from params import parameters
        return parameters(n_samples)

    def params(self, param):
        return dict(zip(PARAMETER_NAMES, np.asarray(param, dtype=float).ravel().tolist()))

    def form_kwargs(self, param):
        kw = self.params(param)
{"        kw['domains'] = tuple(getattr(self, 'domains', {}).items())" if has_domains else ""}
        return kw

    def fields(self, basis, u, param, t):
        kw = self.form_kwargs(param)
        kw["t"] = float(t)
        kw.update(state_kwargs(basis, u, FIELDS))
        return kw

    def dirichlet_vector(self, param, lf=1.0):
        p = self.params(param)
        u = self.basis.zeros()
{_indent(chr(10).join(dv) if dv else "pass", 8)}
        return u

    def initial_vector(self, param):
        p = self.params(param)
{_indent(chr(10).join(_initial_values(study)), 8)}
        D = self.dirichlet_boundary_dofs
        u[D] = self.dirichlet_vector(param)[D]
        return u

    def initial_velocity(self, param):
        p = self.params(param)
{_indent(chr(10).join(_initial_values(study, "initial_velocity")), 8)}
        u[self.dirichlet_boundary_dofs] = 0.0          # Dirichlet values are fixed in time
        return u

    def _setup(self):
        if not hasattr(self, "free_dofs"):
            load_domain(self)
            import bilinear_forms, linear_forms
            self.R, self.J, self.mass_form = linear_forms.R, bilinear_forms.J, bilinear_forms.MASS
            self.R_nonlinear, self.J_nonlinear, self.R_rest, self.J_rest = split_forms(
                self.R, self.J, getattr(linear_forms, "R_nonlinear", None), getattr(bilinear_forms, "J_nonlinear", None))
            self.load_form = getattr(linear_forms, "LOAD", None)
            if self.load_form is not None:      # r(u) - f(t); the load changes with t, so it is sampled with r
                self.R = difference_form(self.R, self.load_form)
                if self.R_nonlinear is not None:
                    self.R_nonlinear = difference_form(self.R_nonlinear, self.load_form)
            self.free_dofs = np.asarray(self.free_dofs, dtype=np.intp)

    def mass_matrix(self, param):
        return asm(self.mass_form, self.basis, **self.form_kwargs(param)).tocsr()

    def _damping(self, M, K0):
        a, b = RAYLEIGH
        if not a and not b:
            return None
        return a * M + (b * K0 if b else 0.0 * M)

    def energy_terms(self, param):
        """Damping matrix and load history of a run, for skrom.workflow.energy_closure (energy dissipated by C,
        work input by f). C is None for an undamped study, the load None for a study without one."""
        self._setup()
        u0 = self.initial_vector(param)
        M = self.mass_matrix(param)
        K0 = asm(self.J, self.basis, **self.fields(self.basis, u0, param, TIMES[0])).tocsr() if RAYLEIGH[1] else None
        F = None
        if self.load_form is not None:
            F = np.stack([np.asarray(asm(self.load_form, self.basis, **self.fields(self.basis, u0, param, t)))
                          for t in TIMES])
        return self._damping(M, K0), F

    def velocity_history(self, param, U):
        """Velocities of a stored displacement history (NT, N), rebuilt exactly by the generalized-alpha relations
        from the initial velocity and acceleration: the values the integrator had, not finite differences."""
        self._setup()
        am, af, gamma, beta = generalized_alpha_parameters(RHO_INF)
        H = np.asarray(U, dtype=float).reshape(NT, -1)
        free = self.free_dofs
        M = self.mass_matrix(param)[free][:, free]
        K0 = asm(self.J, self.basis, **self.fields(self.basis, H[0], param, TIMES[0])).tocsr()[free][:, free] if RAYLEIGH[1] else None
        C = self._damping(M, K0)
        v = self.initial_velocity(param)[free]
        r0 = np.asarray(asm(self.R, self.basis, **self.fields(self.basis, H[0], param, TIMES[0])))[free]
        a = spsolve(M.tocsc(), -(r0 + (C @ v if C is not None else 0.0)))
        out = np.zeros_like(H)
        out[0, free] = v
        for k in range(1, NT):
            a1 = (H[k, free] - H[k - 1, free] - DT * v - DT * DT * (0.5 - beta) * a) / (beta * DT * DT)
            v = v + DT * ((1.0 - gamma) * a + gamma * a1)
            a = a1
            out[k, free] = v
        return out

    def _linear_solve(self, A, b):
        """Newton correction: a direct sparse solve, or a PETSc KSP when the study selects petsc."""
        o = NEWTON_LINEAR
        if o.get("linear_backend") == "petsc":
            return petsc_solve_csr(A.tocsr(), b, ksp_type=o.get("linear_method") or o.get("ksp_type") or "gmres",
                                   pc_type=o.get("petsc_pc", "ilu"), rtol=float(o.get("linear_rtol", 1e-10)))
        return spsolve(A.tocsc(), b)

    # ------------------------------------------------------------ full order: generalized-alpha, Newton per step
    def fom_solver(self, cls, param):
        """Displacement history (NT, N)."""
        self._setup()
        free = self.free_dofs
        u0, v0 = self.initial_vector(param), self.initial_velocity(param)
        full = u0.copy()

        def state(x):
            full[free] = x
            return full

        residual = lambda x, t: np.asarray(asm(self.R, self.basis, **self.fields(self.basis, state(x), param, t)))[free]
        tangent = lambda x, t: asm(self.J, self.basis, **self.fields(self.basis, state(x), param, t)).tocsr()[free][:, free]
        M = self.mass_matrix(param)[free][:, free]
        C = self._damping(M, tangent(u0[free], TIMES[0]) if RAYLEIGH[1] else None)
        X, _, _ = generalized_alpha_nonlinear(M, C, residual, tangent, u0[free], v0[free], TIMES, rho_inf=RHO_INF,
                                              rtol=RTOL, maxit=MAXIT, solve=self._linear_solve)
        hist = np.tile(u0, (NT, 1))
        hist[:, free] = X
        return hist

    # ------------------------------------------------------------ ROM: Galerkin, the same integrator on reduced coordinates
    def _rom_setup(self, cls):
        self._setup()
        V = np.asarray(cls.V_sel)
        self.Uf = V[self.free_dofs]
        self.gram_f = self.Uf.T @ self.Uf
        ref = np.asarray(cls.train_ref, dtype=float)
        self.u_ref = ref.reshape(-1, ref.shape[-1])[0] if ref.ndim > 1 else ref

    def _coords(self, H):
        """Least-squares reduced coordinates of full states (rows), on the free dofs."""
        free = self.free_dofs
        return np.linalg.solve(self.gram_f, self.Uf.T @ (np.asarray(H)[:, free] - self.u_ref[free]).T).T

    def _start(self, param):
        """Fix the Dirichlet values of mu in the reduced states (_state); reduced initial state and velocity."""
        u0, v0 = self.initial_vector(param), self.initial_velocity(param)
        D, free = self.dirichlet_boundary_dofs, self.free_dofs
        self._fixed = self.u_ref.copy()
        self._fixed[D] = u0[D]
        q0 = np.linalg.solve(self.gram_f, self.Uf.T @ (u0[free] - self.u_ref[free]))
        return q0, np.linalg.solve(self.gram_f, self.Uf.T @ v0[free])

    def _state(self, q):
        u = self._fixed.copy()
        u[self.free_dofs] = self.u_ref[self.free_dofs] + self.Uf @ q
        return u

    def _reduced_mass(self, param, K0=None):
        """Projected mass and damping of this mu: one mass assembly per run."""
        free, Uf = self.free_dofs, self.Uf
        Mr = Uf.T @ (self.mass_matrix(param)[free][:, free] @ Uf)
        return Mr, self._damping(Mr, K0)

    def rom_solver(self, cls, param):
        if cls.cur_itr == 0 or not hasattr(self, "Uf"):
            self._rom_setup(cls)
        free, Uf = self.free_dofs, self.Uf
        q0, qd0 = self._start(param)
        residual = lambda q, t: Uf.T @ np.asarray(asm(self.R, self.basis, **self.fields(self.basis, self._state(q), param, t)))[free]
        tangent = lambda q, t: Uf.T @ (asm(self.J, self.basis, **self.fields(self.basis, self._state(q), param, t)).tocsr()[free][:, free] @ Uf)
        Mr, Cr = self._reduced_mass(param, tangent(q0, TIMES[0]) if RAYLEIGH[1] else None)
        X, _, _ = generalized_alpha_nonlinear(Mr, Cr, residual, tangent, q0, qd0, TIMES, rho_inf=RHO_INF,
                                              rtol=RTOL, maxit=MAXIT)
        return X.T

    # ------------------------------------------------------------ residual greedy (skrom.workflow.residual_greedy)
    greedy_norm = "diagonal"            # only the step Jacobian is known: cautious scaling

    def greedy_operator(self, cls, param, U=None):
        """Generalized-alpha step Jacobian at the middle of the history U (a full-order solution), or at u0."""
        self._setup()
        am, af, gamma, beta = generalized_alpha_parameters(RHO_INF)
        u = self.initial_vector(param) if U is None else np.asarray(U, dtype=float).reshape(NT, -1)[NT // 2]
        t = TIMES[0] if U is None else TIMES[NT // 2]
        K = asm(self.J, self.basis, **self.fields(self.basis, u, param, t))
        return (1.0 - am) / (beta * DT * DT) * self.mass_matrix(param) + (1.0 - af) * K

    def greedy_residual(self, cls, param, U):
        """Generalized-alpha step residuals of a displacement history (free dofs); its velocities and accelerations
        are rebuilt by the scheme from the initial velocity, so a full-order solution gives zero."""
        self._setup()
        am, af, gamma, beta = generalized_alpha_parameters(RHO_INF)
        H = np.array(U, dtype=float).reshape(NT, -1)
        D, free = self.dirichlet_boundary_dofs, self.free_dofs
        H[:, D] = self.dirichlet_vector(param)[D]
        r = lambda u, t: np.asarray(asm(self.R, self.basis, **self.fields(self.basis, u, param, t)))[free]
        M = self.mass_matrix(param)[free][:, free]
        K0 = asm(self.J, self.basis, **self.fields(self.basis, H[0], param, TIMES[0])).tocsr()[free][:, free]
        C = self._damping(M, K0 if RAYLEIGH[1] else None)
        Cv = (lambda y: 0.0) if C is None else (lambda y: C @ y)
        v = self.initial_velocity(param)[free]
        r_n = r(H[0], TIMES[0])
        a = spsolve(M.tocsc(), -(Cv(v) + r_n))
        out = np.zeros((NT - 1, len(free)))
        for k in range(1, NT):
            x_n, x1 = H[k - 1, free], H[k, free]
            a1 = (x1 - x_n - DT * v - DT * DT * (0.5 - beta) * a) / (beta * DT * DT)
            v1 = v + DT * ((1.0 - gamma) * a + gamma * a1)
            r1 = r(H[k], TIMES[k])
            out[k - 1] = M @ ((1 - am) * a1 + am * a) + Cv((1 - af) * v1 + af * v) + (1 - af) * r1 + af * r_n
            v, a, r_n = v1, a1, r1
        return out

{_hyper_stubs(study, implemented=("ecsw", "ecm"))}'''


# study keys that do not change a full-model solution at a given parameter value
NOT_PHYSICS = {"title", "description", "name", "schema_version", "sampling", "rom", "run", "hyper", "hooks", "metrics",
               "category"}

# Options added after studies already had stored runs, with the value that leaves the solution unchanged.
# The fingerprint leaves them out while they sit at that value, so a new option (and the default normalize()
# now fills in for it) never makes existing runs look stale. Add every new physics option here.
NEUTRAL = {
    ("mesh", "repair"): {"merge_duplicates": False, "remove_flat": False, "smooth": 0, "orient": False},
}


def _drop_neutral(phys):
    for path, neutral in NEUTRAL.items():
        parent = phys
        for k in path[:-1]:
            parent = parent.get(k) if isinstance(parent, dict) else None
        if not isinstance(parent, dict) or path[-1] not in parent:
            continue
        val = parent[path[-1]]
        if isinstance(neutral, dict) and isinstance(val, dict):
            rest = {k: v for k, v in val.items()   # an emptied field ("" / None) counts as off too
                    if not (k in neutral and (v == neutral[k] or (not v and not neutral[k])))}
            if rest:
                parent[path[-1]] = rest
                continue
        elif val != neutral:
            continue
        del parent[path[-1]]
    return phys


def fingerprint(study, folder=None):
    """Short hex digest of everything that determines a full-model solution at a given mu: mesh (and the mesh
    file's bytes), element, equation, boundaries, regions, definitions and the parameter names. It becomes
    ``StudioProblem.checkpoint_version``, so scikit-rom's per-run checkpoints are keyed by (mu, physics):
    a changed mesh or form never reuses old runs, and changing it back finds them again."""
    import copy
    import hashlib
    s = normalize(study)
    phys = _drop_neutral(copy.deepcopy({k: v for k, v in s.items() if k not in NOT_PHYSICS and not k.startswith("_")}))
    phys["parameters"] = [p.get("name") for p in s.get("parameters", [])]   # ranges only decide where we sample
    for k in ("nonlinear_residual", "nonlinear_jacobian"):     # what hyper-reduction samples, not the physics
        phys.get("equation", {}).pop(k, None)
    h = hashlib.sha1(json.dumps(phys, sort_keys=True, default=str).encode("utf-8"))
    mf = s["mesh"].get("file")
    if folder and s["mesh"].get("source") == "file" and mf and (Path(folder) / mf).is_file():
        h.update((Path(folder) / mf).read_bytes())
    return h.hexdigest()[:12]


def render(study, folder=None):
    files = _render(study)
    fp = fingerprint(study, folder)
    files["problem_def.py"] += ("\n\n# Data fingerprint of the physics (mesh, element, equation, boundaries, parameters): scikit-rom keys\n"
                                "# every stored full-model run by (mu, fingerprint), so a changed study never reuses old runs.\n"
                                f"StudioProblem.checkpoint_version = \"studio-{fp}\"\n")
    return files


def _render(study):
    study = normalize(study)
    t = study["equation"]["type"]
    if t in ("nonlinear", "nonlinear_transient", "nonlinear_dynamic"):
        problem = {"nonlinear": render_problem_nonlinear, "nonlinear_transient": render_problem_nonlinear_transient,
                   "nonlinear_dynamic": render_problem_nonlinear_dynamic}[t]
        return {
            "domain.py": render_domain(study),
            "params.py": render_params(study),
            "properties.py": render_properties(study),
            "bilinear_forms.py": render_forms_nonlinear(study, "bilinear"),
            "linear_forms.py": render_forms_nonlinear(study, "linear"),
            "problem_def.py": problem(study),
            "__init__.py": "",
        }
    if t not in _FAMILY:
        raise NotImplementedError(f"equation type {t!r} is not available yet")
    return {
        "domain.py": render_domain(study),
        "params.py": render_params(study),
        "properties.py": render_properties(study),
        "bilinear_forms.py": render_forms(study, "bilinear"),
        "linear_forms.py": render_forms(study, "linear"),
        "problem_def.py": render_problem(study),
        "__init__.py": "",
    }


# ----------------------------------------------------------------- hand-edited problem files
# The studio records a hash of every file it writes (studio/generated.json). A file whose text no longer matches
# was edited by hand (in the studio's code pane or any editor): regenerating keeps it, writes the studio's own
# version to studio/generated/<file> for comparison, and folds the edited text into the data fingerprint, so
# stored runs of the unedited problem are never reused. Restoring a file means writing the generated text back.
_GEN_RECORD = Path("studio") / "generated.json"
_FP_RE = re.compile(r'^StudioProblem\.checkpoint_version = "studio-[\da-f]+"\n?', re.MULTILINE)
_FP_HEAD = ("\n\n# Data fingerprint of the physics (mesh, element, equation, boundaries, parameters): scikit-rom keys\n"
            "# every stored full-model run by (mu, fingerprint), so a changed study never reuses old runs.\n")


def _body(text):
    """File text without the fingerprint block (the fingerprint changes; that is not an edit)."""
    return _FP_RE.sub("", text.replace(_FP_HEAD, "")).rstrip() + "\n"


def _sha(text):
    import hashlib
    return hashlib.sha256(_body(text).encode("utf-8")).hexdigest()


def _with_fp(text, fp):
    line = f'StudioProblem.checkpoint_version = "studio-{fp}"\n'
    if _FP_RE.search(text):
        return _FP_RE.sub(line, text, count=1)
    return text.rstrip("\n") + _FP_HEAD + line


def edited_files(folder):
    """Problem files whose text differs from what the studio last wrote."""
    folder = Path(folder)
    try:
        rec = json.loads((folder / _GEN_RECORD).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return sorted(n for n, h in rec.items() if (folder / n).is_file()
                  and _sha((folder / n).read_text(encoding="utf-8")) != h)


def problem_fingerprint(study, folder, edited=None):
    """Fingerprint the study and the source edits retained during generation."""
    import hashlib

    folder = Path(folder)
    if edited is None:
        names = edited_files(folder)
        files = _render(study) if names else {}
        edited = {name: (folder / name).read_text(encoding="utf-8") for name in names if name in files}
    base = fingerprint(study, folder)
    if not edited:
        return base
    digest = hashlib.sha256(base.encode())
    for name in sorted(edited):
        digest.update(name.encode() + b"\0" + _body(edited[name]).encode("utf-8"))
    return digest.hexdigest()[:12]


def write_problem(study, folder, restore=()):
    """Write the problem files; keep hand-edited ones (unless named in ``restore``)."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    files = render(study, folder)
    try:
        rec = json.loads((folder / _GEN_RECORD).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        rec = {}
    edited = {n: (folder / n).read_text(encoding="utf-8") for n in files
              if n not in restore and n in rec and (folder / n).is_file()
              and _sha((folder / n).read_text(encoding="utf-8")) != rec[n]}
    gen = folder / "studio" / "generated"
    gen.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (gen / name).write_text(text, encoding="utf-8")
    fp = problem_fingerprint(study, folder, edited)
    for name, text in files.items():
        if name in edited:
            if name == "problem_def.py":
                (folder / name).write_text(_with_fp(edited[name], fp), encoding="utf-8")
            continue
        (folder / name).write_text(_with_fp(text, fp) if name == "problem_def.py" else text, encoding="utf-8")
        rec[name] = _sha(text)
    (folder / _GEN_RECORD).write_text(json.dumps(rec, indent=1), encoding="utf-8")
    (folder / "study.json").write_text(json.dumps(normalize(study), indent=1), encoding="utf-8")
    return {"folder": str(folder), "files": files, "edited": sorted(edited)}


def save_file(study, folder, name, text):
    """Save a problem file edited in the studio, then refresh the fingerprint."""
    if name not in render(study, folder):
        raise ValueError(f"{name} is not a problem file of this study")
    (Path(folder) / name).write_text(text.replace("\r\n", "\n"), encoding="utf-8")
    return write_problem(study, folder)
