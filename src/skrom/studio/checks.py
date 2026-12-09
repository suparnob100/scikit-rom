"""Study validation before running, and readable explanations of failures.

TL;DR
-----
``validate_study(study)`` returns ``[{level, field, message}]`` (level "error" or "warning")
without running anything. ``explain(exc, tb_text, folder)`` turns an exception raised in a
stage into one sentence that points at the study field to fix.
"""

import ast
import textwrap
import builtins
import keyword
import math
import re
import traceback
from pathlib import Path

RESERVED = {"u", "v", "w", "x", "t", "du", "dt", "lf", "uprev", "np", "inside",
            "p", "self", "cls", "dofs"}           # names the generated problem_def.py binds next to the parameters
_ID = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
# bilinear-term roles each equation type assembles (problem_def.py matrices()); other roles would be dropped
ROLES_USED = {"linear": ("stiffness",), "transient": ("mass", "stiffness"), "dynamic": ("mass", "stiffness", "damping"),
              "eigen": ("mass", "stiffness")}


def _helpers():
    try:
        import skfem.helpers as h
        return {n for n in dir(h) if not n.startswith("_")}
    except Exception:  # pragma: no cover
        return {"dot", "ddot", "grad", "div", "curl", "sym_grad", "trace", "transpose", "eye", "det", "inv", "mul",
                "identity", "prod", "dd", "d", "hessian", "laplacian", "skw", "cross", "ddddot", "zeros_like"}


def _defined_names(code):
    """Top-level names defined by a block of Python (functions, classes, assignments, imports)."""
    names = set()
    try:
        tree = ast.parse(code or "")
    except SyntaxError:
        return names
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for a in node.names:
                if a.name == "*":
                    continue
                names.add((a.asname or a.name).split(".")[0])
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                for n in ast.walk(t):
                    if isinstance(n, ast.Name):
                        names.add(n.id)
    return names


def _expr_problem(expr):
    """Syntax message for an expression, or None."""
    try:
        ast.parse(expr, mode="eval")
        return None
    except SyntaxError as e:
        return f"Python syntax error ({e.msg})"


def _free_names(expr):
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError:
        return set()
    bound = {a.arg for n in ast.walk(tree) if isinstance(n, ast.Lambda) for a in n.args.args}
    return {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)} - bound


def _body_tree(code):
    """Parse an integrand that is either an expression or a function body; (tree, error message)."""
    code = textwrap.dedent(code or "").strip("\n")
    try:
        return ast.parse(code.strip(), mode="eval"), None
    except SyntaxError:
        pass
    try:
        tree = ast.parse("def _integrand():\n" +textwrap.indent(code, "    "))
    except SyntaxError as e:
        return None, f"Python syntax error on line {max(1, (e.lineno or 2) - 1)} ({e.msg})"
    if not any(isinstance(n, ast.Return) and n.value is not None for n in ast.walk(tree)):
        return None, "a multi-line integrand is a function body and must end with return <value>"
    return tree, None


def _code_problem(code):
    """Error message for an integrand (expression or function body), or None."""
    return _body_tree(code)[1]


def _code_free_names(code):
    """Names an integrand reads that it does not define itself."""
    tree, _ = _body_tree(code)
    if tree is None:
        return set()
    bound = {a.arg for n in ast.walk(tree) if isinstance(n, (ast.Lambda, ast.FunctionDef)) for a in n.args.args}
    bound |= {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del))}
    bound |= {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    bound |= {a.asname or a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}
    return {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)} - bound


def _integrand_problem(expr):
    """The integrand box takes one expression; statements belong in a Python-mode term."""
    if _expr_problem(expr) is None:
        return None
    if _body_tree(expr)[0] is not None:
        return "the box takes one expression; for statements, switch the term to Python and write the function in the code pane"
    return _expr_problem(expr)


def _python_term_problem(src, tid, form):
    """Error message for a term written as a whole Python function, or None."""
    deco = "BilinearForm" if form == "bilinear" else "LinearForm"
    try:
        tree = ast.parse(textwrap.dedent(src))
    except SyntaxError as e:
        return f"syntax error on line {e.lineno} ({e.msg})"
    defs = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    mine = [n for n in defs if n.name == tid]
    if not mine:
        return f"define a function called {tid} (the term name)" + (f"; found {', '.join(n.name for n in defs)}" if defs else "")
    names = {d.id if isinstance(d, ast.Name) else getattr(d, "attr", "") for d in mine[0].decorator_list}
    if deco not in names:
        return f"decorate {tid} with @{deco}"
    if not any(isinstance(n, ast.Return) and n.value is not None for n in ast.walk(mine[0])):
        return f"{tid} must return the integrand"
    return None


def _module_free_names(src):
    """Names a block of Python reads that it does not define itself (arguments, assignments, imports, defs)."""
    try:
        tree = ast.parse(textwrap.dedent(src))
    except SyntaxError:
        return set()
    bound = {a.arg for n in ast.walk(tree) if isinstance(n, (ast.Lambda, ast.FunctionDef))
             for a in n.args.args + n.args.kwonlyargs}
    bound |= {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del))}
    bound |= {n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    bound |= {a.asname or a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}
    return {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)} - bound


def _term_code(t):
    return t.get("python") if t.get("mode") == "python" and (t.get("python") or "").strip() else t.get("integrand", "")


def _uses_t(study, code):
    """Does a term's form or coefficient read t (following Definitions functions, as the generator does)?"""
    from .codegen import _deps
    try:
        return "t" in _deps(study, code or "")
    except Exception:  # pragma: no cover
        return False


_TAGS = {}


def _file_boundaries(folder, fname):
    """Boundary names tagged in an uploaded mesh file (cached by modification time)."""
    if not folder or not fname:
        return set()
    f = Path(folder) / fname
    try:
        key = (str(f), f.stat().st_mtime)
    except OSError:
        return set()
    if key not in _TAGS:
        try:
            import contextlib, io
            import skfem
            with contextlib.redirect_stdout(io.StringIO()):
                _TAGS[key] = set((skfem.Mesh.load(str(f)).boundaries or {}).keys())
        except Exception:
            _TAGS[key] = set()
    return _TAGS[key]


def _num(v):
    """v as a float, or None when it is not a number."""
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def validate_study(study, folder=None):
    out = []

    def err(field, msg):
        out.append({"level": "error", "field": field, "message": msg})

    def warn(field, msg):
        out.append({"level": "warning", "field": field, "message": msg})

    s = study or {}
    if not _ID.match(str(s.get("name", ""))):
        err("name", "The study name may only use letters, digits and _.")
    # definitions
    defs = s.get("definitions") or ""
    try:
        ast.parse(defs)
    except SyntaxError as e:
        err("definitions", f"Definitions (properties.py) line {e.lineno}: Python syntax error ({e.msg}).")
    known = _defined_names(defs) | _helpers() | RESERVED | set(dir(builtins))
    eq = s.get("equation") or {}
    et = eq.get("type", "linear")
    # parameters
    seen = set()
    reserved = RESERVED | ({"theta"} if et == "nonlinear_transient" else set())
    for i, p in enumerate(s.get("parameters", [])):
        n = str(p.get("name", ""))
        f = f"parameters[{i}]"
        if not _ID.match(n) or keyword.iskeyword(n):
            err(f, f"Parameter name '{n}' is not a valid Python name.")
        elif n in reserved:
            err(f, f"Parameter name '{n}' is reserved in the generated code ({', '.join(sorted(reserved))}); rename it.")
        if n in seen:
            err(f, f"Parameter '{n}' is defined twice.")
        seen.add(n)
        try:
            lo, hi = float(p.get("low")), float(p.get("high"))
            if lo > hi:
                err(f, f"Parameter '{n}': low ({lo}) is above high ({hi}).")
        except (TypeError, ValueError):
            err(f, f"Parameter '{n}': low and high must be numbers.")
    if not s.get("parameters"):
        err("parameters", "Add at least one parameter: the reduced model is built over a parameter range.")
    # listed parameter points (Snapshots > 1: table or uploaded CSV): one finite number per parameter in every row
    sm = s.get("sampling") or {}
    if sm.get("use_points") and sm.get("strategy") != "greedy":
        pts, n_p = sm.get("points") or [], len(s.get("parameters", []))
        marks = list(sm.get("point_sets") or [])           # "train" / "test" per row (a missing mark is train)
        if not pts:
            err("sampling.points", "Listed parameter points are on but the table is empty: add rows or upload a CSV.")
        bad = []
        for i, row in enumerate(pts):
            try:
                ok = isinstance(row, list) and len(row) == n_p and all(math.isfinite(float(v)) for v in row)
            except (TypeError, ValueError):
                ok = False
            if not ok:
                bad.append(i + 1)
        if bad:
            err("sampling.points", f"Listed parameter points: row(s) {', '.join(map(str, bad[:8]))} need one finite number per parameter ({n_p}).")
        elif pts and not {"train", "test"} <= {"test" if i < len(marks) and marks[i] == "test" else "train" for i in range(len(pts))}:
            err("sampling.points", "Mark at least one listed point Train and one Test (the Set column of the table): "
                                   "training runs build the basis, test runs measure the ROM.")
        elif pts:
            outside = [i + 1 for i, row in enumerate(pts) for v, p in zip(row, s.get("parameters", []))
                       if _num(p.get("low")) is not None and _num(p.get("high")) is not None
                       and not _num(p["low"]) <= float(v) <= _num(p["high"])]
            if outside:
                warn("sampling.points", f"Listed parameter points outside the parameter ranges (row(s) {', '.join(map(str, sorted(set(outside))[:8]))}): "
                                        "they are solved as listed, but the ROM's parameter box comes from the ranges.")
    elif sm.get("strategy") != "greedy":
        try:
            n = int((s.get("run") or {}).get("n_runs") or 0)
        except (TypeError, ValueError):
            n = 0
        if n and n < 2:
            err("run.n_runs", "Use at least 2 full-model runs: one to train and one to test.")
    known |= seen
    # Dirichlet / initial values run in problem_def.py with the parameters, x (dof locations), np, Definitions
    # (and lf, the load factor, for nonlinear studies) in scope: anything else fails at run time
    value_scope = (_defined_names(defs) | _helpers() | set(dir(builtins)) | seen | {"x", "np"}
                   | ({"lf"} if et in ("nonlinear", "nonlinear_transient") else set()))
    NL = ("nonlinear", "nonlinear_transient", "nonlinear_dynamic")
    star = "import *" in defs

    def _value_names(field, label, v):
        names = _free_names(v)
        if "t" in names and "t" not in seen:
            err(field, f"{label} '{v}' uses t: Dirichlet and initial values are fixed in time (they may use x and the parameters).")
        unknown = names - value_scope - {"t"}
        if unknown:
            (warn if star else err)(field, f"{label} '{v}' uses names that are not parameters, x or Definitions: "
                                           f"{', '.join(sorted(unknown))}.")
    # mesh / selections
    m = s.get("mesh") or {}
    if m.get("source") == "file" and not m.get("file"):
        err("mesh.file", "Choose or upload a mesh file.")
    if m.get("source") == "script":
        try:
            ast.parse(m.get("script") or "")
        except SyntaxError as e:
            err("mesh.script", f"Mesh script line {e.lineno}: Python syntax error ({e.msg}).")
        if "mesh" not in _defined_names(m.get("script") or ""):
            warn("mesh.script", "The mesh script should assign a variable called mesh.")
    rp = m.get("repair") or {}
    sm = _num(rp.get("smooth") or 0)
    if sm is None or sm < 0 or sm != int(sm) or sm > 100:
        err("mesh.repair.smooth", "Smoothing passes must be a whole number from 0 to 100.")
    cls = str(m.get("class") or "")
    if rp.get("orient") and not cls.startswith(("MeshTri", "MeshTet", "MeshLine")):
        warn("mesh.repair.orient", f"{cls} has no oriented() in scikit-fem: Fix orientation is skipped for it.")
    if cls.startswith("MeshLine") and sm:
        warn("mesh.repair.smooth", "Smoothing is skipped for 1D meshes.")
    if cls[-1:] in ("2",) and any([rp.get("merge_duplicates"), rp.get("remove_flat"), sm, rp.get("orient")]):
        warn("mesh.repair", f"{cls} has curved (quadratic) geometry: mesh repair is skipped for it.")
    expr_domains = [d.get("name") for d in s.get("domains", []) if d.get("rule") in ("all_nodes", "centroid")]
    if sm and expr_domains:
        warn("mesh.repair.smooth", f"Smoothing moves interior nodes before the domains {', '.join(expr_domains)} are selected by "
                                   "their expressions, so an interface between them may become jagged. Tagged subdomains "
                                   "and tagged boundaries are kept exactly.")
    if rp.get("remove_flat") and not rp.get("merge_duplicates"):
        warn("mesh.repair.remove_flat", "Removing a flat element whose neighbours still share its edges leaves a crack; "
                                        "it is safe for elements collapsed by merging duplicate nodes.")
    bnames = _file_boundaries(folder, m.get("file")) if m.get("source") == "file" else set()
    for i, b in enumerate(s.get("boundaries", [])):
        bnames.add(b.get("name"))
        if b.get("expr") and _expr_problem(b["expr"]):
            err(f"boundaries[{i}]", f"Boundary '{b.get('name')}': {_expr_problem(b['expr'])}.")
    dnames = set()
    for i, d in enumerate(s.get("domains", [])):
        dnames.add(d.get("name"))
        if d.get("rule") in ("all_nodes", "centroid") and _expr_problem(d.get("expr") or ""):
            err(f"domains[{i}]", f"Domain '{d.get('name')}': {_expr_problem(d.get('expr') or '')}.")
    # weak form
    if et in NL:
        forms = [("equation.residual", eq.get("residual")), ("equation.jacobian", eq.get("jacobian"))]
        el = s.get("element") or {}
        fl = list(el.get("fields") or [])
        if fl:      # several unknowns: each field, its previous value, its test function and its Jacobian increment
            known |= set(fl) | {f + "prev" for f in fl} | {"d" + f for f in fl} | set(el.get("tests") or [f + "_t" for f in fl])
        if et == "nonlinear_dynamic":
            forms.append(("equation.mass", eq.get("mass")))
            if (eq.get("load") or "").strip():
                forms.append(("equation.load", eq["load"]))
            if eq.get("boundary_terms"):
                err("equation.boundary_terms", "Boundary integrals are not available for nonlinear dynamics yet: write "
                                               "boundary loads into the residual with inside(), or use a volume term.")
            try:
                if not 0 <= float((eq.get("time") or {}).get("rho_inf", 1.0)) <= 1:
                    raise ValueError
            except (ValueError, TypeError):
                err("equation.time.rho_inf", "rho_inf (spectral radius at infinity) must be between 0 and 1.")
        for key in ("nonlinear_residual", "nonlinear_jacobian"):
            if (eq.get(key) or "").strip():
                forms.append((f"equation.{key}", eq[key]))
        if et == "nonlinear_transient":
            weight = (eq.get("time") or {}).get("theta", 1.0)
            try:
                if not 0 <= float(weight) <= 1:
                    raise ValueError
            except (ValueError, TypeError):
                err("equation.time.theta", "Theta must be between 0 and 1.")
            known.add("theta")
        for i, term in enumerate(eq.get("boundary_terms", [])):
            field = f"equation.boundary_terms[{i}]"
            if term.get("boundary") not in bnames | {"whole boundary"}:
                err(field, "Select the whole boundary or a named boundary.")
            forms.append((field + ".residual", term.get("residual")))
            if term.get("jacobian"):
                forms.append((field + ".jacobian", term["jacobian"]))
        if (eq.get("energy") or "").strip():
            if eq.get("boundary_terms"):
                err("equation.boundary_terms", "Nonlinear boundary integrals require a residual and Jacobian.")
            forms = [("equation.energy", eq.get("energy"))]
        for f, e in forms:
            if not (e or "").strip():
                err(f, f"{f.split('.')[1].capitalize()} is empty.")
                continue
            if _code_problem(e):
                err(f, f"{f.split('.')[1].capitalize()}: {_code_problem(e)}.")
            unknown = _code_free_names(e) - known
            if unknown:
                warn(f, f"{f.split('.')[1].capitalize()} uses names that are not parameters or definitions: {', '.join(sorted(unknown))}.")
    else:
        terms = eq.get("terms", [])
        if not any(t.get("form") == "bilinear" for t in terms):
            err("equation.terms", "Add at least one bilinear term (the operator).")
        ids = set()
        for i, t in enumerate(terms):
            f = f"equation.terms[{i}]"
            tid = str(t.get("id", ""))
            if not _ID.match(tid):
                err(f, f"Term name '{tid}' is not a valid Python name.")
            if tid in ids:
                err(f, f"Term name '{tid}' is used twice.")
            ids.add(tid)
            fields = set((s.get("element") or {}).get("fields") or []) | set((s.get("element") or {}).get("tests") or [])
            python = t.get("mode") == "python" and (t.get("python") or "").strip()
            checks = [("coef", (t.get("coef") or "1.0").strip(), _expr_problem, _free_names)]
            if python:
                prob = _python_term_problem(t["python"], tid, t.get("form"))
                if prob:
                    err(f, f"Term '{tid}' Python: {prob}.")
                else:
                    unknown = _module_free_names(t["python"]) - known - fields - {"BilinearForm", "LinearForm"}
                    if unknown:
                        warn(f, f"Term '{tid}' Python uses unknown names: {', '.join(sorted(unknown))} (add them as parameters or in Definitions).")
            else:
                checks.insert(0, ("integrand", (t.get("integrand") or "").strip(), _integrand_problem, _free_names))
            for what, e, chk, names in checks:
                if not e:
                    err(f, f"Term '{tid}': the {what} is empty.")
                    continue
                if chk(e):
                    err(f, f"Term '{tid}' {what}: {chk(e)}.")
                    continue
                unknown = names(e) - known - fields
                if unknown:
                    warn(f, f"Term '{tid}' {what} uses unknown names: {', '.join(sorted(unknown))} (add them as parameters or in Definitions).")
            on = t.get("on", "all")
            if on.startswith("domain:") and on[7:] not in dnames:
                err(f, f"Term '{tid}' integrates over domain '{on[7:]}', which is not defined in Selections.")
            if on.startswith("boundary:") and on[9:] not in bnames | {"whole boundary"}:
                warn(f, f"Term '{tid}' integrates over boundary '{on[9:]}': make sure the mesh file tags it or define it in Selections.")
            role = t.get("role") or "stiffness"
            if t.get("form") == "bilinear" and et in ROLES_USED and role not in ROLES_USED[et]:
                err(f, f"Term '{tid}' has role '{role}', which a {et} study does not use (it uses "
                       f"{', '.join(ROLES_USED[et])}): the term would be left out. Change its role or remove it.")
            # t: only the loads of a time-dependent study are evaluated at the step time
            uses_t = _uses_t(s, _term_code(t)), _uses_t(s, t.get("coef") or "1.0")
            if any(uses_t) and (et not in ("transient", "dynamic") or t.get("form") == "bilinear"):
                where = " and ".join(w for w, u in zip(("form", "coefficient"), uses_t) if u)
                err(f, f"Term '{tid}': its {where} uses t, but " + (
                    f"a {et} study has no time." if et not in ("transient", "dynamic") else
                    "operators (bilinear terms) are assembled once per run, at t = 0; only loads (linear terms) may "
                    "depend on t."))
        if et in ("transient", "dynamic", "eigen") and not any(t.get("role") == "mass" for t in terms):
            err("equation.terms", f"A {et} study needs at least one bilinear term with role 'mass'.")
    for i, d in enumerate(eq.get("dirichlet", [])):
        f = f"equation.dirichlet[{i}]"
        on = (d.get("on") or "").strip()
        if on.startswith("lambda"):
            if _expr_problem(on):
                err(f, f"Dirichlet selection: {_expr_problem(on)}.")
        elif on not in bnames and on != "whole boundary":
            warn(f, f"Dirichlet condition on '{on}': make sure the mesh tags this boundary or define it in Selections.")
        if _expr_problem(str(d.get("value", "0.0"))):
            err(f, f"Dirichlet value: {_expr_problem(str(d.get('value')))}.")
        else:
            _value_names(f, "Dirichlet value", str(d.get("value") or "0.0"))
    for key, label, types in (("initial", "Initial value", ("transient", "dynamic", "nonlinear_transient", "nonlinear_dynamic")),
                              ("initial_velocity", "Initial velocity", ("nonlinear_dynamic",)),
                              ("initial_guess", "Initial guess", ("nonlinear",))):
        raw = eq.get(key) or "0.0"
        if isinstance(raw, dict) and et in types:   # several unknowns: one expression per field
            for fname, fv in raw.items():
                fv = str(fv or "0.0").strip()
                if _expr_problem(fv):
                    err(f"equation.{key}", f"{label} of {fname}: {_expr_problem(fv)}.")
                else:
                    _value_names(f"equation.{key}", f"{label} of {fname}", fv)
            continue
        v = str(raw).strip()
        if et in types:
            if _expr_problem(v):
                err(f"equation.{key}", f"{label}: {_expr_problem(v)}.")
            else:
                _value_names(f"equation.{key}", label, v)
    if not eq.get("dirichlet") and et in ("linear", "nonlinear", "eigen"):
        warn("equation.dirichlet", "No Dirichlet condition: unless reaction / mass terms make the operator invertible, the system is singular.")
    if et in ("transient", "dynamic", "nonlinear_transient", "nonlinear_dynamic"):
        tm = eq.get("time") or {}
        try:
            if float(tm.get("t_end", 0)) <= 0:
                err("equation.time", "End time must be positive.")
            if not tm.get("dt") and int(tm.get("n_steps", 0)) <= 0:
                err("equation.time", "Number of time steps must be positive.")
        except (TypeError, ValueError):
            err("equation.time", "Time settings must be numbers.")
    r = s.get("rom") or {}
    try:
        tol = float(r.get("tolerance", 1e-7))
        if not 0 < tol < 1:
            err("rom.tolerance", "POD tolerance must be between 0 and 1.")
        elif tol < 1e-12:
            warn("rom.tolerance", "Tolerances below about 1e-12 keep modes at round-off level; results may not be reproducible.")
    except (TypeError, ValueError):
        err("rom.tolerance", "POD tolerance must be a number.")
    for key in ("metrics", "hooks"):
        try:
            ast.parse(s.get(key) or "")
        except SyntaxError as e:
            err(key, f"{key.capitalize()} line {e.lineno}: Python syntax error ({e.msg}).")
    try:
        from skrom.workflow.hooks import STAGES
        for n in _defined_names(s.get("hooks") or ""):
            if n.startswith("after_") and n not in STAGES:
                warn("hooks", f"'{n}' is not a hook point; use one of {', '.join(STAGES)}.")
    except Exception:  # pragma: no cover
        pass
    return out


_FILE_FIELD = {"bilinear_forms.py": "weak-form terms", "linear_forms.py": "weak-form terms / residual",
               "properties.py": "Definitions", "domain.py": "mesh / selections / Dirichlet", "params.py": "parameters / sampler",
               "problem_def.py": "equation settings"}


def explain(exc, tb_text="", folder=None):
    """One readable sentence for a stage failure (the traceback stays available)."""
    name, msg = type(exc).__name__, str(exc)
    where = ""
    m = re.findall(r'File "([^"]+)", line (\d+)', tb_text)
    for f, ln in reversed(m):
        base = Path(f).name
        if base in _FILE_FIELD and (folder is None or Path(f).parent == Path(folder)):
            where = f" (in {base} line {ln}: {_FILE_FIELD[base]})"
            try:
                line = Path(f).read_text(encoding="utf-8").splitlines()[int(ln) - 1].strip()
                where += f": {line[:120]}"
            except Exception:
                pass
            break
    low = msg.lower()
    if name == "NameError":
        n = re.search(r"name '(\w+)'", msg)
        return f"'{n.group(1) if n else '?'}' is not defined{where}. Add it as a parameter or in Definitions, or fix the spelling."
    if name in ("SyntaxError", "IndentationError"):
        return f"Python syntax error{where}: {msg}."
    if name == "FileNotFoundError" and ("msh" in low or "mesh" in low or ".vtk" in low or ".xdmf" in low):
        return f"Mesh file not found: {msg}. Upload it in the Mesh panel."
    if name == "FileNotFoundError" and ("v_sel" in low or "rom_data" in low or "train_ref" in low):
        return "A previous stage has not run yet: run the snapshots (Run all) and Compute SVD first."
    if name == "KeyError" and folder is not None:
        return f"Unknown name {msg}{where}. If it is a boundary or domain, check the names in Selections or the tags in the mesh file."
    if "singular" in low or name == "LinAlgError":
        return f"The system matrix is singular{where}. Check the Dirichlet conditions (boundary names, components) and that coefficients are not zero over the parameter range."
    if "converge" in low or "nonconvergence" in low:
        return f"Newton did not converge{where}: {msg}. Try a better initial guess, load continuation, damping (alpha < 1) or a looser tolerance."
    if name == "MemoryError" or "unable to allocate" in low:
        return "Out of memory. Coarsen the mesh, reduce the number of snapshots or time steps, or use fewer modes."
    if name == "NotImplementedError" and "hyper" in low:
        return msg
    if "incompatible mesh and element" in low:
        return "This element cannot be used on this mesh class. Pick an element listed for the mesh in the Element field."
    if name == "ValueError" and "shape" in low:
        return f"Array shapes do not match{where}: {msg}. A common cause is a vector element with scalar terms (or the reverse)."
    return f"{name}: {msg}{where}"
