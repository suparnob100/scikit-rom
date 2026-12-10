"""Build the workbench record of a study from its scikit-rom problem folder.

TL;DR
-----
``build_record(study)`` runs inside ``problem_<name>/`` and returns the dictionary the
workbench UI draws: problem files, scikit-fem mesh statistics, outline and edges, field
frames probed with scikit-fem on a grid, POD modes, and the stored stage results
(``studio/{mesh,fom,basis,rom,hyper}.json``). Nothing here is synthetic: every number
comes from scikit-fem or from a scikit-rom stage that ran on this folder.
"""

import contextlib
import io
import json
import os
from pathlib import Path

import numpy as np

FILES = ("problem_def.py", "domain.py", "params.py", "properties.py", "bilinear_forms.py", "linear_forms.py")
CATEGORY = {"linear": "Stationary, linear", "transient": "Time dependent", "dynamic": "Structural dynamics",
            "nonlinear": "Stationary, nonlinear", "nonlinear_transient": "Time dependent, nonlinear",
            "nonlinear_dynamic": "Structural dynamics, nonlinear",
            "eigen": "Eigenfrequency"}


def functions(files):
    """Top-level functions and skfem forms of the problem files (name, kind, signature, source)."""
    import ast
    out = []
    for fname in ("properties.py", "bilinear_forms.py", "linear_forms.py", "domain.py", "params.py"):
        src = files.get(fname)
        if not src:
            continue
        try:
            tree = ast.parse(src)
        except SyntaxError:
            continue
        lines = src.splitlines()
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and not node.name.startswith("_"):
                start = min([d.lineno for d in node.decorator_list] + [node.lineno]) - 1
                deco = " ".join(ast.unparse(d) for d in node.decorator_list)
                kind = ("BilinearForm" if "Bilinear" in deco else "LinearForm" if "Linear" in deco
                        else "NonlinearForm" if "Nonlinear" in deco else "function")
                out.append({"name": node.name, "file": fname, "kind": kind,
                            "sig": "(" + ", ".join(a.arg for a in node.args.args) + ")",
                            "code": "\n".join(lines[start:node.end_lineno])})
    return out


def _load(name):
    f = Path("studio") / f"{name}.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


def _probes(basis, pts, chunk=64):
    """basis.probes in chunks (scikit-fem point location is dense in points x elements).

    For several fields (ElementComposite) the first field is drawn, via basis.split_bases().
    """
    import scipy.sparse as sp
    if hasattr(basis.elem, "elems"):
        sub, idx = basis.split_bases()[0], np.asarray(basis.split_indices()[0])
        sel = sp.csr_matrix((np.ones(idx.size), (np.arange(idx.size), idx)), shape=(idx.size, basis.N))
        return _probes(sub, pts, chunk) @ sel
    blocks = [basis.probes(pts[:, i:i + chunk]) for i in range(0, pts.shape[1], chunk)]
    return sp.vstack([sp.csr_matrix(b) for b in blocks]).tocsr() if blocks else None


def _hyper_methods(source, *, supports_gnat=True, has_boundary_forms=False, boundary_cubature=False):
    methods = {}
    # ECSW / ECM on the volume step residual come from the problem's base class (StepResidualHyperROM), not from
    # problem_def.py itself: a study that declares them inherits both unless it overrides them
    volume = "supports_volume_hyper = True" in source
    for method in ("deim", "ecsw", "ecm", "gnat"):
        _, declared, body = source.partition(f"def hyper_rom_solver_{method}(")
        if declared:
            methods[method] = "NotImplementedError" not in body.split("def ", 1)[0]
        else:
            methods[method] = volume and method in ("ecsw", "ecm")
    methods["gnat"] = methods["gnat"] and supports_gnat
    if has_boundary_forms:      # ECSW / ECM: boundary cubature, or the volume step residual with boundary terms in full
        volume = "supports_volume_hyper = True" in source
        methods = {method: enabled and (boundary_cubature or volume) and method in ("ecsw", "ecm")
                   for method, enabled in methods.items()}
    return methods


def minimal_record(study, files=None, error=None):
    """Record of a study that has not been built yet (no scikit-fem objects needed)."""
    from .codegen import _definition_names, render

    eq = study.get("equation", {})
    ps = study.get("parameters", [])
    if files is None:
        try:
            files = render(study)
        except Exception as exc:  # show the study anyway, with the generation error
            files, error = {}, error or f"{type(exc).__name__}: {exc}"
    files = {k: v for k, v in files.items() if k in FILES}
    has_boundary_forms = eq.get("type") in ("nonlinear", "nonlinear_transient") and bool(eq.get("boundary_terms"))
    definitions = _definition_names(study) if eq.get("type") == "nonlinear_transient" else {}
    hyper = _hyper_methods(files.get("problem_def.py", ""),
                           supports_gnat="transient_mass_correction" not in definitions,
                           has_boundary_forms=has_boundary_forms,
                           boundary_cubature="make_boundary_cubature" in definitions)
    return {
        "rel": f"problem_{study['name']}", "name": f"problem_{study['name']}", "study": study["name"],
        "category": study.get("category") or CATEGORY.get(eq.get("type"), "Study"), "doc": study.get("title", ""),
        "config": {k: study.get(k) for k in ("run", "rom", "hyper")}, "files": files, "functions": functions(files),
        "other_files": [], "notebooks": [], "problem_class": "StudioProblem",
        "hyper_implemented": hyper,
        "domain_keys": [], "n_dirichlet": 0, "mesh_class": (study.get("mesh") or {}).get("class", ""), "dim": 2,
        "n_vertices": 0, "n_elements": 0, "n_facets": 0, "n_boundary_facets": 0, "boundaries": [], "subdomains": [],
        "element": (study.get("element") or {}).get("name", ""), "n_dofs": 0, "n_qp": 0, "bbox": [[0, 1], [0, 1]],
        "regions": [], "param_names": [p["name"] for p in ps], "param_range": [[float(p["low"]), float(p["high"])] for p in ps],
        "n_params": len(ps), "transient": eq.get("type") in ("transient", "dynamic", "nonlinear_transient", "nonlinear_dynamic"),
        "solver": eq.get("type", ""), "stages": {}, "n_samples": 0, "n_train": 0, "n_test": 0, "snapshot_shape": [],
        "plot": "none", "frames": [], "vmin": 0.0, "vmax": 1.0, "err_range": [0, 0], "modes_range": [0, 0],
        "error": error, "pending": False,
    }


def stored_runs(prob, study, folder):
    """What scikit-rom has stored for this study: the physics fingerprint (Problem.checkpoint_version), how many of
    the runs the next full-model run will ask for are already in a checkpoint (and will be loaded, not solved),
    and the checkpoint files on disk. Keys follow masterclass / masterclass_parallel: sha1(mu bytes + version)."""
    import hashlib
    ver = getattr(prob, "checkpoint_version", None)
    from .codegen import n_runs
    n = n_runs(study)
    files = sorted((folder / "ckpt").glob("*.npz")) + sorted((folder / "fos_checkpoints").glob("*.npz"))
    out = {"fingerprint": str(ver or "").replace("studio-", ""), "n_planned": 0, "n_stored": 0,
           "n_files": len(files), "mb": round(sum(f.stat().st_size for f in files) / 2 ** 20, 2)}
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            params = prob.parameters(n)[0]
    except Exception:
        return out
    # the studio (masterclass, studio/parallel.py) loads ckpt/ only; fos_checkpoints/ is masterclass_parallel's own store
    have = {f.stem.rsplit("_h", 1)[-1] for f in sorted((folder / "ckpt").glob("*.npz"))}
    hit = 0
    for mu in params:
        b = np.asarray(mu, float).ravel().tobytes() + (b"\0" + str(ver).encode("utf-8") if ver is not None else b"")
        h = hashlib.sha1(b).hexdigest()
        hit += h[:10] in have
    out["n_planned"], out["n_stored"] = len(params), int(hit)
    return out


def build_record(study):
    from skrom.problem_classes import masterclass as master

    folder = Path.cwd()
    eq = study.get("equation", {})
    res = {"rel": f"problem_{study['name']}", "name": f"problem_{study['name']}",
           "category": study.get("category") or CATEGORY.get(eq.get("type"), "Study"),
           "doc": study.get("title", ""), "study": study["name"],
           "config": {k: study.get(k) for k in ("run", "rom", "hyper")}}
    res["files"] = {f: (folder / f).read_text(encoding="utf-8") for f in FILES if (folder / f).exists()}
    from .codegen import edited_files
    res["edited"] = edited_files(folder)            # hand-edited problem files (kept when the study regenerates)
    res["other_files"] = sorted(x for x in os.listdir(folder) if (folder / x).is_file() and x not in res["files"]
                                and not x.startswith("__") and x != "study.json")
    res["notebooks"] = sorted(x for x in os.listdir(folder) if x.endswith(".ipynb"))
    with contextlib.redirect_stdout(io.StringIO()):
        prob = master.get_problem(master.PROBLEM)
        dom = prob.domain()
    res["problem_class"] = type(prob).__name__
    res["data"] = stored_runs(prob, study, folder)
    supports_gnat = getattr(prob, "supports_gnat", True)
    has_boundary_forms = getattr(prob, "has_nonlinear_boundary_forms", not supports_gnat)
    boundary_cubature = getattr(prob, "supports_boundary_cubature", False)
    if has_boundary_forms:
        res["boundary_cubature"] = boundary_cubature
    res["hyper_implemented"] = _hyper_methods(res["files"].get("problem_def.py", ""),
                                              supports_gnat=supports_gnat, has_boundary_forms=has_boundary_forms,
                                              boundary_cubature=boundary_cubature)
    mesh, basis = dom["mesh"], dom["basis"]
    res["domain_keys"] = sorted(dom.keys())
    res["n_dirichlet"] = int(np.size(dom.get("dirichlet_boundary_dofs", [])))
    res["dirichlet_counts"] = [int(np.size(d)) for d in dom.get("dirichlet_sets", [])]   # dofs fixed by each condition
    res["mesh_class"] = type(mesh).__name__
    res["dim"] = int(mesh.dim())
    from .viz import field_layout
    _fields, _group = field_layout(study)     # named unknowns (e.g. ux, uy, p): the graphics pick one, or the speed
    res["fields"], res["field_group"] = _fields, (_group[0] if _group else None)
    res["field_display"] = _group[1][0] if _group and len(_group[1]) == 1 else None   # element.display: shown first, signed
    res["n_vertices"], res["n_elements"] = int(mesh.nvertices), int(mesh.nelements)
    res["n_facets"], res["n_boundary_facets"] = int(mesh.nfacets), int(mesh.boundary_facets().size)
    res["boundaries"] = sorted((mesh.boundaries or {}).keys())
    res["subdomains"] = sorted((mesh.subdomains or {}).keys())
    el = basis.elem
    res["element"] = f"ElementVector({type(el.elem).__name__})" if type(el).__name__ == "ElementVector" else type(el).__name__
    res["n_dofs"], res["n_qp"] = int(basis.N), int(basis.X.shape[-1])
    res["bbox"] = [[float(a), float(b)] for a, b in zip(mesh.p.min(axis=1), mesh.p.max(axis=1))]
    res["regions"] = sorted((dom.get("domains") or {}).keys())
    ps = study.get("parameters", [])
    res["param_names"] = [p["name"] for p in ps]
    res["param_range"] = [[float(p["low"]), float(p["high"])] for p in ps]
    res["n_params"] = len(ps)
    res["transient"] = eq.get("type") in ("transient", "dynamic", "nonlinear_transient", "nonlinear_dynamic")
    res["solver"] = {"linear": "skfem solve (condense)", "transient": "skrom theta_method", "dynamic": "skrom newmark_with_damping",
                     "nonlinear": "skrom solve_fom_newton", "nonlinear_transient": "Newton at each time step",
                     "nonlinear_dynamic": "skrom generalized_alpha_nonlinear (Newton per step)"}.get(eq.get("type"), eq.get("type", ""))
    res["functions"] = functions(res["files"])
    stages = {s: _load(s) for s in ("mesh", "fom", "basis", "rom", "hyper", "split", "greedy", "query", "sweep", "learn", "derived")}
    # results computed on another mesh (the mesh or element changed since they ran): set them aside, never mix them.
    # Each result is checked against the current number of dofs; whatever was built from a stale result is stale too.
    def ndof(fname, axis=-1):
        f = folder / "studio" / fname
        try:
            return int(np.load(f, mmap_mode="r").shape[axis]) if f.exists() else None
        except (OSError, ValueError):
            return None
    sizes = {"fom": int(stages["fom"]["snapshot_shape"][-1]) if stages["fom"] and stages["fom"].get("snapshot_shape") else None,
             "basis": ndof("V_sel.npy", 0), "rom": ndof("rom_solutions.npy"), "hyper": ndof("hyper_solutions.npy"),
             "query": ndof("query.npy")}
    after = {"fom": {"split", "greedy", "learn", "basis", "rom", "hyper", "query", "sweep", "derived"},
             "split": {"basis", "rom", "hyper", "learn", "derived"},
             "basis": {"rom", "hyper", "query", "sweep", "derived"}, "rom": {"derived"}}
    causes = {}                     # result -> why it no longer fits the study
    for k, n in sizes.items():
        if stages.get(k) and n is not None and n != basis.N:
            causes[k] = f"computed on a different mesh ({n:,} dofs; this mesh has {basis.N:,})"
    n_par = len(study.get("parameters", []))
    if stages["fom"] and stages["fom"].get("params"):       # runs made before a parameter was added or removed
        old_par = int(np.asarray(stages["fom"]["params"], float).reshape(len(stages["fom"]["params"]), -1).shape[1])
        if old_par != n_par:
            causes["fom"] = f"made with {old_par} parameter{'s' if old_par != 1 else ''}; the study now has {n_par}"
    if stages["split"] and stages["fom"] and len(stages["split"].get("train_mask", [])) != int(stages["fom"].get("n_samples", -1)):
        causes.setdefault("split", "made for a different set of full-model runs")
    # results trained or tested on the sets of an earlier split: lineage compares the split each was built on
    # (its data_id, which is the masks), so applying the same split again does not hide them
    # identity: results computed for another version of the study (a source, a coefficient, a boundary condition
    # changed with the same mesh), or built on inputs that were recomputed since (skrom.studio.lineage)
    from skrom.studio import lineage
    version = getattr(prob, "checkpoint_version", None)
    res["version"] = version        # the server rebuilds a record made under another fingerprint (Studio.workbench)
    for k, why in lineage.check(version, stages, folder).items():
        causes.setdefault(k, why)
    stale = {}
    for k, why in causes.items():
        for j in {k} | after.get(k, set()):
            if stages.get(j):
                stale.setdefault(j, why if j == k else f"built on the {k} above")
    if stale:
        names = {"fom": "full-model runs", "split": "dataset split", "greedy": "greedy sampling", "learn": "learning curve",
                 "basis": "basis", "rom": "ROM results", "hyper": "hyper-reduction", "query": "online query", "sweep": "sweep",
                 "derived": "derived quantities"}
        first = next(k for k in ("fom", "split", "basis", "rom", "hyper", "query") if k in stale or k == "query")
        redo = {"fom": "run the full model again (Snapshots > Run full model)", "split": "run the full model again (Snapshots > Run full model; it applies the split set in step 1, and stored runs load)",
                "basis": "compute the basis again (Basis stage)", "rom": "run Evaluate ROM again (Results)",
                "hyper": "train the hyper-reduction again", "query": "run the online query again"}[first]
        groups = {}
        for k in names:
            if k in causes and k in stale:
                groups.setdefault(causes[k], []).append(k)
        parts = [f"{', '.join(names[k] for k in ks)} ({why})" for why, ks in groups.items()]
        follow = [names[k] for k in names if k in stale and k not in causes]
        res["stale"] = ("Not shown, because they no longer fit the study: " + "; ".join(parts)
                        + (f"; and what was built on them: {', '.join(follow)}" if follow else "") + f". Start by: {redo}.")
        stages = {k: (None if k in stale else v) for k, v in stages.items()}
    stale_all = "basis" in stale or "fom" in stale
    res["stages"] = {k: v for k, v in stages.items() if v}
    if res["stages"].get("mesh") and "quality" not in res["stages"]["mesh"]:    # meshed before quality was recorded
        try:
            from .viz import mesh_quality
            res["stages"]["mesh"] = dict(res["stages"]["mesh"], quality=mesh_quality(mesh))
        except Exception:
            pass
    exf = folder / "ROM_data" / "experiments.jsonl"
    res["experiments"] = [json.loads(l) for l in exf.read_text(encoding="utf-8").splitlines() if l.strip()][-60:] if exf.exists() else []
    res["stages"]["compare"] = None if stale_all else lineage.load_comparison(version, folder)
    res["stages"]["hyper_by"] = {} if stale_all else {m: h for m in ("ecsw", "ecm", "deim", "gnat")
                                                      if (h := _load(f"hyper_{m}"))
                                                      and "hyper" not in lineage.check(version, {**stages, "hyper": h}, folder)}
    # Compute SVD of a hyper-reduction training matrix (ECSW / ECM / DEIM / GNAT): its singular values, for choosing the training modes
    res["stages"]["hyper_svd"] = {} if stale_all else {m: h for m in ("ecsw", "ecm", "deim", "gnat")
                                                       if (h := _load(f"hyper_{m}_svd"))
                                                       and "hyper" not in lineage.check(version, {**stages, "hyper": h}, folder)}
    res["stages"]["hyper_trained"] = {} if stale_all else {
        m: trained for m in lineage.HYPER_METHODS
        if (trained := lineage.load_hyper_training(m, folder))
        and "hyper" not in lineage.check(version, {**stages, "hyper": trained}, folder)
    }

    res["stages"]["sampling_timing_by"] = lineage.sampling_timings(res["stages"]["hyper_trained"], folder)

    # ------------------------------------------------------------ geometry for the graphics window
    lo, hi = mesh.p.min(axis=1), mesh.p.max(axis=1)
    if res["dim"] == 2:
        w, h = hi[0] - lo[0], hi[1] - lo[1]
        bf = mesh.facets[:, mesh.boundary_facets()]
        seg = mesh.p[:, bf][:, :, :: max(1, bf.shape[1] // 1500)]
        res["outline"] = np.round(np.stack([(seg[0, 0] - lo[0]) / w, (hi[1] - seg[1, 0]) / h,
                                            (seg[0, 1] - lo[0]) / w, (hi[1] - seg[1, 1]) / h], 1), 4).tolist()
        edges = mesh.facets[:, :: max(1, mesh.nfacets // 2500)]
        res["edges"] = np.round(np.stack([(mesh.p[0, edges[0]] - lo[0]) / w, (hi[1] - mesh.p[1, edges[0]]) / h,
                                          (mesh.p[0, edges[1]] - lo[0]) / w, (hi[1] - mesh.p[1, edges[1]]) / h], 1), 4).tolist()
        res["edges_shown"] = int(edges.shape[1])

    # ------------------------------------------------------------ snapshots
    fom = stages["fom"]
    fos = None
    if fom and (folder / "ROM_data" / "fos_solutions.npy").exists():
        fos = np.load(folder / "ROM_data" / "fos_solutions.npy", mmap_mode="r", allow_pickle=True)
        P = np.asarray(fom["params"], float).reshape(len(fom["params"]), -1)
        sp_ = stages["split"]
        tm = np.asarray((sp_ or fom)["train_mask"], bool)
        te = np.asarray((sp_ or fom)["test_mask"], bool)
        res["n_samples"], res["n_train"], res["n_test"] = int(P.shape[0]), int(tm.sum()), int(te.sum())
        res["snapshot_shape"] = list(fos.shape)
        test_idx = np.flatnonzero(te)
        pick = test_idx[np.linspace(0, len(test_idx) - 1, min(5, len(test_idx))).astype(int)]
        res["shown_params"] = P[pick].tolist()
        res["shown_test"] = [int(np.searchsorted(test_idx, i)) for i in pick]
    else:
        res["n_samples"] = res["n_train"] = res["n_test"] = 0
        res["snapshot_shape"] = []
        pick = []

    def last_state(u):
        u = np.asarray(u, float)
        return u[-1] if u.ndim == 2 else u

    rom_sol = np.load(folder / "studio" / "rom_solutions.npy", mmap_mode="r") if stages["rom"] and (folder / "studio" / "rom_solutions.npy").exists() else None
    hf = folder / "studio" / "hyper_solutions.npy"
    hyp_sol = np.load(hf, mmap_mode="r") if stages["hyper"] and hf.exists() else None
    hyper_solutions = {m: np.load(path, mmap_mode="r") for m in res["stages"]["hyper_by"]
                       if (path := lineage.hyper_solution_path(folder, m)).exists()}
    shown_test = res.get("shown_test", [])
    qf = lineage.query_solution_path(folder, stages["query"] or {})
    qsol = np.load(qf) if stages["query"] and qf.exists() else None
    V = np.load(folder / "studio" / "V_sel.npy", mmap_mode="r") if stages["basis"] and (folder / "studio" / "V_sel.npy").exists() else None
    if res["dim"] == 1:
        xs = np.linspace(lo[0], hi[0], 160)
        Pm = _probes(basis, xs[None, :])
        res["x"] = [float(lo[0]), float(hi[0])]
        if fos is not None and fos.ndim == 3:
            res["plot"] = "spacetime"
            rows = np.linspace(0, fos.shape[1] - 1, 36).astype(int)
            res["frames"] = [[(Pm @ np.asarray(fos[i][t], float)).tolist() for t in rows] for i in pick]
            def sample_hyper(sol):
                return [[(Pm @ np.asarray(sol[j][t], float)).tolist() for t in rows] for j in shown_test]
            if rom_sol is not None:
                res["rom_frames"] = sample_hyper(rom_sol)
        else:
            res["plot"] = "curve"
            res["frames"] = [(Pm @ np.asarray(fos[i], float)).tolist() for i in pick] if fos is not None else []
            if qsol is not None:
                res["query_frame"] = [(Pm @ np.asarray(last_state(qsol), float)).tolist()]
            if rom_sol is not None:
                res["rom_frames"] = [(Pm @ np.asarray(rom_sol[j], float)).tolist() for j in shown_test]
                res["err_frames"] = [np.abs(Pm @ (np.asarray(fos[i], float) - np.asarray(rom_sol[j], float))).tolist() for i, j in zip(pick, shown_test)]
            def sample_hyper(sol):
                return [(Pm @ np.asarray(sol[j], float)).tolist() for j in shown_test]
        if V is not None:
            res["modes"] = [(Pm @ np.asarray(V[:, k], float)).tolist() for k in range(min(4, V.shape[1]))]
    else:
        if res["dim"] == 3:
            span = hi - lo
            ax = np.sort(np.argsort(-span)[:2])
            mid = (lo + hi) / 2
            third = 3 - ax.sum()
            res["slice"] = {"axes": ax.tolist(), "through": "xyz"[third] + " = %.3g" % mid[third]}
        else:
            ax, mid = np.array([0, 1]), (lo + hi) / 2
        w, h = hi[ax[0]] - lo[ax[0]], hi[ax[1]] - lo[ax[1]]
        nx = 64 if w >= h else max(8, int(round(64 * w / h)))
        ny = min(48, max(4, int(round(nx * h / w))) if w >= h else 64)
        gx = lo[ax[0]] + (np.arange(nx) + 0.5) / nx * w
        gy = hi[ax[1]] - (np.arange(ny) + 0.5) / ny * h
        GX, GY = np.meshgrid(gx, gy)
        full = np.repeat(mid[:, None], GX.size, axis=1).astype(float)
        full[ax[0]], full[ax[1]] = GX.ravel(), GY.ravel()
        finder = mesh.element_finder()
        inside = np.zeros(GX.size, bool)
        for k in range(GX.size):
            try:
                inside[k] = finder(*full[:, k:k + 1]).size > 0
            except ValueError:
                inside[k] = False
        pts = full[:, inside]
        Pm = _probes(basis, pts)
        ncomp = Pm.shape[0] // max(1, pts.shape[1]) if Pm is not None else 1

        from .viz import field_layout, scalar_of
        fields, group = field_layout(study)
        if len(fields) != ncomp:                 # the probes do not give one row block per named field
            fields, group = [], None

        def grid(u):
            v = np.full(GX.size, np.nan)
            vals = Pm @ np.asarray(u, float)
            v[inside] = scalar_of(vals.reshape(ncomp, -1), "mag", fields, group)[0] if ncomp > 1 else vals
            return v.reshape(ny, nx).tolist()

        res["plot"], res["grid"] = "grid", [nx, ny]
        res["frames"] = [grid(last_state(fos[i])) for i in pick] if fos is not None else []
        if qsol is not None:
            res["query_frame"] = [grid(last_state(qsol))]
        if rom_sol is not None:
            res["rom_frames"] = [grid(last_state(rom_sol[j])) for j in shown_test]
            res["err_frames"] = [grid(np.abs(last_state(fos[i]) - last_state(rom_sol[j]))) for i, j in zip(pick, shown_test)]
        def sample_hyper(sol):
            return [grid(last_state(sol[j])) for j in shown_test]
        if V is not None:
            res["modes"] = [grid(V[:, k]) for k in range(min(4, V.shape[1]))]
    def hyper_points(hy):
        if not hy or not hy.get("active_elements"):
            return []
        cen = mesh.p[:, mesh.t].mean(axis=1)[:, np.asarray(hy["active_elements"], int)]
        if res["dim"] == 1:
            return np.round(np.stack([(cen[0] - lo[0]) / (hi[0] - lo[0]), np.full(cen.shape[1], 0.5)], 1), 4).tolist()
        a0, a1 = res["slice"]["axes"] if res["dim"] == 3 else [0, 1]
        return np.round(np.stack([(cen[a0] - lo[a0]) / (hi[a0] - lo[a0]), (hi[a1] - cen[a1]) / (hi[a1] - lo[a1])], 1), 4).tolist()

    res["hyper_points"] = hyper_points(stages["hyper"])
    sampling = {**res["stages"]["hyper_by"], **res["stages"]["hyper_trained"]}
    res["hyper_points_by"] = {m: hyper_points(h) for m, h in sampling.items()}
    if hyp_sol is not None:
        res["hyper_frames"] = sample_hyper(hyp_sol)
    b = stages["basis"]
    if b:
        res["svd"] = {"n_at_tol": b["n_sel"], "singular_values": b["singular_values"][:60],
                      "relative_error": b["relative_error"][:60], "tolerance": b["tolerance"]}
    # the workbench draws values quantized to 0..250 (-1 outside the mesh)
    def rng(key):
        v = np.array([x for f in res.get(key, []) for x in np.ravel(f) if x == x], float)
        return (float(v.min()), float(v.max())) if v.size else (0.0, 0.0)

    def quant(key, lo_hi):
        lo_, hi_ = lo_hi
        span = (hi_ - lo_) or 1.0
        res[key] = [np.where(np.isnan(a := np.asarray(f, float)), -1, np.round((a - lo_) / span * 250, 1)).tolist() for f in res.get(key, [])]

    method_keys = {}
    for method, sol in hyper_solutions.items():
        key = method_keys[method] = f"hyper_frames_{method}"
        res[key] = sample_hyper(sol)
    vr = rng("frames")
    for key in ("rom_frames", "hyper_frames", *method_keys.values()):
        if res.get(key):
            vr2 = rng(key)
            vr = (min(vr[0], vr2[0]), max(vr[1], vr2[1]))
    res["vmin"], res["vmax"] = vr
    res["err_range"] = list(rng("err_frames"))
    res["modes_range"] = list(rng("modes"))
    quant("frames", vr)
    quant("rom_frames", vr)
    quant("hyper_frames", vr)
    for key in method_keys.values():
        quant(key, vr)
    res["hyper_frames_by"] = {method: res.pop(key) for method, key in method_keys.items()}
    if stages["hyper"] and hyp_sol is not None:
        res["hyper_frames_by"].setdefault(stages["hyper"]["method"], res["hyper_frames"])
    quant("query_frame", vr)
    quant("err_frames", res["err_range"])
    quant("modes", res["modes_range"])
    return res
