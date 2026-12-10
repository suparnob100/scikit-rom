"""PyVista views of a study for the workbench graphics window.

TL;DR
-----
``python -m skrom.studio.render <view.json> <out.html>`` (run inside ``problem_<name>/``) builds
a PyVista grid from the scikit-fem mesh (``skfem.io.meshio.to_meshio`` -> ``pyvista.from_meshio``),
attaches the requested field (snapshot, ROM, |FOM - ROM|, POD mode, online query) or the
hyper-reduction element set, and writes an interactive vtk.js scene with
``plotter.trame.export_html``.
"""

import contextlib
import io
import json
import os
import sys
from pathlib import Path

import numpy as np
from .lineage import hyper_solution_path, load_hyper_training
from .viz import scalar_of, study_fields

STUDIO = Path("studio")
INTERACTIVE_LIMIT = 400_000        # cells; larger meshes are shown as a static PyVista screenshot


_DOMAIN = {"key": None, "value": None}       # the last domain built, reused while the problem folder is unchanged


def _folder_key(folder):
    """Changes whenever a file of the problem folder (or its studio mesh record) changes."""
    files = [f for f in Path(folder).iterdir() if f.is_file()] + [Path(folder) / "studio" / "mesh.json"]
    return str(Path(folder).resolve()), tuple(sorted((f.name, f.stat().st_mtime_ns) for f in files if f.exists()))


def _domain():
    from skrom.problem_classes import masterclass as master
    key = _folder_key(".")
    if _DOMAIN["key"] == key:
        return _DOMAIN["value"]
    with contextlib.redirect_stdout(io.StringIO()):
        dom = master.get_problem(master.PROBLEM).domain()
    _DOMAIN.update(key=key, value=dom)
    return dom


# ---- long-lived renderer ----------------------------------------------------------------------------------------
# ``python -m skrom.studio.render --serve`` keeps pyvista, trame, scikit-fem and skrom imported (about 4 s of a
# fresh process) and renders one view per request line {"cwd", "spec", "out"} on stdin, answering {"ok": true} or
# {"error": "..."} on stdout. Moving to another problem folder, or a change of its files, drops the modules
# imported from the old folder and points masterclass at the new one, as a fresh process would see it.
_SERVED = {"folder": None, "key": None}


def _enter(folder):
    import importlib
    folder = Path(folder).resolve()
    key = _folder_key(folder)
    if _SERVED["folder"] == folder and _SERVED["key"] == key:
        os.chdir(folder)
        if str(folder) not in sys.path:
            sys.path.insert(0, str(folder))
        return
    old = _SERVED["folder"]
    for name, mod in list(sys.modules.items()):
        f = getattr(mod, "__file__", None)
        if name.startswith("_skrom_local_problem_def_") or (f and old and Path(f).resolve().parent == old) \
                or (f and Path(f).resolve().parent == folder):
            del sys.modules[name]
    if old and str(old) in sys.path:
        sys.path.remove(str(old))
    os.chdir(folder)
    sys.path.insert(0, str(folder))
    from skrom.problem_classes import masterclass as master
    for d in (old, folder):                                # their problem_def.py registers again on first use
        if d:
            master.PROBLEM_REGISTRY.pop(d.name, None)
    master.cwd = folder                                    # masterclass reads its problem from the folder it starts in
    master.PROBLEM, master.PROBLEM_DIR = (folder.name, folder) if folder.name.startswith("problem_") else (None, None)
    importlib.invalidate_caches()
    _DOMAIN.update(key=None, value=None)
    _SERVED.update(folder=folder, key=key)


def serve():
    import gc
    import tempfile
    home = tempfile.gettempdir()
    os.chdir(home)
    proto = sys.stdout
    sys.stdout = sys.stderr                                 # library prints must not mix with the replies
    import pyvista  # noqa: F401  (imported once, up front)
    for mod in ("trame_pyvista", "trame_vtk", "skfem.io.meshio", "skrom.problem_classes.masterclass"):
        try:
            __import__(mod)
        except Exception:
            pass
    proto.write(json.dumps({"ready": True}) + "\n")
    proto.flush()
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            req = json.loads(line)
            _enter(req["cwd"])
            render(json.loads(Path(req["spec"]).read_text(encoding="utf-8")), Path(req["out"]))
            reply = {"ok": True}
        except BaseException as exc:                       # report and keep serving
            reply = {"error": f"{type(exc).__name__}: {exc}".strip().splitlines()[-1][-600:]}
        finally:                                           # Windows: leave the folder, close memory-mapped .npy files,
            os.chdir(home)                                 # so the studio can still rewrite or delete the study
            gc.collect()
        proto.write(json.dumps(reply) + "\n")
        proto.flush()


def _test_ids():
    f = STUDIO / "split.json"
    masks = json.loads((f if f.exists() else STUDIO / "fom.json").read_text(encoding="utf-8"))
    return np.flatnonzero(np.asarray(masks["test_mask"], bool))


def _vector(view):
    """Solution vector for the view (last time step for histories)."""
    kind, i = view["kind"], int(view.get("sample", 0))
    if kind == "mode":
        return np.asarray(np.load(STUDIO / "V_sel.npy", mmap_mode="r")[:, i])
    if kind == "query":
        from . import lineage

        u = np.load(lineage.query_solution_path(Path("."), lineage.load("query"), i if "sample" in view else None))
    else:
        fos = np.load("ROM_data/fos_solutions.npy", mmap_mode="r", allow_pickle=True)
        if kind == "fom":
            u = np.asarray(fos[i])
        else:
            def red(fname):
                return np.asarray(np.load(STUDIO / fname, mmap_mode="r")[i])
            if kind in ("rom", "err", "hdiff"):
                rom = red("rom_solutions.npy")
            if kind in ("hyper", "herr", "hdiff"):
                hyp = np.asarray(np.load(hyper_solution_path(Path("."), view.get("method")), mmap_mode="r")[i])
            u = {"rom": lambda: rom, "err": lambda: np.asarray(fos[_test_ids()[i]]) - rom,
                 "hyper": lambda: hyp, "herr": lambda: np.asarray(fos[_test_ids()[i]]) - hyp,
                 "hdiff": lambda: rom - hyp}[kind]()
    u = np.asarray(u, float)
    if u.ndim == 2:
        t = view.get("time")
        u = u[-1] if t in (None, "", "last") else u[int(t)]
    return u


ERR_KINDS = ("err", "herr", "hdiff")


def _shape_view(view):
    """The solution an error view is drawn on when deformed: the full model for |FOM - ROM| and
    |FOM - hyper-ROM|, the Galerkin ROM for |ROM - hyper-ROM|."""
    if view["kind"] == "hdiff":
        return dict(view, kind="rom")
    return dict(view, kind="fom", sample=int(_test_ids()[int(view.get("sample", 0))]))


def _warp_scale(mesh, mag, kind, view):
    """Displacement factor: true scale when the displacement is large, exaggerated when small; a POD mode
    has no physical amplitude (unit norm), so its largest displacement is drawn at a quarter of the body's
    smallest side (a slender body would fold through itself if scaled by its length)."""
    ext = mesh.p.max(axis=1) - mesh.p.min(axis=1)
    L = float(np.linalg.norm(ext))
    fit = 0.25 * float(ext[ext > 0].min()) / mag.max()
    if kind == "mode":
        return fit
    return float(view.get("scale") or (1.0 if mag.max() >= 0.05 * L else 1.2 * fit))


SIDE_NAMES = {"fom": "Full model", "rom": "Galerkin ROM", "err": "|FOM - ROM|", "hyper": "Hyper-ROM",
              "herr": "|FOM - hyper-ROM|", "hdiff": "|ROM - hyper-ROM|"}


def _query_vector_pair(view):
    """(u_fom, u_rom, method) for a query row."""
    from . import lineage
    q_res = lineage.load("query")
    if not q_res:
        raise ValueError("No parameter query results found.")
    sample = int(view.get("sample", 0))
    rows = (q_res.get("rows") if q_res.get("field_file") else None) or [q_res]
    if not 0 <= sample < len(rows):
        sample = 0
    row = rows[sample]
    mu = row.get("mu", [])
    version = lineage.current_version(Path("."))
    fom_path = lineage.query_fom_path(mu, version, Path("."))
    if not fom_path or not fom_path.is_file():
        raise ValueError(f"No saved full-model reference for query at mu = {mu}.")
    with np.load(fom_path, allow_pickle=False) as saved:
        u_fom = saved["field"]
    u_rom = np.load(lineage.query_solution_path(Path("."), q_res, sample))
    u_fom = np.asarray(u_fom, float)
    u_rom = np.asarray(u_rom, float)
    if u_fom.shape != u_rom.shape and u_rom.ndim == 2 and u_rom.T.shape == u_fom.shape:
        u_rom = u_rom.T
    t = view.get("time")
    if u_fom.ndim == 2:
        u_fom = u_fom[-1] if t in (None, "", "last") else u_fom[int(t)]
    if u_rom.ndim == 2:
        u_rom = u_rom[-1] if t in (None, "", "last") else u_rom[int(t)]
    method = row.get("method") or view.get("method") or "rom"
    return u_fom, u_rom, method


def side_panels(view):
    """Panels of the side-by-side view: the full model, then each reduced model and its error."""
    have_hyper = hyper_solution_path(Path("."), view.get("method")).exists()
    want = view.get("panels") or (["fom", "rom", "err"] + (["hyper", "herr"] if have_hyper and view.get("hyper") else []))
    return [k for k in want if k in SIDE_NAMES and (k not in ("hyper", "herr", "hdiff") or have_hyper)]


def side_fields(view, basis):
    """Vertex values for each panel: (key, title, values per component (ncomp x nv))."""
    from skrom.studio.viz import vertex_matrix
    P = vertex_matrix(basis)
    nv = basis.mesh.nvertices
    if view.get("source") == "query":
        u_fom, u_rom, method = _query_vector_pair(view)
        rom_name = "Galerkin ROM" if method in (None, "", "none") else f"{str(method).upper()} ROM"
        vals_fom = (P @ u_fom).reshape(-1, nv)
        vals_rom = (P @ u_rom).reshape(-1, nv)
        vals_err = np.abs(vals_fom - vals_rom)
        return [
            ("fom", "Full model", vals_fom),
            ("rom", rom_name, vals_rom),
            ("err", f"|FOM - {rom_name}|", vals_err),
        ]
    i = int(view.get("sample", 0))
    out = []
    for k in side_panels(view):
        v = dict(view, kind=k, sample=_test_ids()[i] if k == "fom" else i)
        vals = (P @ _vector(v)).reshape(-1, nv)
        if k in ("err", "herr", "hdiff"):
            vals = np.abs(vals)
        title = SIDE_NAMES[k]
        if view.get("method") and k in ("hyper", "herr", "hdiff"):
            title = title.replace("hyper-ROM", view["method"].upper()).replace("Hyper-ROM", view["method"].upper() + " ROM")
        out.append((k, title, vals))
    return out


def plot_side(view, window=(1500, 520)):
    """PyVista Plotter with one linked subplot per panel (shared colour range for the solution panels)."""
    import pyvista as pv
    from skfem.io.meshio import to_meshio
    pv.OFF_SCREEN = True
    dom = _domain()
    mesh, basis = dom["mesh"], dom["basis"]
    dim = mesh.p.shape[0]
    fields = side_fields(view, basis)
    comp = view.get("comp", "mag")

    named, group = study_fields()                # named unknowns (ux, uy, p); "fields" above are the panels

    def scal(vals):
        if named and len(named) == vals.shape[0]:    # named unknowns: the chosen field, or the speed of (ux, uy)
            return scalar_of(vals, comp, named, group)[0]
        if vals.shape[0] > 1 and comp not in (None, "", "mag") and int(comp) < vals.shape[0]:
            return vals[int(comp)]
        return np.linalg.norm(vals, axis=0) if vals.shape[0] > 1 else vals[0]

    # deformed panels: a solution on its own displacement, an error on the solution it is measured against
    # (|FOM - ROM| on the full model, |ROM - hyper-ROM| on the ROM), all with one factor
    own = {k: v for k, _, v in fields if k in ("fom", "rom", "hyper")}
    vector = not named and bool(fields) and fields[0][2].shape[0] == dim > 1
    shape_of = {"fom": "fom", "rom": "rom", "hyper": "hyper", "err": "fom", "herr": "fom", "hdiff": "rom"}
    scale = None
    if view.get("deform") and vector and own:
        mag = np.linalg.norm(own.get("fom", next(iter(own.values()))), axis=0)
        if mag.max() > 0:
            scale = _warp_scale(mesh, mag, "fom", view)

    sol = [scal(v) for k, _, v in fields if k in ("fom", "rom", "hyper")]
    lo, hi = (float(min(a.min() for a in sol)), float(max(a.max() for a in sol))) if sol else (0.0, 1.0)
    # every |error| panel shares one colour range and one x1e-k scale, so the panels compare at a glance
    emax = max((float(scal(v).max()) for k, _, v in fields if k in ("err", "herr", "hdiff")), default=0.0)
    e10 = int(np.floor(np.log10(emax))) if emax > 0 and not 1e-2 <= emax < 1e3 else 0   # the web colour bar has no number format: scale
    pl = pv.Plotter(off_screen=True, shape=(1, len(fields)), window_size=window, border=False)
    edges = mesh.nelements <= int(view.get("edge_limit", 1500))      # three panels: thinner meshes only
    for j, (k, name, vals) in enumerate(fields):
        pl.subplot(0, j)
        pl.set_background("white")
        g = pv.from_meshio(to_meshio(mesh))
        if dim == 2:
            g.points[:, 2] = 0.0
        ref = own.get(shape_of.get(k)) if scale else None
        if ref is not None:
            g.point_data["_displacement"] = np.c_[ref.T, np.zeros((ref.shape[1], 3 - dim))]
            g = g.warp_by_vector("_displacement", factor=scale)
        a = scal(vals)
        err = k in ("err", "herr", "hdiff")
        if err:
            name = f"Absolute error {name}" + (f" x1e{e10}" if e10 else "")   # the VTK font may drop the '|' bars
            a = a / 10.0 ** e10
        g.point_data[name] = a
        clim = [0.0, emax / 10.0 ** e10 or 1.0] if err else [lo, hi]
        pl.add_mesh(g, scalars=name, cmap="magma_r" if err else "turbo", clim=clim, show_edges=edges, edge_color="#2b3846",
                    line_width=0.3, smooth_shading=dim == 3,
                    scalar_bar_args=dict(title=name, vertical=False, position_x=0.12, position_y=0.04, width=0.76, height=0.08,
                                         fmt="%.1e" if err else "%.3g", title_font_size=13, label_font_size=11, color="#1f2328", n_labels=2))
        label = name + (f"  (deformed x{scale:.3g})" if ref is not None and k == "fom" else "")
        pl.add_text(label, position="upper_left", font_size=10, color="#1f2328")
        if dim == 2:
            pl.view_xy()
        else:
            pl.view_isometric()
        pl.reset_camera()
    pl.link_views()
    return pl


def render_side(view, out):
    pl = plot_side(view)
    if view.get("png"):
        pl.screenshot(str(Path(out).with_suffix(".png")))
    try:
        pl.trame.export_html(str(out)) if hasattr(pl, "trame") else pl.export_html(str(out))
    except Exception:                       # no multi-view vtk.js export: a static picture instead
        import base64
        png = Path(out).with_suffix(".png")
        pl.screenshot(str(png))
        b64 = base64.b64encode(png.read_bytes()).decode()
        Path(out).write_text(f"<html><body style='margin:0;background:#fff'><img src='data:image/png;base64,{b64}' "
                             f"style='width:100%;height:100%;object-fit:contain'></body></html>", encoding="utf-8")
    Path(out).with_suffix(".meta.json").write_text(json.dumps({"scalar": None, "clim": None, "cmap": None,
                                                                 "title": view.get("title", "")}), encoding="utf-8")
    pl.close()


def render(view, out):
    if view.get("kind") == "side":
        return render_side(view, out)
    import pyvista as pv
    from skfem.io.meshio import to_meshio
    from skrom.studio.viz import vertex_matrix

    pv.OFF_SCREEN = True
    dom = _domain()
    mesh, basis = dom["mesh"], dom["basis"]
    dim = mesh.p.shape[0]
    grid = pv.from_meshio(to_meshio(mesh))
    if dim == 2:
        grid.points[:, 2] = 0.0
    n_el = mesh.nelements
    edges = n_el <= int(view.get("edge_limit", 6000))
    pl = pv.Plotter(off_screen=True, window_size=(820, 480))
    pl.set_background("white")
    title = view.get("title", "")
    kind = view["kind"]
    meta = {"scalar": None, "clim": None, "cmap": None}
    bar = dict(vertical=True, position_x=0.84, position_y=0.12, width=0.05, height=0.72, fmt="%.3g",
               title_font_size=15, label_font_size=13, color="#1f2328", n_labels=5)

    clip = view.get("clip") if dim == 3 else None

    def cut(ds):
        """Clip a 3D data set with the plane chosen in the graphics toolbar (keeps the lower side)."""
        nonlocal title
        if not clip:
            return ds
        ax = "xyz".index(clip.get("axis", "x"))
        lo_, hi_ = float(mesh.p[ax].min()), float(mesh.p[ax].max())
        pos = lo_ + min(0.98, max(0.02, float(clip.get("pos", 0.5)))) * (hi_ - lo_)
        origin = [float(c) for c in grid.center]
        origin[ax] = pos
        normal = [0.0, 0.0, 0.0]
        normal[ax] = 1.0
        pl.add_mesh(grid.extract_surface().extract_feature_edges(boundary_edges=True, feature_edges=True, manifold_edges=False, feature_angle=30),
                    color="#9aa4ae", line_width=1)
        if "clip" not in title:
            title += f"  (clip {'xyz'[ax]} = {pos:.3g})"
        return ds.clip(normal=normal, origin=origin)

    if kind == "mesh":
        dense = n_el > 6000          # the vtk.js export ignores edge opacity: draw dense meshes as surface + outline
        pl.add_mesh(cut(grid), color="#c9d8e8", show_edges=not dense, edge_color="#4a5a6a", line_width=0.6, lighting=True)
        if dense:
            surf = grid.extract_surface() if dim == 3 else grid
            pl.add_mesh(surf.extract_feature_edges(boundary_edges=True, feature_edges=dim == 3, manifold_edges=False, feature_angle=30),
                        color="#1f2328", line_width=1.5)
            title = title or f"{n_el:,} elements (edges hidden at this density)"
        for name, facets in (mesh.boundaries or {}).items():
            if view.get("boundary") == name:
                seg = mesh.facets[:, facets]
                pts = mesh.p[:, seg].reshape(dim, -1).T
                if dim == 2:
                    pts = np.c_[pts, np.zeros(len(pts))]
                pl.add_points(pts, color="#d0342c", point_size=7, render_points_as_spheres=True)
    elif kind == "active":
        method = view.get("method")
        hf = STUDIO / f"hyper_{method}.json"
        hy = load_hyper_training(method) or json.loads((hf if hf.exists() else STUDIO / "hyper.json").read_text(encoding="utf-8"))
        flag = np.zeros(n_el)
        flag[np.asarray(hy["active_elements"], int)] = 1.0
        grid.cell_data["active"] = flag
        pl.add_mesh(grid, color="#e4e9ef", show_edges=edges, edge_color="#8a97a6", line_width=0.4, opacity=1.0 if dim == 2 else 0.25)
        sel = grid.threshold(0.5, scalars="active")
        pl.add_mesh(sel, color="#d0342c", show_edges=True, edge_color="#7a1d16", line_width=0.6)
        title = title or f"{hy['method'].upper()}: {len(hy['active_elements'])} of {n_el} elements"
    else:
        u = _vector(view)
        P = vertex_matrix(basis)
        vals = P @ u
        nv = mesh.nvertices
        ncomp = vals.size // nv
        comps = vals.reshape(ncomp, nv)
        name = {"fom": "u", "rom": "u (ROM)", "err": "|u - u_ROM|", "mode": "POD mode", "query": "u (ROM query)",
                "hyper": "u (hyper-ROM)", "herr": "|u - u_hyper|", "hdiff": "|u_ROM - u_hyper|"}[kind]
        if kind in ("err", "herr", "hdiff"):
            comps = np.abs(comps)
        fields, group = study_fields()
        if len(fields) != ncomp:                 # named fields apply only when there is one value block per field
            fields, group = [], None
        if ncomp > 1 and fields:
            # named unknowns (velocity and pressure, deflection and rotation): one field or the speed, never a
            # deformation of the mesh; a velocity group (ux, uy) also gets arrows
            err = kind in ("err", "herr", "hdiff")
            comp = view.get("comp", "mag")
            sval, field = scalar_of(comps, comp, fields, group)
            speed = comp in (None, "", "mag") and group is not None
            field = f"speed of {group[0]}" if speed else field     # VTK's font drops the |..| bars of "|u|"
            sname = f"{name}: {field}" if err else field
            grid.point_data[sname] = sval
            a = float(np.abs(sval).max()) or 1.0
            lo, hi = float(sval.min()), float(sval.max())
            if err or speed:
                clim, cmap = [0.0, a], "turbo"
            elif lo < -1e-3 * a and hi > 1e-3 * a:     # changes sign (uy over the step): diverging, centred on 0
                clim, cmap = [-a, a], "RdBu_r"
            else:                                       # one sign (pressure, ux): its own range
                clim, cmap = [lo, hi if hi > lo else lo + 1.0], "turbo"
            meta.update(scalar=sname, clim=clim, cmap=cmap)
            pl.add_mesh(cut(grid), scalars=sname, cmap=cmap, clim=clim, show_edges=edges, edge_color="#2b3846", line_width=0.3,
                        smooth_shading=dim == 3 and not clip, scalar_bar_args=dict(bar, title=sname))
            on_velocity = speed or (comp not in (None, "", "mag") and group is not None and int(comp) in group[1])
            if on_velocity and not err and kind != "mode":
                vel = np.zeros((nv, 3))
                vel[:, :len(group[1])] = comps[group[1]].T
                vmax = float(np.linalg.norm(vel, axis=1).max())
                if vmax > 0:
                    L = float(np.linalg.norm(mesh.p.max(axis=1) - mesh.p.min(axis=1)))
                    grid.point_data["_velocity"] = vel / vmax
                    try:
                        arrows = grid.glyph(orient="_velocity", scale="_velocity", factor=0.07 * L, tolerance=0.035)
                        pl.add_mesh(arrows, color="white", opacity=0.85)
                    except Exception:      # arrows are decoration: never fail the view for them
                        pass
        elif ncomp > 1:
            mag = np.linalg.norm(comps.T, axis=1)
            grid.point_data[name] = mag
            err = kind in ERR_KINDS
            # an error is drawn on the solution it is measured against; undeformed unless asked
            deform = view.get("deform", not err) and not clip
            disp = (P @ _vector(_shape_view(view))).reshape(ncomp, nv).T if deform and err else comps.T
            dmag = np.linalg.norm(disp, axis=1)
            if dim == 2:
                disp = np.c_[disp, np.zeros(nv)]
            grid.point_data["displacement"] = disp
            show = grid
            if deform and dmag.max() > 0:
                scale = _warp_scale(mesh, dmag, kind, view)
                show = grid.warp_by_vector("displacement", factor=scale)
                ref = grid.extract_surface() if dim == 3 else grid
                pl.add_mesh(ref.extract_feature_edges(boundary_edges=True, feature_edges=dim == 3, manifold_edges=False, feature_angle=30),
                            color="#9aa4ae", line_width=1)
                title += f"  (deformed x{scale:.3g})"
            comp = view.get("comp", "mag")
            if comp not in (None, "", "mag") and 0 <= int(comp) < ncomp:      # one component, signed
                c = int(comp)
                sname = f"{name} [{'xyz'[c]}]"
                show.point_data[sname] = comps[c]
                signed = kind not in ("err", "herr", "hdiff")
                a = float(np.abs(comps[c]).max()) or 1.0
                clim = [-a, a] if signed else [0.0, a]
                cmap = "RdBu_r" if signed else "turbo"
                meta.update(scalar=sname, clim=clim, cmap=cmap)
                pl.add_mesh(cut(show), scalars=sname, cmap=cmap, clim=clim, show_edges=edges, edge_color="#2b3846", line_width=0.3,
                            smooth_shading=dim == 3 and not clip, scalar_bar_args=dict(bar, title=sname))
            else:
                meta.update(scalar=name + " (magnitude)", clim=[float(mag.min()), float(mag.max())], cmap="turbo")
                pl.add_mesh(cut(show), scalars=name, cmap="turbo", clim=[float(mag.min()), float(mag.max())], show_edges=edges, edge_color="#2b3846", line_width=0.3,
                            smooth_shading=dim == 3 and not clip, scalar_bar_args=dict(bar, title=name + " (magnitude)"))
        else:
            grid.point_data[name] = comps[0]
            cmap = "RdBu_r" if kind == "mode" else "turbo"
            clim = None
            if kind == "mode":
                a = float(np.abs(comps[0]).max()) or 1.0
                clim = [-a, a]
            meta.update(scalar=name, clim=clim or [float(comps[0].min()), float(comps[0].max())], cmap=cmap)
            clim = clim or [float(comps[0].min()), float(comps[0].max())]
            pl.add_mesh(cut(grid), scalars=name, cmap=cmap, clim=clim, show_edges=edges, edge_color="#2b3846", line_width=0.3,
                        smooth_shading=dim == 3 and not clip, scalar_bar_args=dict(bar, title=name))
            if not edges and dim == 2:
                pl.add_mesh(grid.extract_feature_edges(boundary_edges=True, feature_edges=False, manifold_edges=False),
                            color="#1f2328", line_width=1.2)
    if title:
        pl.add_text(title, position="upper_left", font_size=10, color="#1f2328")
    if dim == 2:
        pl.view_xy()
    else:
        pl.view_isometric()
        cam = view.get("cam")
        if cam in ("xy", "xz", "yz"):
            getattr(pl, "view_" + cam)()
        pl.add_axes(line_width=2, color="#1f2328")
    pl.reset_camera()
    pl.camera.zoom(1.15 if dim == 2 else 1.0)
    if view.get("png_only"):                      # a picture for the report: no interactive scene
        pl.window_size = tuple(view.get("window") or (1400, 760))
        pl.screenshot(str(Path(out).with_suffix(".png")))
        pl.close()
        return
    if grid.n_cells > INTERACTIVE_LIMIT:          # very large meshes: a static high-resolution image
        import base64
        png = Path(out).with_suffix(".png")
        pl.window_size = (1640, 960)
        pl.screenshot(str(png))
        b64 = base64.b64encode(png.read_bytes()).decode()
        Path(out).write_text(f"<html><body style='margin:0;background:#fff'><img src='data:image/png;base64,{b64}' style='width:100%;height:100%;object-fit:contain'>"
                             f"<div style='position:absolute;right:10px;top:8px;font:12px Segoe UI;color:#5f6872'>static image: {grid.n_cells:,} cells "
                             f"(interactive view up to {INTERACTIVE_LIMIT:,})</div></body></html>", encoding="utf-8")
    else:
        if view.get("png"):                        # Export image: the off-screen picture keeps its scalar bar
            pl.screenshot(str(Path(out).with_suffix(".png")))
        if meta["scalar"]:                         # interactive scene: the page draws the colour bar itself
            for bar_name in list(pl.scalar_bars.keys()):
                pl.remove_scalar_bar(bar_name)
        pl.trame.export_html(str(out)) if hasattr(pl, "trame") else pl.export_html(str(out))
    meta["title"] = title.strip()
    Path(out).with_suffix(".meta.json").write_text(json.dumps(meta), encoding="utf-8")
    if view.get("png") and grid.n_cells > INTERACTIVE_LIMIT:
        pl.screenshot(str(Path(out).with_suffix(".png")))
    pl.close()


if __name__ == "__main__" and sys.argv[1:] == ["--serve"]:
    serve()
elif __name__ == "__main__":
    sys.path.insert(0, os.getcwd())
    render(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")), Path(sys.argv[2]))
