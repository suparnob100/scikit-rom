"""Write stored solutions (``.npz``) of a problem folder as ParaView files.

TL;DR
-----
``skrom paraview <problem folder>`` (or ``python -m skrom.utils.visualization.npz_to_vtu`` run inside the folder)
reads the full-model checkpoints in ``ckpt/`` (or the ``.npz`` files you name), takes the mesh from the problem's
``domain()``, and writes one ``.vtu`` per solution into ``paraview/``. A time-dependent run becomes one ``.vtu`` per
stored step plus a ``.pvd`` that ParaView opens as an animation over the problem's ``TIMES``.

Values are written at the mesh vertices (``basis.nodal_dofs``): a scalar field as ``u``, a vector field as the vector
``u`` (padded to 3 components, ready for Warp By Vector). File names carry the run's parameters, and
``paraview/runs.csv`` lists every file with its parameters.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import os
import sys
from pathlib import Path
from xml.sax.saxutils import quoteattr

import numpy as np


def _load_npz(path):
    """(list of solution arrays, parameters or None) from a checkpoint (sol0, sol1, ...) or a saved field."""
    with np.load(path, allow_pickle=False) as d:
        if "sol0" in d.files:
            n = int(d["nsol"][0]) if "nsol" in d.files else 1
            sols = [np.asarray(d[f"sol{j}"], float) for j in range(n)]
        elif "field" in d.files:                                  # studio/query_fom_*.npz
            sols = [np.asarray(d["field"], float)]
        else:
            raise ValueError(f"{path.name}: no solution arrays (expected sol0 or field; found {', '.join(d.files)})")
        mu = next((np.asarray(d[k], float).ravel() for k in ("param", "mu") if k in d.files), None)
    return sols, mu


def named_fields(folder="."):
    """The named unknowns of the study in ``folder`` (study.json element.fields, e.g. ux, uy, p), or []."""
    import json
    try:
        return list(json.loads((Path(folder) / "study.json").read_text(encoding="utf-8"))["element"].get("fields") or [])
    except (OSError, ValueError, KeyError):
        return []


def _point_data(u, basis, name, fields=()):
    """Nodal values of one dof vector: a scalar (nverts,) or a 3-vector (nverts, 3) field. With named unknowns
    (``fields``, one per nodal value: ux, uy, p) each is its own array, and a velocity pair <p>x, <p>y (, <p>z) is
    also written as the vector <p> (ready for Glyph / Stream Tracer)."""
    nodal = np.asarray(u)[np.asarray(basis.nodal_dofs)]          # (components, nverts)
    if fields and len(fields) == nodal.shape[0] and len(fields) > 1:
        sfx = "" if name == "u" else name[1:] if name.startswith("u_") else "_" + name   # u_1 -> ux_1, rom -> ux_rom
        out = {f + sfx: nodal[k] for k, f in enumerate(fields)}
        for prefix in dict.fromkeys(f[:-1] for f in fields if len(f) > 1 and f[-1] in "xyz"):
            idx = [fields.index(prefix + c) for c in "xyz" if prefix + c in fields]
            if len(idx) >= 2:
                vec = np.zeros((nodal.shape[1], 3))
                vec[:, : len(idx)] = nodal[idx].T
                out[prefix + sfx] = vec
                break
        return out
    if nodal.shape[0] == 1:
        return {name: nodal[0]}
    vec = np.zeros((nodal.shape[1], 3))
    vec[:, : min(3, nodal.shape[0])] = nodal[:3].T
    return {name: vec}


def _times(n_steps):
    """The problem's stored times (problem_def.TIMES) when it has them, else the step numbers."""
    for name, mod in list(sys.modules.items()):
        if "problem_def" in name and hasattr(mod, "TIMES"):
            t = np.asarray(getattr(mod, "TIMES"), float).ravel()
            if len(t) == n_steps:
                return t
    return np.arange(n_steps, dtype=float)


def _write_pvd(path, frames):
    lines = ['<?xml version="1.0"?>', '<VTKFile type="Collection" version="0.1">', "  <Collection>"]
    lines += [f'    <DataSet timestep="{t!r}" part="0" file={quoteattr(f)}/>' for t, f in frames]
    lines += ["  </Collection>", "</VTKFile>"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _domain():
    sys.path.insert(0, os.getcwd())
    from skrom.problem_classes import masterclass as master
    with contextlib.redirect_stdout(io.StringIO()):
        dom = master.get_problem(master.PROBLEM).domain()
    return dom["mesh"], dom["basis"]


def write_runs(runs, out="paraview", every=1, log=print, mesh=None, basis=None, fields=None, names=None):
    """Write ``runs`` as ParaView files in ``out``.

    ``runs`` is a list of ``(source, [solution arrays], mu or None, set label or "")``: one array per field, each
    ``(n_dof,)`` for a stationary run or ``(n_steps, n_dof)`` for a time-dependent one. Time-dependent runs keep every
    ``every``-th step and always the last one. Returns the written ``.vtu`` / ``.pvd`` paths; ``runs.csv`` lists them.
    ``names`` gives the arrays their names (e.g. rom, fom, error); by default u, u_1, u_2, ...
    """
    def array_name(j):
        return names[j] if names and j < len(names) else ("u" if j == 0 else f"u_{j}")

    if mesh is None or basis is None:
        mesh, basis = _domain()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    written, index = [], []
    for k, (source, sols, mu, label) in enumerate(runs):
        sols = [np.asarray(u, float) for u in sols]
        tag = f"run{k:03d}" + ("_" + "_".join(f"{v:.4g}" for v in mu) if mu is not None else "")
        if sols[0].ndim == 1:                                     # stationary: one state
            data = {}
            for j, u in enumerate(sols):
                if u.size != basis.N:
                    raise ValueError(f"{source}: {u.size} values, but this mesh and element have {basis.N} dofs")
                data.update(_point_data(u, basis, array_name(j), fields))
            path = out / f"{tag}.vtu"
            mesh.save(path, point_data=data)
        else:                                                     # time-dependent: (steps, dofs)
            n = sols[0].shape[0]
            steps = sorted(set(range(0, n, max(1, int(every)))) | {n - 1})
            t = _times(n)
            run_dir = out / tag
            run_dir.mkdir(exist_ok=True)
            frames = []
            for s in steps:
                data = {}
                for j, u in enumerate(sols):
                    if u.shape[-1] != basis.N:
                        raise ValueError(f"{source}: {u.shape[-1]} values per step, but the mesh has {basis.N} dofs")
                    data.update(_point_data(u[s], basis, array_name(j), fields))
                name = f"{tag}_{s:05d}.vtu"
                mesh.save(run_dir / name, point_data=data)
                frames.append((float(t[s]), f"{tag}/{name}"))
            path = out / f"{tag}.pvd"
            _write_pvd(path, frames)
        written.append(path)
        index.append([path.name, source, label, *([] if mu is None else np.ravel(mu).tolist())])
        log(f"{source} -> {path}")
    n_mu = max((len(r) - 3 for r in index), default=0)
    import csv                                                     # checkpoint names contain commas: quote them
    with open(out / "runs.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "source", "set", *(f"mu{i + 1}" for i in range(n_mu))])
        w.writerows(index)
    return written


def convert(files=None, out="paraview", every=1, log=print):
    """Convert ``files`` (default: every ``ckpt/*.npz``) of the problem folder in the current directory."""
    files = [Path(f) for f in files] if files else sorted(Path("ckpt").glob("*.npz"))
    if not files:
        raise FileNotFoundError("no .npz files: run the full model first (it stores one checkpoint per run in ckpt/)")
    runs = []
    for f in files:
        sols, mu = _load_npz(f)
        runs.append((f.name, sols, mu, ""))
    return write_runs(runs, out, every, log, fields=named_fields())


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m skrom.utils.visualization.npz_to_vtu",
                                 description="Write a problem folder's stored solutions (.npz) as ParaView files. "
                                             "Run inside the problem folder.")
    ap.add_argument("files", nargs="*", help=".npz files (default: every ckpt/*.npz)")
    ap.add_argument("--out", default="paraview", help="output folder (default: paraview)")
    ap.add_argument("--every", type=int, default=1, help="write every n-th time step of a transient run (default 1)")
    a = ap.parse_args(argv)
    written = convert(a.files, a.out, a.every)
    print(f"Wrote {len(written)} file(s) to {Path(a.out).resolve()}. In ParaView: File > Open, pick the .vtu "
          f"(or the .pvd of a time-dependent run), Apply, then colour by u.")


if __name__ == "__main__":
    main()
