"""Display geometry and nodal fields for the studio graphics window.

TL;DR
-----
Turns a scikit-fem mesh and a solution vector into plain lists the browser can draw:
a surface triangulation (2D cells or 3D boundary facets), edges, and one value per mesh
vertex obtained with ``basis.probes``.
"""

import numpy as np


def _surface(mesh):
    """Return (points, triangles, edges) of the drawable surface of a scikit-fem mesh."""
    p = np.asarray(mesh.p, dtype=float)
    dim = p.shape[0]
    if dim == 1:
        order = np.argsort(p[0])
        return p, np.zeros((0, 3), int), np.c_[order[:-1], order[1:]]
    if dim == 2:
        cells = np.asarray(mesh.t).T
    else:
        cells = np.asarray(mesh.facets[:, mesh.boundary_facets()]).T
    if cells.shape[1] == 3:
        tris = cells
    elif cells.shape[1] == 4:
        tris = np.r_[cells[:, [0, 1, 2]], cells[:, [0, 2, 3]]]
    else:
        tris = cells[:, :3]
    if cells.shape[1] == 4 and dim == 2:
        loops = [(0, 1), (1, 2), (2, 3), (3, 0)]
    elif cells.shape[1] == 4:
        loops = [(0, 1), (1, 2), (2, 3), (3, 0)]
    else:
        loops = [(0, 1), (1, 2), (2, 0)]
    e = np.r_[tuple(cells[:, list(l)] for l in loops)]
    e = np.unique(np.sort(e, axis=1), axis=0)
    return p, tris, e


def mesh_payload(mesh, max_edges=60000):
    """Geometry the browser draws: points, surface triangles, edges, named boundaries."""
    p, tris, edges = _surface(mesh)
    if len(edges) > max_edges:
        edges = edges[np.linspace(0, len(edges) - 1, max_edges).astype(int)]
    bnd = {}
    for name, facets in (getattr(mesh, "boundaries", None) or {}).items():
        f = np.asarray(mesh.facets[:, facets])
        bnd[name] = np.unique(f).astype(int).tolist()
    sub = {}
    for name, cells in (getattr(mesh, "subdomains", None) or {}).items():
        sub[name] = np.asarray(cells).astype(int).tolist()
    return {
        "dim": int(p.shape[0]),
        "points": np.round(p.T, 9).tolist(),
        "tris": tris.astype(int).tolist(),
        "edges": edges.astype(int).tolist(),
        "mesh_class": type(mesh).__name__,
        "n_vertices": int(mesh.nvertices),
        "n_elements": int(mesh.nelements),
        "n_facets": int(mesh.facets.shape[1]),
        "boundaries": bnd,
        "subdomains": sub,
        "bbox": np.c_[p.min(axis=1), p.max(axis=1)].tolist(),
        "cells": np.asarray(mesh.t).T.astype(int).tolist(),
        "face_elements": (np.arange(mesh.nelements) if p.shape[0] == 2 else np.asarray(mesh.f2t[0, mesh.boundary_facets()])).astype(int).tolist() if p.shape[0] > 1 else [],
        "faces": (np.asarray(mesh.t).T if p.shape[0] == 2 else np.asarray(mesh.facets[:, mesh.boundary_facets()]).T).astype(int).tolist() if p.shape[0] > 1 else [],
    }


def vertex_matrix(basis):
    """Sparse matrix mapping a dof vector to values at the mesh vertices.

    Elements whose vertex dofs are point values (``dofnames`` 'u' or 'u^k') are read
    straight from ``basis.nodal_dofs``; other elements fall back to ``basis.probes``.
    """
    import scipy.sparse as sp

    mesh = basis.mesh
    nv = mesh.p.shape[1]
    if hasattr(basis.elem, "elems"):            # several fields (ux, uy, p): one block of vertex values per field
        blocks = []
        for sub, idx in zip(basis.split_bases(), basis.split_indices()):
            idx = np.asarray(idx)
            sel = sp.csr_matrix((np.ones(idx.size), (np.arange(idx.size), idx)), shape=(idx.size, basis.N))
            blocks.append(vertex_matrix(sub) @ sel)
        return sp.vstack(blocks).tocsr()
    nd = np.asarray(basis.nodal_dofs)
    names = list(getattr(basis.elem, "dofnames", []))
    nodal_per_vertex = int(getattr(basis.elem, "nodal_dofs", 0) or 0)
    if nd.ndim == 2 and nd.shape[1] == nv and nodal_per_vertex == nd.shape[0] and len(names) >= nd.shape[0]:
        rows = [i for i in range(nd.shape[0]) if names[i] == "u" or names[i].startswith("u^")]
        if rows:
            r = np.concatenate([k * nv + np.arange(nv) for k in range(len(rows))])
            c = np.concatenate([nd[i] for i in rows])
            return sp.csr_matrix((np.ones(len(r)), (r, c)), shape=(len(rows) * nv, basis.N))
    return sp.csr_matrix(basis.probes(mesh.p))


class FieldSampler:
    """Evaluate solution vectors of a basis at the mesh vertices (scalar or vector fields)."""

    def __init__(self, basis):
        self.basis = basis
        mesh = basis.mesh
        self.nv = mesh.p.shape[1]
        self.P = vertex_matrix(basis)
        self.ncomp = max(1, self.P.shape[0] // self.nv)

    def __call__(self, u):
        u = np.asarray(u, dtype=float).ravel()
        if u.size != self.P.shape[1]:
            return None
        vals = self.P @ u
        if self.ncomp == 1:
            return {"value": vals.tolist()}
        comps = vals.reshape(self.ncomp, self.nv)
        return {"value": np.linalg.norm(comps, axis=0).tolist(), "components": comps.tolist()}


# ---- mesh quality: skrom.fom.mesh_repair (also used by repair_mesh) ---------------------------------------
from skrom.fom.mesh_repair import mesh_quality  # noqa: E402,F401


# ---- named fields of a composite element (study element.fields, e.g. ux, uy, p) ----------------------------------
def field_layout(study):
    """(field names, velocity-like group) of a study whose element has several named unknowns.

    The group is the first set of fields named ``<prefix>x``, ``<prefix>y`` (, ``<prefix>z``), e.g. ux, uy:
    ``(prefix, [their indices])``; it is shown as a speed magnitude ``|prefix|``. Without such a group, the field
    the study names in ``element.display`` (e.g. the deflection w of a beam) is shown first, signed: the group is
    ``(name, [its index])``. Plain and ElementVector studies have no named fields: ``([], None)``."""
    el = (study or {}).get("element") or {}
    fields = list(el.get("fields") or [])
    for prefix in dict.fromkeys(f[:-1] for f in fields if len(f) > 1 and f[-1] in "xyz"):
        idx = [fields.index(prefix + c) for c in "xyz" if prefix + c in fields]
        if len(idx) >= 2:
            return fields, (prefix, idx)
    if el.get("display") in fields:
        return fields, (el["display"], [fields.index(el["display"])])
    return fields, None


def scalar_of(vals, comp="mag", fields=(), group=None):
    """(values per vertex, label) to colour a field by. ``vals`` is (components, vertices).

    Named fields: ``comp`` "mag" is the group's speed (or the first field), an index is that field, signed.
    Otherwise "mag" is the vector magnitude and an index a Cartesian component."""
    vals = np.asarray(vals, float)
    whole = comp in (None, "", "mag")
    if fields:
        if whole:
            if group and len(group[1]) == 1:                    # element.display: one field, signed
                return vals[group[1][0]], group[0]
            return (np.linalg.norm(vals[group[1]], axis=0), f"|{group[0]}|") if group else (vals[0], fields[0])
        c = int(comp)
        return vals[c], fields[c]
    if vals.shape[0] == 1:
        return vals[0], "u"
    if whole:
        return np.linalg.norm(vals, axis=0), "|u|"
    return vals[int(comp)], f"u [{'xyz'[int(comp)]}]"


def study_fields(folder="."):
    """field_layout of the study.json in a problem folder (([], None) when there is none)."""
    import json
    from pathlib import Path
    try:
        return field_layout(json.loads((Path(folder) / "study.json").read_text(encoding="utf-8")))
    except (OSError, ValueError):
        return [], None
