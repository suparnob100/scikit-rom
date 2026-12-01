"""Mesh quality and simple mesh repair for scikit-fem meshes.

TL;DR
-----
``mesh_quality(mesh)`` summarises element quality (shape, aspect ratio, size, bad elements).
``repair_mesh(mesh, merge_duplicates=..., remove_flat=..., smooth=..., orient=...)`` applies scikit-fem's own
mesh operations (``remove_duplicate_nodes``, ``remove_elements``, ``smoothed``, ``oriented``) and keeps the
mesh's named boundaries and subdomains valid through them.

Notes
-----
- Merging duplicate nodes renumbers the nodes, which reorders the facets; boundary tags are carried over by
  matching facet node coordinates. Removing elements re-tags through scikit-fem's ``Mesh.restrict``.
- Smoothing is Laplacian with the boundary, tagged facets and interfaces between tagged subdomains fixed, so
  the geometry and material regions do not move (regions selected later by an expression are evaluated on the
  smoothed mesh). A pass that would
  fold or flatten an element is not applied (smoothing stops there).
- Removing flat elements is meant for collapsed elements (for example after merging duplicate nodes); removing
  a sliver whose neighbours still use all its edges leaves a crack.
- ``last_report()`` returns the quality before and after the last ``repair_mesh`` call and what each step did.
"""

import numpy as np

_EDGES = {(2, 3): [(0, 1), (1, 2), (2, 0)], (2, 4): [(0, 1), (1, 2), (2, 3), (3, 0)],
          (3, 4): [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)],
          (3, 8): [(0, 1), (0, 2), (0, 3), (1, 4), (1, 5), (2, 4), (2, 6), (3, 5), (3, 6), (4, 7), (5, 7), (6, 7)]}
_REPORT = {}


def _curved(mesh):
    """Higher-order geometry (MeshTri2, MeshQuad2, ...): node locations beyond the element vertices."""
    return np.shape(mesh.doflocs)[1] != int(mesh.nvertices)


def _simplex_determinants(p, t):
    edges = p[:, t[1:]] - p[:, t[0]][:, None, :]
    return np.linalg.det(np.moveaxis(edges, -1, 0))


def _fold_count(mesh):
    """Interior facets whose two simplices overlap: both opposite vertices on the same side of the facet.
    Independent of element orientation (scikit-fem does not orient simplices consistently), so a pass that
    un-folds an element lowers the count and a pass that folds one raises it. None for non-simplex meshes."""
    p, t = mesh.p, mesh.t
    if t.shape[0] != p.shape[0] + 1 or p.shape[0] < 2:
        return None
    f2t, facets = mesh.f2t, mesh.facets
    inner = np.flatnonzero(f2t[1] >= 0)
    if not inner.size:
        return 0
    F = facets[:, inner]                                # dim nodes per facet
    side = []
    for k in (0, 1):
        e = f2t[k, inner]
        opp = t[:, e].sum(axis=0) - F.sum(axis=0)       # the element's node not on the facet
        edges = np.concatenate([p[:, F[1:]] - p[:, F[0]][:, None, :], (p[:, opp] - p[:, F[0]])[:, None, :]], axis=1)
        side.append(np.linalg.det(np.moveaxis(edges, -1, 0)))
    return int(np.count_nonzero(side[0] * side[1] > 0))


def element_quality(mesh):
    """Per-element quality arrays of a scikit-fem mesh.

    Returns a dict with ``h`` (edge lengths, edges x elements), ``aspect`` (longest / shortest edge),
    ``shape`` (simplices: 1 equilateral, 0 flat) or ``jac`` (quads, hexes: min / max det(J) over the quadrature
    points, 0 when folded) and ``bad`` (flat or folded elements). An empty dict for unsupported meshes.
    """
    p, t = np.asarray(mesh.p, float), np.asarray(mesh.t)
    dim, nv = p.shape[0], t.shape[0]
    if dim == 1:
        h = np.abs(p[0, t[1]] - p[0, t[0]])[None, :]
        return {"h": h, "bad": h[0] <= 1e-12 * h.max()}
    pairs = _EDGES.get((dim, nv))
    if pairs is None:
        return {}
    L = np.stack([np.linalg.norm(p[:, t[a]] - p[:, t[b]], axis=0) for a, b in pairs])
    out = {"h": L, "aspect": L.max(axis=0) / np.maximum(L.min(axis=0), 1e-300)}
    if nv == dim + 1:                                   # simplices: measure and shape quality
        meas = np.abs(_simplex_determinants(p, t)) / (2.0 if dim == 2 else 6.0)
        s2 = (L ** 2).sum(axis=0)
        out["shape"] = 4.0 * np.sqrt(3.0) * meas / s2 if dim == 2 else 12.0 * (3.0 * meas) ** (2.0 / 3.0) / s2
        out["bad"] = meas <= 1e-12 * float(L.max()) ** dim
    elif _curved(mesh):   # curved quads / hexes: edge numbers only (calling
        out["bad"] = np.zeros(t.shape[1], bool)         # _mapping() here breaks the mesh's later Basis)
    else:                                               # quads / hexes: Jacobian at the quadrature points
        try:
            from skfem.quadrature import get_quadrature
            X, _ = get_quadrature(mesh.refdom, 2)
            J = np.asarray(mesh._mapping().detDF(X))
        except Exception:                               # an exotic mapping: edge-based numbers only
            out["bad"] = np.zeros(t.shape[1], bool)
            return out
        bad = ~((J > 0).all(axis=1) | (J < 0).all(axis=1))   # zero or a sign change inside the element
        aj = np.abs(J)
        out["jac"] = np.where(bad, 0.0, aj.min(axis=1) / np.maximum(aj.max(axis=1), 1e-300))
        out["bad"] = bad
    return out


def mesh_quality(mesh):
    """Short quality summary of a scikit-fem mesh.

    - ``h_min`` / ``h_max``: shortest and longest element edge (1D: element length, plus ``grading``);
    - ``aspect_max`` / ``aspect_mean``: longest over shortest edge of each element (1 is best);
    - ``shape_min`` / ``shape_mean`` (triangles, tetrahedra): 1 for an equilateral element, 0 for a flat one
      (4*sqrt(3)*area / sum of squared edges; 12*(3*volume)^(2/3) / sum of squared edges for tets);
    - ``jac_min`` / ``jac_mean`` (quads, hexes): min / max of det(J) inside an element, 1 for a parallelogram;
    - ``n_degenerate``: flat elements, or elements folded over themselves (det(J) changes sign inside). scikit-fem
      does not orient simplices consistently, so the sign alone means nothing;
    - ``n_poor``: elements with shape (or Jacobian ratio) below 0.2, or aspect ratio above 10.
    """
    q = element_quality(mesh)
    out = {"n_elements": int(mesh.t.shape[1])}
    if not q:
        return out
    h = q["h"]
    out.update(h_min=float(h.min()), h_max=float(h.max()), n_degenerate=int(np.count_nonzero(q["bad"])))
    if h.shape[0] == 1:
        out.update(grading=float(h.max() / max(h.min(), 1e-300)), n_poor=0)
        return out
    out.update(aspect_max=float(q["aspect"].max()), aspect_mean=float(q["aspect"].mean()))
    poor = q["aspect"] > 10.0
    for k in ("shape", "jac"):
        if k in q:
            out.update({f"{k}_min": float(q[k].min()), f"{k}_mean": float(q[k].mean())})
            poor |= q[k] < 0.2
    out["n_poor"] = int(np.count_nonzero(poor))
    return out


def _facet_keys(mesh, facets):
    """Rounded node coordinates of facets: a key that survives node renumbering."""
    p = np.asarray(mesh.p, float)
    scale = max(float(np.ptp(p, axis=1).max()), 1e-300)
    xyz = np.round(p[:, mesh.facets[:, facets]] / scale, 9)              # (dim, nodes per facet, facets)
    return [tuple(sorted(map(tuple, xyz[:, :, j].T))) for j in range(xyz.shape[2])]


def _retag_boundaries(old, new):
    """Named boundaries of ``old`` on ``new`` (same geometry, renumbered nodes and facets)."""
    if not old.boundaries:
        return new
    allf = np.arange(new.facets.shape[1])
    index = {k: i for k, i in zip(_facet_keys(new, allf), allf)}
    tags = {name: np.array(sorted(index[k] for k in _facet_keys(old, f) if k in index), dtype=np.int64)
            for name, f in old.boundaries.items()}
    from dataclasses import replace
    return replace(new, _boundaries=tags)


def _fixed_nodes(mesh):
    """Nodes smoothing must not move: the boundary, every tagged facet (internal boundaries too) and the
    interfaces between tagged subdomains (material regions)."""
    t = np.asarray(mesh.t)
    fixed = [np.asarray(mesh.boundary_nodes())]
    for f in (mesh.boundaries or {}).values():
        fixed.append(np.asarray(mesh.facets[:, f]).ravel())
    for cells in (mesh.subdomains or {}).values():
        inside = np.zeros(t.shape[1], bool)
        inside[np.asarray(cells, int)] = True
        a = np.zeros(mesh.nvertices, bool)
        b = np.zeros(mesh.nvertices, bool)
        a[t[:, inside].ravel()] = True
        b[t[:, ~inside].ravel()] = True
        fixed.append(np.flatnonzero(a & b))
    return np.unique(np.concatenate(fixed)).astype(np.int64)


def repair_mesh(mesh, merge_duplicates=False, remove_flat=False, smooth=0, orient=False, tol=1e-10, verbose=True):
    """Clean up a scikit-fem mesh with scikit-fem's own operations, keeping its named boundaries and subdomains.

    Parameters
    ----------
    mesh : skfem.Mesh
    merge_duplicates : bool
        Merge nodes closer than ``tol`` (relative to the mesh size) and drop unused nodes
        (``remove_duplicate_nodes``, ``remove_unused_nodes``): glued or imported meshes with coincident nodes.
    remove_flat : bool
        Remove elements of zero area / volume (``remove_elements``), e.g. collapsed by merging nodes.
    smooth : int
        Passes of Laplacian smoothing with the boundary nodes fixed (``smoothed``). A pass that would fold or
        flatten an element is not applied.
    orient : bool
        Give every triangle / tetrahedron a positive Jacobian (``oriented``).

    Returns
    -------
    mesh : skfem.Mesh
        The repaired mesh; ``last_report()`` gives the quality before and after and what each step did.
    """
    steps = []
    before = mesh_quality(mesh)
    if _curved(mesh):     # curved (MeshTri2, ...) geometry: its extra nodes would break,
        if merge_duplicates or remove_flat or int(smooth or 0) > 0 or orient:      # and a failed oriented() leaves
            steps.append(f"repair skipped: {type(mesh).__name__} has curved geometry")  # a broken cached mapping
        merge_duplicates = remove_flat = orient = False
        smooth = 0
    if merge_duplicates:
        n0 = mesh.nvertices
        p = np.asarray(mesh.p, float)
        scale = max(float(np.ptp(p, axis=1).max()), 1e-300)
        _, first, inv = np.unique(np.round(p / (scale * tol)).T, axis=0, return_index=True, return_inverse=True)
        keep = np.sort(first)
        if keep.size < n0:
            rank = np.empty(n0, np.int64)
            rank[keep] = np.arange(keep.size)
            t = rank[first[np.asarray(inv).ravel()][np.asarray(mesh.t)]]
            from dataclasses import replace
            new = replace(mesh, doflocs=p[:, keep], t=t, _boundaries=None)
            new = _retag_boundaries(mesh, new)
            new = new.remove_unused_nodes()
            mesh = new
        else:
            mesh = mesh.remove_unused_nodes()
        steps.append(f"merged {n0 - mesh.nvertices} duplicate or unused nodes")
    if remove_flat:
        t = np.asarray(mesh.t)
        flat = np.flatnonzero(element_quality(mesh).get("bad", np.zeros(t.shape[1], bool))
                              | np.array([len(set(c)) < t.shape[0] for c in t.T]))
        if flat.size:
            mesh = mesh.remove_elements(flat).remove_unused_nodes()
        steps.append(f"removed {flat.size} flat elements")
    done = 0
    if int(smooth or 0) > 0:
        if mesh.p.shape[0] == 1:
            steps.append("smoothing skipped: 1D mesh")
        else:
            bad = element_quality(mesh).get("bad", np.zeros(mesh.t.shape[1], dtype=bool))
            folds = _fold_count(mesh)                   # None for quads / hexes (their check is the Jacobian)
            fixed = _fixed_nodes(mesh)
            for _ in range(int(smooth)):
                trial = mesh.smoothed(fixed_nodes=fixed)
                trial_bad = element_quality(trial).get("bad", np.zeros(trial.t.shape[1], dtype=bool))
                trial_folds = _fold_count(trial)
                if (folds is not None and trial_folds > folds) or np.any(trial_bad & ~bad):
                    steps.append(f"smoothing stopped after {done} passes: the next would fold an element")
                    break
                mesh, done = trial, done + 1
                bad, folds = trial_bad, trial_folds
            else:
                steps.append(f"smoothed {done} passes (boundary, tagged facets and subdomain interfaces fixed)")
    if orient:
        if not hasattr(mesh, "oriented"):
            steps.append(f"orientation skipped: {type(mesh).__name__} has no oriented()")
        else:
            try:
                mesh = mesh.oriented()
                steps.append("oriented every element (positive Jacobian)")
            except Exception as exc:                    # scikit-fem's oriented() fails on curved meshes (MeshTri2)
                steps.append(f"orientation skipped: oriented() failed on {type(mesh).__name__} ({type(exc).__name__})")
    after = mesh_quality(mesh)
    _REPORT.clear()
    _REPORT.update(before=before, after=after, steps=steps)
    if verbose and steps:
        print(f"[skrom] mesh repair: {'; '.join(steps)}. Poor elements {before.get('n_poor')} -> {after.get('n_poor')}, "
              f"flat or folded {before.get('n_degenerate')} -> {after.get('n_degenerate')}")
    return mesh


def last_report():
    """Quality before / after and the steps of the last ``repair_mesh`` call ({} if none ran)."""
    return dict(_REPORT)


def clear_report():
    _REPORT.clear()
