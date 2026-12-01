"""Mesh, basis, selections and Dirichlet dofs for 2D transient heat with a Gaussian source (written by scikit-rom studio from transient_heat.study.json)."""

import numpy as np
from skfem import Basis, ElementTriP1, FacetBasis, MeshTri
from skrom.fom.fem_utils import compute_basis_regions


def domain_():
    # ---- mesh (scikit-fem)
    n = 25
    xs = np.linspace(0.0, 1.0, n + 1)
    X, Y = np.meshgrid(xs, xs, indexing="xy")
    p = np.vstack([X.ravel(), Y.ravel()])
    t = []
    for j in range(n):
        for i in range(n):
            n0, n1, n2, n3 = i + (n + 1) * j, i + 1 + (n + 1) * j, i + (n + 1) * (j + 1), i + 1 + (n + 1) * (j + 1)
            t += [[n0, n1, n3], [n0, n3, n2]]
    mesh = MeshTri(p, np.array(t).T)

    # ---- element and basis
    element = ElementTriP1()
    basis = Basis(mesh, element)

    # ---- element selections (boolean masks over elements)
    domains = {}
    domain_bases = compute_basis_regions(basis, domains)

    # ---- facet bases for boundary integrals
    facet_bases = {
    }

    # ---- Dirichlet dofs (values are set in problem_def.py)
    dirichlet_sets = []
    dirichlet_sets.append(basis.get_dofs(mesh.facets_satisfying(lambda x: np.isclose(x[0], 0) | np.isclose(x[0], 1) | np.isclose(x[1], 0) | np.isclose(x[1], 1), boundaries_only=True)).all())
    dirichlet_boundary_dofs = (np.unique(np.concatenate(dirichlet_sets)).astype(np.int64)
                               if dirichlet_sets else np.zeros(0, dtype=np.int64))
    free_dofs = basis.complement_dofs(dirichlet_boundary_dofs)

    return {
        'mesh': mesh,
        'basis': basis,
        'free_dofs': free_dofs,
        'dirichlet_boundary_dofs': dirichlet_boundary_dofs,
        'dirichlet_sets': dirichlet_sets,
        'dirichlet_boundary_value': 0.0,
        'domains': domains,
        'domain_bases': domain_bases,
        'facet_bases': facet_bases,
    }
