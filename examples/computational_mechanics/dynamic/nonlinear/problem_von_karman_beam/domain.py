"""Mesh, basis, selections and Dirichlet dofs for Von Karman beam: large-amplitude vibration (written by scikit-rom studio from von_karman_beam.study.json)."""

import numpy as np
from skfem import Basis, ElementLineP2, FacetBasis, MeshLine1
from skrom.fom.fem_utils import compute_basis_regions


def domain_():
    # ---- mesh (scikit-fem)
    mesh = MeshLine1.init_tensor(np.linspace(0.0, 1.0, 81))

    # ---- element and basis
    element = ElementLineP2() * ElementLineP2() * ElementLineP2()
    basis = Basis(mesh, element)

    # ---- element selections (boolean masks over elements)
    domains = {}
    domain_bases = compute_basis_regions(basis, domains)

    # ---- facet bases for boundary integrals
    facet_bases = {
    }

    # ---- Dirichlet dofs (values are set in problem_def.py)
    dirichlet_sets = []
    dirichlet_sets.append(basis.get_dofs(mesh.facets_satisfying(lambda x: np.isclose(x[0], 0.0) | np.isclose(x[0], 1.0), boundaries_only=True)).all())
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
