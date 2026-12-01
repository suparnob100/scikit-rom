"""Mesh, basis, selections and Dirichlet dofs for 3D beam vibration (Newmark, Rayleigh damping) (written by scikit-rom studio from beam_vibration.study.json)."""

import numpy as np
from skfem import Basis, ElementHex1, ElementVector, FacetBasis, MeshHex
from skrom.fom.fem_utils import compute_basis_regions


def domain_():
    # ---- mesh (scikit-fem)
    mesh = MeshHex.init_tensor(np.linspace(0, 10, 41), np.linspace(0, 1, 5), np.linspace(0, 1, 5))
    mesh = mesh.with_boundaries({
        'left': lambda x: np.isclose(x[0], 0),
        'right': lambda x: np.isclose(x[0], 10),
    })

    # ---- element and basis
    element = ElementVector(ElementHex1())
    basis = Basis(mesh, element)

    # ---- element selections (boolean masks over elements)
    domains = {}
    xe = mesh.p[:, mesh.t]                     # (dim, nodes per element, elements)
    x = xe; domains['region_1'] = np.all(x[0] <= 5, axis=0)
    domains['region_2'] = ~(domains['region_1'])
    domain_bases = compute_basis_regions(basis, domains)

    # ---- facet bases for boundary integrals
    facet_bases = {
        'right': FacetBasis(mesh, element, facets=mesh.boundaries['right']),
    }

    # ---- Dirichlet dofs (values are set in problem_def.py)
    dirichlet_sets = []
    dirichlet_sets.append(basis.get_dofs('left').all())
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
