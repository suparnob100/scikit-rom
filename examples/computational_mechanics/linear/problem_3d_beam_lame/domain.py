"""Mesh, basis, selections and Dirichlet dofs for Clamped 3D beam with Lamé parameters and three face loads (written by scikit-rom studio from beam_lame.study.json)."""

import numpy as np
from skfem import Basis, ElementTetP2, ElementVector, FacetBasis, MeshTet
from skrom.fom.fem_utils import compute_basis_regions


def domain_():
    # ---- mesh (scikit-fem)
    mesh = MeshTet.load('beam.msh')

    # ---- element and basis
    element = ElementVector(ElementTetP2())
    basis = Basis(mesh, element)

    # ---- element selections (boolean masks over elements)
    domains = {}
    domain_bases = compute_basis_regions(basis, domains)

    # ---- facet bases for boundary integrals
    facet_bases = {
        'left': FacetBasis(mesh, element, facets=mesh.boundaries['left']),
        'right': FacetBasis(mesh, element, facets=mesh.boundaries['right']),
        'top': FacetBasis(mesh, element, facets=mesh.boundaries['top']),
    }

    # ---- Dirichlet dofs (values are set in problem_def.py)
    dirichlet_sets = []
    dirichlet_sets.append(basis.get_dofs('clamped').all())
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
