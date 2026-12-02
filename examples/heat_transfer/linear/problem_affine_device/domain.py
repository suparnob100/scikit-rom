"""Mesh, basis, selections and Dirichlet dofs for Thermal device with a stretched cooling channel (written by scikit-rom studio from affine_device.study.json)."""

import numpy as np
from skfem import Basis, ElementTriP1, FacetBasis, MeshTri
from skrom.fom.fem_utils import compute_basis_regions


def domain_():
    # ---- mesh (scikit-fem)
    mesh = MeshTri.load('device.msh')

    # ---- element and basis
    element = ElementTriP1()
    basis = Basis(mesh, element, intorder=4)

    # ---- element selections (boolean masks over elements)
    domains = {}
    xe = mesh.p[:, mesh.t]                     # (dim, nodes per element, elements)
    domains['fluid'] = np.isin(np.arange(mesh.nelements), mesh.subdomains['fluid'])
    domains['source'] = np.isin(np.arange(mesh.nelements), mesh.subdomains['source'])
    domains['strip'] = np.isin(np.arange(mesh.nelements), mesh.subdomains['strip'])
    domains['solid'] = np.isin(np.arange(mesh.nelements), mesh.subdomains['solid'])
    domain_bases = compute_basis_regions(basis, domains)

    # ---- facet bases for boundary integrals
    facet_bases = {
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
