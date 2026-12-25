"""The bar [0, 1], split into 200 line elements, with both ends held at zero."""

import numpy as np
from skfem import Basis, ElementLineP1, MeshLine


def domain_():
    mesh = MeshLine(np.linspace(0.0, 1.0, 201))
    basis = Basis(mesh, ElementLineP1())
    ends = basis.get_dofs().all()
    return {
        "mesh": mesh,
        "basis": basis,
        "free_dofs": basis.complement_dofs(ends),
        "dirichlet_boundary_dofs": ends,
        "dirichlet_boundary_value": 0.0,
    }
