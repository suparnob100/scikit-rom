"""Spatial mesh and time grid for the transient Burgers problem."""

import numpy as np
from skfem import Basis, ElementLineP1, MeshLine


def domain_(n_points=4001, dt=5.0e-3, t_end=5.0e-1):
    mesh = MeshLine(np.linspace(0.0, 1.0, int(n_points)))
    basis = Basis(mesh, ElementLineP1())
    boundary_dofs = basis.get_dofs(
        lambda x: np.isclose(x[0], 0.0) | np.isclose(x[0], 1.0)
    )
    free_dofs = basis.complement_dofs(boundary_dofs)
    time = np.arange(0.0, float(t_end) + 0.5 * float(dt), float(dt))
    return {
        "mesh": mesh,
        "basis": basis,
        "free_dofs": np.asarray(free_dofs, dtype=np.intp),
        "dirichlet_boundary_dofs": boundary_dofs,
        "dirichlet_boundary_value": 0.0,
        "dt": float(dt),
        "t_end": float(t_end),
        "nt": time.size,
        "t": time,
    }
