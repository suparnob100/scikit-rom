"""Mesh and time grid for 2-D advection-reaction-diffusion."""

import numpy as np
from skfem import Basis, ElementTriP1, MeshTri


def domain_(points_per_axis=65, dt=1.0e-2, t_end=6.0e-1):
    coordinates = np.linspace(0.0, 1.0, int(points_per_axis))
    mesh = MeshTri.init_tensor(coordinates, coordinates)
    basis = Basis(mesh, ElementTriP1())
    boundary_dofs = basis.get_dofs(
        lambda x: (
            np.isclose(x[0], 0.0)
            | np.isclose(x[0], 1.0)
            | np.isclose(x[1], 0.0)
            | np.isclose(x[1], 1.0)
        )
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
