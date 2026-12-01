"""Domain for the geometrically nonlinear beam-buckling example.

TL;DR
-----
Create a slender 2D column with clamped ends and vector-valued Q1 elements.
"""

import numpy as np
from skfem import Basis, ElementQuad1, ElementVector, MeshQuad


def domain_(
    length: float = 10.0,
    height: float = 0.5,
    n_length: int = 40,
    n_height: int = 4,
    axial_shortening: float = 0.12,
):
    """Build the column mesh, basis, and displacement constraints."""
    mesh = MeshQuad.init_tensor(
        np.linspace(0.0, length, n_length + 1),
        np.linspace(-0.5 * height, 0.5 * height, n_height + 1),
    ).with_defaults()
    basis = Basis(
        mesh,
        ElementVector(ElementQuad1()),
        intorder=3,
    )

    left_dofs = basis.get_dofs(lambda x: np.isclose(x[0], 0.0))
    right_dofs = basis.get_dofs(lambda x: np.isclose(x[0], length))
    dirichlet_dofs = np.unique(
        np.concatenate((left_dofs.all(), right_dofs.all()))
    )

    center_node = int(
        np.argmin(
            (mesh.p[0] - 0.5 * length) ** 2
            + mesh.p[1] ** 2
        )
    )

    return {
        "mesh": mesh,
        "basis": basis,
        "free_dofs": basis.complement_dofs(dirichlet_dofs),
        "dirichlet_boundary_dofs": dirichlet_dofs,
        "dirichlet_boundary_value": 0.0,
        "left_dofs": left_dofs,
        "right_dofs": right_dofs,
        "axial_shortening": axial_shortening,
        "center_node": center_node,
    }
