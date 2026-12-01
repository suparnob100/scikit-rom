"""Autodifferentiated nonlinear energy for beam buckling.

TL;DR
-----
Define one Green-Lagrange strain energy whose first and second variations are
the residual and consistent Newton tangent.
"""

from skfem.autodiff import NonlinearForm
from skfem.autodiff.helpers import (
    ddot,
    eye,
    grad,
    mul,
    trace,
    transpose,
)


@NonlinearForm(hessian=True)
def buckling_energy(u, w):
    """Return St. Venant-Kirchhoff energy minus transverse load potential."""
    displacement_gradient = grad(u)
    strain = 0.5 * (
        displacement_gradient
        + transpose(displacement_gradient)
        + mul(
            transpose(displacement_gradient),
            displacement_gradient,
        )
    )
    stress = 2.0 * w.mu * strain + w.lmbda * eye(trace(strain), 2)
    return 0.5 * ddot(stress, strain) - w.lateral_load * u[1]
