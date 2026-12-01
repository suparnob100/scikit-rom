r"""Jacobian forms for implicit-Euler viscous Burgers integration."""

from skfem import BilinearForm
from skfem.helpers import dot, grad


@BilinearForm
def mass(du, v, _):
    return du * v


@BilinearForm
def jacobian(du, v, w):
    """Derivative of the fully discrete residual at one time step."""
    state = w["state"]
    dt = w["dt"]
    viscosity = w["viscosity"]
    return (
        du * v
        + dt * viscosity * dot(grad(du), grad(v))
        + dt * (du * grad(state)[0] + state * grad(du)[0]) * v
    )
