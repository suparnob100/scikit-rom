r"""Fully discrete residual for the transient viscous Burgers equation."""

from skfem import LinearForm
from skfem.helpers import dot, grad


@LinearForm
def residual(v, w):
    state = w["state"]
    previous = w["previous"]
    dt = w["dt"]
    viscosity = w["viscosity"]
    return (
        (state - previous) * v
        + dt * viscosity * dot(grad(state), grad(v))
        + dt * state * grad(state)[0] * v
    )
