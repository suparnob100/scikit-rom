r"""Fully discrete residual for 2-D advection-reaction-diffusion."""

from skfem import LinearForm
from skfem.helpers import dot, grad


@LinearForm
def residual(v, w):
    state = w["state"]
    previous = w["previous"]
    dt = w["dt"]
    advection = w["velocity_x"] * grad(state)[0]
    advection += w["velocity_y"] * grad(state)[1]
    return (
        (state - previous) * v
        + dt * w["diffusion"] * dot(grad(state), grad(v))
        + dt * advection * v
        + dt * w["reaction"] * state**3 * v
    )
