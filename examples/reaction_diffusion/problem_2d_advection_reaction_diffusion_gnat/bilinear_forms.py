r"""Jacobian forms for implicit 2-D advection-reaction-diffusion."""

from skfem import BilinearForm
from skfem.helpers import dot, grad


@BilinearForm
def mass(du, v, _):
    return du * v


@BilinearForm
def jacobian(du, v, w):
    state = w["state"]
    dt = w["dt"]
    advection = w["velocity_x"] * grad(du)[0]
    advection += w["velocity_y"] * grad(du)[1]
    return (
        du * v
        + dt * w["diffusion"] * dot(grad(du), grad(v))
        + dt * advection * v
        + dt * 3.0 * w["reaction"] * state**2 * du * v
    )
