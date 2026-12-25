"""Residual: diffusion minus the uniform heat source of strength 1. It is zero at the solution."""

from skfem import LinearForm
from skfem.helpers import dot, grad

from properties import conductivity


@LinearForm
def residual(v, w):
    u, mu = w["u"], w["mu"]
    return conductivity(u, mu) * dot(grad(u), grad(v)) - 1.0 * v
