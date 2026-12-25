"""Diffusion term: conductivity times u' v'."""

from skfem import BilinearForm
from skfem.helpers import dot, grad

from properties import conductivity


@BilinearForm
def diffusion(u, v, w):
    return conductivity(w.x[0], w["mu"]) * dot(grad(u), grad(v))


@BilinearForm
def mass(u, v, w):
    """Heat storage term."""
    return u * v
