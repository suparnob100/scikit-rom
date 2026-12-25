"""Newton matrix: the derivative of the residual in linear_forms.py with respect to u."""

from skfem import BilinearForm
from skfem.helpers import dot, grad

from properties import conductivity, conductivity_slope


@BilinearForm
def tangent(du, v, w):
    u, mu = w["u"], w["mu"]
    return conductivity(u, mu) * dot(grad(du), grad(v)) + conductivity_slope(u, mu) * du * dot(grad(u), grad(v))
