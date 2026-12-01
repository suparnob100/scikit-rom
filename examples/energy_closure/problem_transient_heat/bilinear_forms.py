"""Bilinear forms for 2D transient heat with a Gaussian source (written by scikit-rom studio from transient_heat.study.json)."""

import numpy as np
from skfem import BilinearForm
from skfem.helpers import *  # noqa: F401,F403
from properties import *  # noqa: F401,F403


@BilinearForm
def mass(u, v, w):
    return u * v

@BilinearForm
def diffusion(u, v, w):
    return dot(grad(u), grad(v))

FORMS = [mass, diffusion]
