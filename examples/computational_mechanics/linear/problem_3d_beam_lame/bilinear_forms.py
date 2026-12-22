"""Bilinear forms for Clamped 3D beam with Lamé parameters and three face loads (written by scikit-rom studio from beam_lame.study.json)."""

import numpy as np
from skfem import BilinearForm
from skfem.helpers import *  # noqa: F401,F403
from properties import *  # noqa: F401,F403


@BilinearForm
def shear(u, v, w):
    return 2.0 * ddot(sym_grad(u), sym_grad(v))

@BilinearForm
def dilatation(u, v, w):
    return div(u) * div(v)

FORMS = [shear, dilatation]
