"""Bilinear forms for 3D beam vibration (Newmark, Rayleigh damping) (written by scikit-rom studio from beam_vibration.study.json)."""

import numpy as np
from skfem import BilinearForm
from skfem.helpers import *  # noqa: F401,F403
from properties import *  # noqa: F401,F403


@BilinearForm
def Klam_1(u, v, w):
    return trace(sym_grad(u)) * trace(sym_grad(v))

@BilinearForm
def Kmu_1(u, v, w):
    return 2.0 * ddot(sym_grad(u), sym_grad(v))

@BilinearForm
def Klam_2(u, v, w):
    return trace(sym_grad(u)) * trace(sym_grad(v))

@BilinearForm
def Kmu_2(u, v, w):
    return 2.0 * ddot(sym_grad(u), sym_grad(v))

@BilinearForm
def mass(u, v, w):
    return 7850.0 * dot(u, v)

FORMS = [Klam_1, Kmu_1, Klam_2, Kmu_2, mass]
