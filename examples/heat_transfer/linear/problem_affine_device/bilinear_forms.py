"""Bilinear forms for Thermal device with a stretched cooling channel (written by scikit-rom studio from affine_device.study.json)."""

import numpy as np
from skfem import BilinearForm
from skfem.helpers import *  # noqa: F401,F403
from properties import *  # noqa: F401,F403


@BilinearForm
def fluid_xx(u, v, w):
    return grad(u)[0] * grad(v)[0]

@BilinearForm
def fluid_yy(u, v, w):
    return grad(u)[1] * grad(v)[1]

@BilinearForm
def fluid_transport(u, v, w):
    x = w.x
    return (x[0] - 2.0 / 3.0) * (1.0 - x[0]) * grad(u)[1] * v

@BilinearForm
def source_diffusion(u, v, w):
    return dot(grad(u), grad(v))

@BilinearForm
def strip_diffusion(u, v, w):
    return dot(grad(u), grad(v))

@BilinearForm
def solid_diffusion(u, v, w):
    return dot(grad(u), grad(v))

FORMS = [fluid_xx, fluid_yy, fluid_transport, source_diffusion, strip_diffusion, solid_diffusion]
