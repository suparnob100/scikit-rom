"""Jacobian form for 1D viscous Burgers (implicit Euler, GNAT) (written by scikit-rom studio from burgers_gnat.study.json)."""

import numpy as np
from skfem import BilinearForm
from skfem.helpers import *  # noqa: F401,F403
from properties import *  # noqa: F401,F403
from linear_forms import _inside  # noqa: F401


@BilinearForm
def J(du, v, w):
    """Jacobian <R'(u) du, v>."""
    u = w['u']
    dt = w['dt']
    nu = w['nu']
    return du * v + dt * nu * dot(grad(du), grad(v)) + dt * (du * grad(u)[0] + u * grad(du)[0]) * v

FORMS = [J]

BOUNDARY_FORMS = []
