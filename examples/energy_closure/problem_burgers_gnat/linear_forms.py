"""Residual form for 1D viscous Burgers (implicit Euler, GNAT) (written by scikit-rom studio from burgers_gnat.study.json)."""

import numpy as np
from skfem import LinearForm
from skfem.helpers import *  # noqa: F401,F403
from properties import *  # noqa: F401,F403


def _inside(w, name):
    """Element mask of a domain at the quadrature points (respects hyper-reduction elem_indices)."""
    mask = dict(w["domains"])[name]
    idx = w.get("elem_indices")
    if idx is not None:
        mask = mask[np.asarray(idx)]
    return np.asarray(mask, dtype=bool)[:, None]


@LinearForm
def R(v, w):
    """Residual <R(u), v>."""
    u = w['u']
    uprev = w['uprev']
    dt = w['dt']
    nu = w['nu']
    return (u - uprev) * v + dt * nu * dot(grad(u), grad(v)) + dt * u * grad(u)[0] * v

FORMS = [R]

BOUNDARY_FORMS = []
