"""Residual form for Von Karman beam: large-amplitude vibration (written by scikit-rom studio from von_karman_beam.study.json)."""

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
def R(u_t, w_t, th_t, w_):
    """Residual <R(u), v>."""
    u = w_['u']
    w = w_['w']
    th = w_['th']
    h = w_['h']
    N = EA(h) * (grad(u)[0] + 0.5 * grad(w)[0] ** 2)        # axial force, von Karman strain
    M = EI(h) * grad(th)[0]                                 # bending moment
    Q = kGA(h) * (grad(w)[0] - th)                         # shear force
    return N * (grad(u_t)[0] + grad(w)[0] * grad(w_t)[0]) + M * grad(th_t)[0] + Q * (grad(w_t)[0] - th_t)


@LinearForm
def R_nonlinear(u_t, w_t, th_t, w_):
    """Nonlinear part of R, sampled by ECSW / ECM; R - R_nonlinear is projected once."""
    u = w_['u']
    w = w_['w']
    h = w_['h']
    return EA(h) * (0.5 * grad(w)[0] ** 2 * grad(u_t)[0] + (grad(u)[0] + 0.5 * grad(w)[0] ** 2) * grad(w)[0] * grad(w_t)[0])

FORMS = [R]
