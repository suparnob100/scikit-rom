"""Jacobian form for Von Karman beam: large-amplitude vibration (written by scikit-rom studio from von_karman_beam.study.json)."""

import numpy as np
from skfem import BilinearForm
from skfem.helpers import *  # noqa: F401,F403
from properties import *  # noqa: F401,F403
from linear_forms import _inside  # noqa: F401


@BilinearForm
def J(du, dw, dth, u_t, w_t, th_t, w_):
    """Jacobian <R'(u) du, v>."""
    u = w_['u']
    w = w_['w']
    h = w_['h']
    N = EA(h) * (grad(u)[0] + 0.5 * grad(w)[0] ** 2)
    dN = EA(h) * (grad(du)[0] + grad(w)[0] * grad(dw)[0])
    return (dN * (grad(u_t)[0] + grad(w)[0] * grad(w_t)[0]) + N * grad(dw)[0] * grad(w_t)[0]
            + EI(h) * grad(dth)[0] * grad(th_t)[0] + kGA(h) * (grad(dw)[0] - dth) * (grad(w_t)[0] - th_t))


@BilinearForm
def J_nonlinear(du, dw, dth, u_t, w_t, th_t, w_):
    """Jacobian of R_nonlinear."""
    u = w_['u']
    w = w_['w']
    h = w_['h']
    return EA(h) * (grad(w)[0] * grad(dw)[0] * grad(u_t)[0] + ((grad(du)[0] + grad(w)[0] * grad(dw)[0]) * grad(w)[0] + (grad(u)[0] + 0.5 * grad(w)[0] ** 2) * grad(dw)[0]) * grad(w_t)[0])


@BilinearForm
def MASS(du, dw, dth, u_t, w_t, th_t, w_):
    """Mass (inertia) form: M u'' in the equation of motion."""
    h = w_['h']
    return mA(h) * (du * u_t + dw * w_t) + mI(h) * dth * th_t

FORMS = [J]
