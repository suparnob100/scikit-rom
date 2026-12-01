"""Residual and forcing forms for nonlinear heat conduction."""

from properties import k, q
from skfem import LinearForm
from skfem.helpers import dot, grad


@LinearForm
def R(v, p):
    """Return the weak residual ``K(T, mu) T - f(T, mu)``."""
    u = p["u_prev"]
    mask = p["global_mask"]
    elements = p.get("elem_indices")
    k_val, _ = k(
        u,
        p["k_param"],
        global_mask=mask,
        elem_indices=elements,
    )
    q_val, _ = q(
        u,
        p["q_param"],
        global_mask=mask,
        elem_indices=elements,
    )
    return k_val * dot(grad(u), grad(v)) - q_val * v


@LinearForm
def forcing(v, p):
    """Return the weak nonlinear forcing vector ``f(T, mu)``."""
    q_val, _ = q(
        p["u_prev"],
        p["q_param"],
        global_mask=p["global_mask"],
        elem_indices=p.get("elem_indices"),
    )
    return q_val * v
