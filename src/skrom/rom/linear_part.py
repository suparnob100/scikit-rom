"""Split a residual into a sampled nonlinear part and a linear rest that is projected once.

TL;DR
-----
ECSW and ECM need to sample only the terms that are nonlinear in the state. When a residual is written as
``R = R_nonlinear + R_rest`` with ``R_rest`` affine in the state (and in the history of a time scheme), the rest
is reduced exactly by a projected operator built once, and only ``R_nonlinear`` is sampled.

Notes
-----
The rest can only be projected once if its operator is the same for every parameter value and every time step.
The functions here check that numerically, on the cases they are given, and raise a ``ValueError`` that says
which terms to move into the nonlinear part otherwise. Its constant part (sources, Dirichlet lifting) may depend
on the parameters: callers evaluate it once per parameter value.
"""

from __future__ import annotations

import numpy as np
from skfem import BilinearForm, LinearForm

__all__ = ["difference_form", "split_forms", "linear_rest_operator", "linear_rest_columns", "stack_row_compressed", "state_kwargs"]

_MOVE = ("move the terms that are nonlinear in the state, or whose coefficients depend on the parameters or on "
         "time, into the nonlinear part")


def difference_form(a, b):
    """The linear form ``a - b`` (same arguments: one test function per field, then the form data)."""
    return LinearForm(lambda *args: a.form(*args) - b.form(*args))


def split_forms(residual, jacobian, residual_nonlinear=None, jacobian_nonlinear=None):
    """Return ``(R_nonlinear, J_nonlinear, R_rest, J_rest)``; all None when no nonlinear part is given.

    TL;DR
    -----
    The rest forms are ``residual - residual_nonlinear`` and ``jacobian - jacobian_nonlinear``.
    """
    if residual_nonlinear is None and jacobian_nonlinear is None:
        return None, None, None, None
    if residual_nonlinear is None or jacobian_nonlinear is None:
        raise ValueError("Give both the nonlinear part of the residual and its Jacobian, or neither.")
    # any number of unknowns: one test (and trial) function per field, then the form data
    rest_r = LinearForm(lambda *args: residual.form(*args) - residual_nonlinear.form(*args))
    rest_j = BilinearForm(lambda *args: jacobian.form(*args) - jacobian_nonlinear.form(*args))
    return residual_nonlinear, jacobian_nonlinear, rest_r, rest_j


def _perturbed(u0, n=2, seed=0):
    rng = np.random.default_rng(seed)
    scale = 1.0 + float(np.abs(u0).max())
    return [u0 + 0.1 * scale * rng.standard_normal(u0.size) for _ in range(n)]


def _amax(A):
    n = A.nnz if hasattr(A, "nnz") else np.size(A)
    return float(abs(A).max()) if n else 0.0


def _same(A, B, rtol, floor=0.0):
    return _amax(A - B) <= rtol * max(_amax(B), floor, 1e-300)


# The rest is evaluated as R - R_nonlinear: its round-off is relative to the full forms, not to the rest itself
# (a rest that is only a load has a Jacobian of pure round-off). Checks are floored at this fraction of them.
_FLOOR = 1e-10


def linear_rest_operator(residual, jacobian, u0, cases, *, rtol=1e-8, full=None):
    """Operator ``K`` of a rest residual that is affine in the state, the same in every case.

    TL;DR
    -----
    Check that ``residual(u, *case)`` is affine in ``u`` with the Jacobian ``jacobian(u, *case)``, and that this
    Jacobian is the same for every case (parameter values, time steps); return it as CSR.

    Parameters
    ----------
    residual, jacobian : callable
        ``residual(u, *case)`` and ``jacobian(u, *case)`` of the rest, assembled on the whole mesh.
    u0 : ndarray
        A representative state (the reference of the reduced basis).
    cases : sequence of tuple
        Argument tuples to compare, e.g. ``[(mu_0,), (mu_1,)]`` or ``[(mu_0, 1), (mu_1, n_steps)]``.
    full : tuple of callable, optional
        ``(residual, jacobian)`` of the whole equation, same signatures: the scale of the round-off in the rest.
    """
    cases = [tuple(c) if isinstance(c, (tuple, list)) else (c,) for c in cases]
    ua, ub = _perturbed(np.asarray(u0, float))
    jfloor = _FLOOR / rtol * _amax(full[1](ua, *cases[0]).tocsr()) if full is not None else 0.0
    K = jacobian(ua, *cases[0]).tocsr()
    for case, u in [(cases[0], ub)] + [(c, ub) for c in cases[1:]]:
        if not _same(jacobian(u, *case).tocsr(), K, rtol, jfloor):
            raise ValueError("The rest of the residual (R minus its nonlinear part) has a Jacobian that changes with "
                             "the state, the parameters or time: " + _MOVE + ".")
    for case in cases:
        ra = np.asarray(residual(ua, *case))
        rb = np.asarray(residual(ub, *case))
        rfloor = _FLOOR * float(np.linalg.norm(np.asarray(full[0](ua, *case)))) if full is not None else 0.0
        if np.linalg.norm(rb - ra - K @ (ub - ua)) > max(1e-6 * np.linalg.norm(rb - ra), rfloor, 1e-300):
            raise ValueError("The rest of the residual is not linear in the state, or its Jacobian does not match it: "
                             + _MOVE + ", and check the two Jacobians.")
    return K


def linear_rest_columns(fn, base, directions, cases, *, rtol=1e-8, project=None, full=None):
    """Projected columns of the affine map ``x -> fn(base + x, *case) - fn(base, *case)``.

    TL;DR
    -----
    For a rest residual that depends affinely on a second argument without its own Jacobian form (the state of the
    previous time step, say): one assembly per direction, checked to be linear and the same in every case.

    Parameters
    ----------
    fn : callable
        ``fn(x, *case)`` returns a full residual vector.
    base : ndarray
        Point of evaluation.
    directions : ndarray, shape (N, r)
        Directions (full-length columns, e.g. the reduced basis on the free dofs, zero elsewhere).
    cases : sequence of tuple
        Argument tuples to compare.
    project : callable, optional
        Applied to every residual vector (e.g. ``lambda r: W.T @ r``). Identity by default.
    full : callable, optional
        The whole equation's residual, same signature: the scale of the round-off in the rest.
    """
    project = project or (lambda r: np.asarray(r))
    cases = [tuple(c) if isinstance(c, (tuple, list)) else (c,) for c in cases]
    f0 = project(fn(base, *cases[0]))
    cols = np.column_stack([project(fn(base + directions[:, j], *cases[0])) - f0 for j in range(directions.shape[1])])
    rng = np.random.default_rng(1)
    c = rng.standard_normal(directions.shape[1])
    x = directions @ c
    expect = cols @ c
    floor = 0.0 if full is None else _FLOOR * float(np.linalg.norm(project(full(base + 2.0 * x, *cases[0]))))
    for case in cases:
        got = project(fn(base + 2.0 * x, *case)) - project(fn(base, *case))
        if np.linalg.norm(got - 2.0 * expect) > max(1e-6 * np.linalg.norm(expect), floor, 1e-300):
            raise ValueError("The rest of the residual is not linear in the previous state, or it changes with the "
                             "parameters or time: " + _MOVE + ".")
    return cols


def stack_row_compressed(blocks, *, rtol=1e-13):
    """Stack training blocks (rows: snapshot x reduced mode) with lossless row compression.

    TL;DR
    -----
    Whenever the stacked rows outnumber twice the columns, replace them by ``S[:, None] * Vt`` of their SVD. That
    keeps ``M.T @ M`` (to ``rtol``), so least-squares fits of the column weights (ECSW / ECM, with the target
    ``M @ 1``) and the right singular vectors are unchanged, while memory stays at about ``2 x n_columns`` rows
    however many runs and time steps feed the training.
    """
    acc = None
    for block in blocks:
        block = np.asarray(block, dtype=float)
        acc = block if acc is None else np.vstack([acc, block])
        if acc.shape[0] > 2 * acc.shape[1]:
            _, S, Vt = np.linalg.svd(acc, full_matrices=False)
            keep = S > rtol * S[0] if S.size and S[0] > 0 else slice(0, 0)
            acc = S[keep, None] * Vt[keep]
    if acc is None:
        raise ValueError("No training rows: the training runs are empty.")
    return acc


def state_kwargs(basis, u, fields=(), suffix=""):
    """Form keyword arguments of a state: ``{"u" + suffix: field}`` for one unknown, else one per named field.

    TL;DR
    -----
    For an ElementComposite basis (several unknowns, e.g. axial displacement, deflection and rotation of a beam)
    ``basis.interpolate`` gives one field per unknown; each reaches the forms under its own name.
    """
    if not fields:
        return {"u" + suffix: basis.interpolate(u)}
    return {f + suffix: g for f, g in zip(fields, basis.interpolate(u))}
