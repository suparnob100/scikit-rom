"""POD variants used in the reduced-order modelling community.

TL;DR
-----
Every function takes snapshots as rows, ``data`` of shape
``(n_snapshots, n_dofs)`` like ``svd_mode_selector``, and returns
``(n_modes, U, singular_values)`` with ``U`` of shape ``(n_dofs, r)``.
``n_modes`` uses the same relative reconstruction-error tolerance as
``svd_mode_selector``, so the singular values can go straight into
``svd_tolerance_explorer`` and the modes into ``pod_mode_explorer``.

Variants
--------
``weighted_pod``
    Method of snapshots (Sirovich, 1987) in a finite-element inner product
    ``<u, v>_M = u^T M v``. Modes are M-orthonormal, so truncation is
    optimal in the L2 or H1 norm of the field rather than the Euclidean norm
    of the dof vector, which matters on non-uniform meshes.
``randomized_pod``
    Randomized range finder with power iterations (Halko, Martinsson and
    Tropp, 2011). Cost grows with the target rank, not with the number of
    snapshots.
``IncrementalPOD`` / ``incremental_pod``
    Brand's incremental SVD (Brand, 2002; as used in libROM). Snapshots are
    added one at a time, so the full snapshot matrix never has to be held.
``hierarchical_pod``
    Two-level (nested) POD for transient data: a POD in time for each
    parameter, then a POD of the scaled local modes (as in POD-greedy,
    Haasdonk and Ohlberger, 2008).
``fem_inner_product``
    Builds the Gram matrix ``M`` with scikit-fem: L2 mass, H1 seminorm or
    full H1, optionally restricted to free dofs.
"""

from __future__ import annotations

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp

from .svd import _relative_reconstruction_error, _svd, svd_mode_selector

__all__ = [
    "IncrementalPOD",
    "fem_inner_product",
    "hierarchical_pod",
    "incremental_pod",
    "pod",
    "randomized_pod",
    "weighted_pod",
]


def _rows(data):
    X = np.asarray(data, dtype=float)
    if X.ndim != 2 or X.size == 0:
        raise ValueError("data must be a non-empty array of shape (n_snapshots, n_dofs).")
    return X


def _count(singular_values, tolerance, total_energy=None, missing_energy=None):
    """Mode count with the same convention as ``svd_mode_selector``.

    ``total_energy`` (``||X||^2``) lets a truncated spectrum be judged
    against the true total. ``missing_energy`` is the energy outside the
    computed modes, when it is known directly; otherwise it is the total minus
    the spectrum, which cannot resolve less than round-off of the total.
    If no computed mode reaches ``tolerance`` the
    full computed rank is returned with a warning; ``svd_mode_selector``'s
    fallback of 1 is meant for complete spectra only.
    """
    s = np.asarray(singular_values, dtype=float)
    if total_energy is None:
        err = _relative_reconstruction_error(s)
        uncaptured = 0.0
    else:
        e2 = s**2
        total = float(total_energy)
        # Energy beyond the computed modes. Below ~1e3 eps of the total it is
        # round-off from forming ||X||^2, not missing modes.
        if missing_energy is not None:
            uncaptured = float(missing_energy)
            if uncaptured <= (1e2 * np.finfo(float).eps) ** 2 * total:
                uncaptured = 0.0
        else:
            uncaptured = max(total - float(e2.sum()), 0.0)
            if uncaptured <= 1e3 * np.finfo(float).eps * total:
                uncaptured = 0.0
        tail = np.cumsum(e2[::-1])[::-1]  # accurate energy of modes i, i+1, ...
        err = np.maximum(np.sqrt((tail + uncaptured) / total), np.finfo(float).eps)
    hit = np.flatnonzero(err < float(tolerance))
    if hit.size:
        return int(hit[0] + 1)
    lost = np.sqrt(uncaptured / total) if uncaptured else 0.0
    if lost == 0.0 or lost < float(tolerance):
        return int(s.size)  # all computed modes together reach the tolerance
    import warnings

    warnings.warn(
        f"tolerance {tolerance:g} is not reached with the {s.size} computed modes "
        f"(best {lost:.2e}); returning all of them",
        stacklevel=3,
    )
    return int(s.size)


# ------------------------------------------------------------------ FEM inner products


def fem_inner_product(basis, kind="l2", *, free_dofs=None):
    """Gram matrix of a finite-element space, assembled with scikit-fem.

    Parameters
    ----------
    basis : skfem.CellBasis
        The ``basis`` stored by ``fom_simulation`` / ``rom_simulation``.
    kind : {"l2", "h1_semi", "h1"}
        ``l2``: mass matrix. ``h1_semi``: stiffness (Laplacian) matrix.
        ``h1``: their sum. Vector elements use the component-wise forms.
    free_dofs : array_like of int, optional
        Restrict rows and columns to these dofs (for snapshots stored on
        free dofs only).

    Returns
    -------
    scipy.sparse.csr_matrix
    """
    from skfem import BilinearForm, ElementVector, asm
    from skfem.helpers import ddot, dot, grad

    vector = isinstance(basis.elem, ElementVector)

    @BilinearForm
    def mass(u, v, _):
        return dot(u, v) if vector else u * v

    @BilinearForm
    def stiff(u, v, _):
        return ddot(grad(u), grad(v)) if vector else dot(grad(u), grad(v))

    if kind == "l2":
        M = asm(mass, basis)
    elif kind == "h1_semi":
        M = asm(stiff, basis)
    elif kind == "h1":
        M = asm(mass, basis) + asm(stiff, basis)
    else:
        raise ValueError("kind must be 'l2', 'h1_semi' or 'h1'")
    M = sp.csr_matrix(M)
    if free_dofs is not None:
        idx = np.asarray(free_dofs, dtype=int)
        M = M[idx][:, idx]
    return M


# ------------------------------------------------------------------ method of snapshots


def _m_qr(A, M, drop=1e-13):
    """``A = Q R`` with ``Q^T M Q = I`` (Gram-Schmidt in the M inner product, twice).

    Columns whose remaining M-norm is below ``drop`` times their original
    M-norm are dependent and get no new direction.
    """
    n = A.shape[1]
    Q = np.zeros((A.shape[0], 0))
    MQ = np.zeros((A.shape[0], 0))
    R = np.zeros((0, n))
    for j in range(n):
        v = A[:, j].copy()
        Mv = M @ v
        norm0 = np.sqrt(max(v @ Mv, 0.0))
        coeff = np.zeros(Q.shape[1])
        for _ in range(2):  # "twice is enough" (Giraud et al., 2005)
            c = MQ.T @ v
            v -= Q @ c
            coeff += c
        Mv = M @ v
        nv = np.sqrt(max(v @ Mv, 0.0))
        if nv > drop * max(norm0, np.finfo(float).tiny):
            Q = np.hstack([Q, (v / nv)[:, None]])
            MQ = np.hstack([MQ, (Mv / nv)[:, None]])
            R = np.vstack([R, np.zeros((1, n))])
            R[-1, j] = nv
        R[: coeff.size, j] = coeff
    return Q, R


def weighted_pod(data, M=None, tolerance=1e-3, *, algorithm="qr", rcond=1e-14):
    """POD in the inner product ``<u, v> = u^T M v``.

    Parameters
    ----------
    M : sparse matrix, optional
        Gram matrix, for example ``fem_inner_product(basis, "l2")``. ``None``
        is the Euclidean POD and matches ``svd_mode_selector``.
    algorithm : {"qr", "snapshots"}
        ``qr``: M-orthogonal QR of the snapshots, then the SVD of the small
        ``R`` factor; accurate to round-off over the whole spectrum.
        ``snapshots``: the classical method of snapshots (Sirovich, 1987),
        an eigenproblem of ``X M X^T``. Faster for many dofs, but squaring
        the singular values limits it to about ``1e-8 * sigma_1``, so
        tolerances below ~1e-7 are not reliable.

    Returns
    -------
    n_modes : int
    U : ndarray (n_dofs, r)
        Modes with ``U.T @ M @ U = I`` (r = numerical rank).
    singular_values : ndarray (r,)
        Singular values of ``M^{1/2} X^T``.
    """
    X = _rows(data)
    total = float(np.sum(X * (X if M is None else np.asarray(M @ X.T).T)))
    if M is None and algorithm == "qr":
        U, s, _ = _svd(X)  # scikit-rom's own SVD (svd.py)
    elif algorithm == "qr":
        Q, R = _m_qr(X.T, sp.csr_matrix(M))
        Ur, s, _ = np.linalg.svd(R, full_matrices=False)
        U = Q @ Ur
    elif algorithm == "snapshots":
        MX = X.T if M is None else np.asarray(M @ X.T)
        C = X @ MX
        lam, W = np.linalg.eigh(0.5 * (C + C.T))
        order = np.argsort(lam)[::-1]
        lam, W = lam[order], W[:, order]
        keep = lam > rcond * max(lam[0], np.finfo(float).tiny)
        s = np.sqrt(lam[keep])
        U = (X.T @ W[:, keep]) / s
    else:
        raise ValueError("algorithm must be 'qr' or 'snapshots'")
    keep = s > np.finfo(float).eps * max(s[0], np.finfo(float).tiny) * max(X.shape)
    U, s = U[:, keep], s[keep]
    return _count(s, tolerance, total_energy=total), U, s


# ------------------------------------------------------------------ randomized


def randomized_pod(data, rank, tolerance=1e-3, *, oversampling=10, power_iterations=2, seed=0):
    """Randomized SVD of the snapshot matrix (Halko, Martinsson and Tropp).

    Parameters
    ----------
    rank : int
        Number of modes to compute.
    oversampling : int
        Extra random directions; 5 to 10 is the usual choice.
    power_iterations : int
        Subspace iterations; raise for slowly decaying spectra.

    Notes
    -----
    ``n_modes`` is chosen against the exact total energy ``||X||_F^2`` and the
    measured projection error of the computed modes, so the truncation error is
    exact even though only ``rank`` singular values are computed. A warning says
    when ``rank`` modes do not reach ``tolerance``.
    """
    X = _rows(data)
    A = X.T  # (n_dofs, n_snapshots)
    k = min(int(rank) + int(oversampling), min(A.shape))
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(A @ rng.standard_normal((A.shape[1], k)))
    for _ in range(int(power_iterations)):
        Z, _ = np.linalg.qr(A.T @ Q)
        Q, _ = np.linalg.qr(A @ Z)
    Ub, s, _ = np.linalg.svd(Q.T @ A, full_matrices=False)
    r = min(int(rank), s.size)
    U, s = Q @ Ub[:, :r], s[:r]
    missing = float(np.sum((A - U @ (U.T @ A)) ** 2))        # measured, so a tight tolerance is judged correctly
    return _count(s, tolerance, total_energy=float(np.sum(X**2)), missing_energy=missing), U, s


# ------------------------------------------------------------------ incremental (Brand)


class IncrementalPOD:
    """Brand's incremental SVD, one snapshot at a time.

    Parameters
    ----------
    tolerance : float
        Relative threshold for adding a new direction: a snapshot whose
        residual against the current basis is below ``tolerance * ||u||`` only
        rotates the basis.
    max_rank : int, optional
        Hard cap on the basis size.
    reorthogonalize_every : int
        QR re-orthogonalization period, to control round-off drift.

    Attributes
    ----------
    U : ndarray (n_dofs, r)
    s : ndarray (r,)
    n_seen : int
    """

    def __init__(self, tolerance=1e-10, max_rank=None, reorthogonalize_every=20):
        self.tol, self.max_rank, self.reorth = float(tolerance), max_rank, int(reorthogonalize_every)
        self.U, self.s, self.n_seen, self.energy = None, None, 0, 0.0

    def update(self, u):
        c = np.asarray(u, dtype=float).ravel()
        nc = np.linalg.norm(c)
        self.energy += nc**2
        self.n_seen += 1
        if self.U is None:
            if nc == 0:
                return self
            self.U, self.s = (c / nc)[:, None], np.array([nc])
            return self
        p = self.U.T @ c
        e = c - self.U @ p
        dp = self.U.T @ e  # second Gram-Schmidt pass keeps U orthonormal
        p += dp
        e -= self.U @ dp
        ne = np.linalg.norm(e)
        r = self.s.size
        if ne > self.tol * max(nc, np.finfo(float).tiny):
            K = np.zeros((r + 1, r + 1))
            K[:r, :r] = np.diag(self.s)
            K[:r, r] = p
            K[r, r] = ne
            Uk, sk, _ = np.linalg.svd(K)
            self.U = np.hstack([self.U, (e / ne)[:, None]]) @ Uk
        else:
            K = np.hstack([np.diag(self.s), p[:, None]])
            Uk, sk, _ = np.linalg.svd(K, full_matrices=False)
            self.U = self.U @ Uk
        keep = sk > self.tol * sk[0]
        if self.max_rank is not None:
            keep[int(self.max_rank):] = False
        self.U, self.s = self.U[:, keep], sk[keep]
        if self.reorth and self.n_seen % self.reorth == 0:
            Q, R = np.linalg.qr(self.U)
            Uq, sq, _ = np.linalg.svd(R * self.s, full_matrices=False)
            self.U, self.s = Q @ Uq, sq
        return self

    def result(self, tolerance=1e-3):
        """``(n_modes, U, singular_values)`` like the other variants."""
        if self.U is None:
            raise ValueError("no non-zero snapshot was added")
        return _count(self.s, tolerance, total_energy=self.energy), self.U, self.s


def incremental_pod(data, tolerance=1e-3, *, add_tolerance=1e-10, max_rank=None):
    """Run ``IncrementalPOD`` over the rows of ``data``."""
    inc = IncrementalPOD(add_tolerance, max_rank)
    for row in _rows(data):
        inc.update(row)
    return inc.result(tolerance)


# ------------------------------------------------------------------ two-level (nested)


def hierarchical_pod(samples, tolerance=1e-3, *, local_tolerance=1e-6, M=None):
    """Two-level POD for transient snapshots ``(n_params, n_times, n_dofs)``.

    For each parameter, a POD in time keeps the modes needed for
    ``local_tolerance``; the local modes scaled by their singular values are
    then compressed by a global POD. The memory peak is one trajectory,
    and the global SVD acts on far fewer columns than all time steps.
    """
    S = np.asarray(samples, dtype=float)
    if S.ndim != 3:
        raise ValueError("samples must have shape (n_params, n_times, n_dofs)")
    cols, total = [], 0.0
    for traj in S:
        n, U, s = weighted_pod(traj, M, local_tolerance)
        cols.append(U[:, :n] * s[:n])
        total += float(np.sum(s**2))  # energy of the full trajectory, not only the kept part
    _, U, s = weighted_pod(np.hstack(cols).T, M, tolerance)
    return _count(s, tolerance, total_energy=total), U, s


# ------------------------------------------------------------------ dispatcher

_METHODS = {
    "svd": lambda X, tol, **kw: svd_mode_selector(X, tol, return_singular_values=True, **kw),
    "snapshots": lambda X, tol, M=None, **kw: weighted_pod(X, M, tol, **kw),
    "randomized": lambda X, tol, rank=50, **kw: randomized_pod(X, rank, tol, **kw),
    "incremental": lambda X, tol, **kw: incremental_pod(X, tol, **kw),
    "hierarchical": lambda X, tol, **kw: hierarchical_pod(X, tol, **kw),
}


def pod(data, method="svd", tolerance=1e-3, **kwargs):
    """Dispatch to a POD variant by name; returns ``(n_modes, U, singular_values)``.

    ``method`` is one of ``svd`` (scikit-rom's ``svd_mode_selector``), ``snapshots`` (pass ``M=``), ``randomized``
    (pass ``rank=``), ``incremental`` or ``hierarchical``.
    """
    if method not in _METHODS:
        raise ValueError(f"method must be one of {sorted(_METHODS)}")
    return _METHODS[method](data, tolerance, **kwargs)
