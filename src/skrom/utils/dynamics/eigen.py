"""Generalized eigenproblems for eigenfrequency studies.

TL;DR
-----
``solve_eigen`` returns the lowest modes of ``K x = lam M x`` on the free
dofs, scattered back to full vectors; ``reduced_eigen`` does the same for a
Galerkin-projected pair ``V^T K V``, ``V^T M V``.
"""

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
import scipy.sparse.linalg as spla


def solve_eigen(K, M, k=1, *, free_dofs=None, sigma=0.0):
    """Lowest ``k`` eigenpairs of ``K x = lam M x`` by shift-invert Lanczos.

    When ``k`` is the number of free dofs, a dense solver is used, because Lanczos cannot return all pairs.

    Returns
    -------
    lam : ndarray (k,)
        Eigenvalues in ascending order (``omega = sqrt(lam)`` for structures).
    modes : ndarray (N, k)
        Mode shapes, zero on constrained dofs, M-orthonormal on the free dofs.
    """
    K = sp.csr_matrix(K)
    M = sp.csr_matrix(M)
    N = K.shape[0]
    free = np.arange(N) if free_dofs is None else np.asarray(free_dofs, dtype=int)
    if not 1 <= k <= len(free):
        raise ValueError(f"k must be between 1 and the number of free dofs ({len(free)}); got {k}.")
    Kf, Mf = K[free][:, free], M[free][:, free]
    if k == len(free):
        vals, vecs = sla.eigh(Kf.toarray(), Mf.toarray())
    else:
        vals, vecs = spla.eigsh(Kf, k=k, M=Mf, sigma=sigma, which="LM")
    order = np.argsort(vals)
    modes = np.zeros((N, k))
    modes[free] = vecs[:, order]
    return vals[order], modes


def reduced_eigen(K, M, V, k=1):
    """Lowest ``k`` eigenpairs of the projected pair; modes returned in full space."""
    V = np.asarray(V)
    Kr = V.T @ (K @ V)
    Mr = V.T @ (M @ V)
    vals, vecs = sla.eigh(Kr, Mr, subset_by_index=[0, k - 1])
    return vals, V @ vecs


__all__ = ["reduced_eigen", "solve_eigen"]
