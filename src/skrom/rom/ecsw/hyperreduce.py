"""End-to-end ECSW hyper-reduction training.

TL;DR
-----
This module combines randomized SVD and bounded NNLS to compute sparse ECSW weights.

Notes
-----
It can reduce the constraint matrix, solve for nonnegative weights, and optionally plot training diagnostics.
"""

import matplotlib.pyplot as plt  # Provides a MATLAB-like interface for plotting
import numpy as np
from sklearn.utils.extmath import randomized_svd

from .custom_nnls import NNLSSolver


def _orthonormal_training_rows(qoi, n_components):
    """Return a numerically independent orthonormal basis for the row space."""
    max_components = min(qoi.shape)
    requested = max_components if n_components is None else int(n_components)
    if requested < 1:
        raise ValueError("n_components must be positive or None.")
    requested = min(requested, max_components)

    if requested == max_components:
        _, singular_values, right_vectors = np.linalg.svd(
            qoi,
            full_matrices=False,
        )
    else:
        _, singular_values, right_vectors = randomized_svd(
            qoi,
            n_components=requested,
            random_state=22,
            n_oversamples=min(30, max_components - requested),
            n_iter=2,
        )

    if singular_values.size == 0 or singular_values[0] == 0:
        raise ValueError("ECSW training matrix has no nonzero row-space directions.")

    rank_tolerance = (
        np.finfo(singular_values.dtype).eps
        * max(qoi.shape)
        * singular_values[0]
    )
    effective_rank = int(np.count_nonzero(singular_values > rank_tolerance))
    return (
        right_vectors[:effective_rank],
        singular_values,
        effective_rank,
    )


def hyperreduce(
    qoi,
    n_components=500,
    verbosity=2,
    plot=True,
    const_tol=1e-10,
    zero_tol=1e-14,
    svd=False,
    nnls_n_outer=1500,
    nnls_n_inner=400,
):
    """Perform hyper-reduction via randomized SVD followed by a bounded NNLS solve.
    
    TL;DR
    -----
    Perform hyper-reduction via randomized SVD followed by a bounded NNLS solve.
    
    Notes
    -----
    The hyper-reduction pipeline includes:
    
    1. (Optional) Randomized SVD of the quantity of interest (QoI) matrix to reduce its dimensionality.
    
    2. Construction of lower and upper bound constraints around the projected right-hand side vector.
    
    3. Bounded Non-Negative Least Squares (NNLS) solve using the `NNLSSolver`.
    
    4. (Optional) Visualization of singular value decay and NNLS solution coefficients.
    
    Parameters
    ----------
    qoi : array_like, shape (n_samples, n_features)
        Quantity of interest matrix on which hyper-reduction is performed.
    n_components : int, optional
        Number of singular value decomposition components to retain when `svd=True`.
        Must be less than or equal to \\min(n_samples, n_features). Default is 500.
    verbosity : int, optional
        Verbosity level for the NNLS solver. Higher values yield more diagnostic output.
        Default is 2.
    plot : bool, optional
        Whether to display plots for singular value decay and the NNLS solution vector.
        Default is True.
    const_tol : float, optional
        Relative tolerance of the fit: the NNLS stops once every entry of the residual
        G x - d is within const_tol * max|d|, with d = G 1 the integral over all elements
        (the ECSW criterion ||G x - d|| <= tau ||d||, in the max norm). Relative, so the
        number of elements does not depend on how the residual is scaled. Default 1e-10.
    zero_tol : float, optional
        Threshold below which NNLS solution coefficients are considered zero.
        Default is 1e-14.
    svd : bool, optional
        If True, apply randomized SVD preprocessing to `qoi`, otherwise solve NNLS
        directly on the original data. Default is False.
    
    Returns
    -------
    x : ndarray, shape (n_features,) or (n_components,)
        Coefficients from the bounded NNLS solve representing the hyper-reduction weights.
    flag : int
        Exit status flag returned by the NNLS solver (e.g., 0 indicates successful convergence).
    
    Raises
    ------
    ValueError
        If `n_components` is greater than the minimum dimension of `qoi` when `svd=True`.
    
    Notes
    -----
    - The `randomized_svd` step (when enabled) uses oversampling and power iterations
      for stability and accuracy.
    - The NNLS stops once

      .. math::
         \\max_i |(V_q^{\\mathrm{eff}} x - d_q)_i| \\le \\mathrm{const\\_tol}\\, \\max_i |(d_q)_i|,

      where
    
      .. math::
         d_q = V_q^{\\mathrm{eff}} \\mathbf{1}
    
      is the projected right-hand side vector.
    - The final hyper-reduced error is computed internally as
    
      .. math::
         \\frac{\\|qoi\\mathbf{1} - qoi\\,x\\|_2}{\\|qoi\\mathbf{1}\\|_2}
    
      and printed for diagnostic purposes.
    
    Examples
    --------
    >>> import numpy as np
    >>> from skrom.rom.ecsw.hyperreduce import hyperreduce
    >>> data = np.random.rand(100, 200)
    >>> x, flag = hyperreduce(data, n_components=50, svd=True, plot=False)
    >>> print("Exit flag:", flag)
    >>> print("Active basis vectors:", np.sum(x > 0))
    """
    qoi = np.asarray(qoi)
    if qoi.ndim != 2:
        raise ValueError("qoi must be a two-dimensional training matrix.")
    if not np.all(np.isfinite(qoi)):
        raise ValueError("qoi must contain only finite values.")

    if svd:
        print("Compressing the ECSW training row space with SVD...")
        V_q_eff, s, effective_rank = _orthonormal_training_rows(
            qoi,
            n_components,
        )
        if plot:
            total_energy = np.sum(s**2)
            plt.semilogy(
                1 - (np.cumsum(s**2) / total_energy) + 1e-15,
                'o-', ms=4, markevery=8
            )
            plt.title('Relative Residual Energy')
            plt.xlabel('Number of Components')
            plt.ylabel('Uncaptured variance')
            plt.grid(True)
            plt.show()
        d_q = V_q_eff @ np.ones(V_q_eff.shape[1])
        print(
            "ECSW row-space rank:",
            effective_rank,
            "of",
            min(qoi.shape),
        )
        print("magnitude of d_q:", np.linalg.norm(d_q))
    else:
        V_q_eff = qoi
        d_q = V_q_eff @ np.ones(V_q_eff.shape[1])

    rhs_avg = d_q
    # NNLSSolver applies its (absolute) const_tol to bound violations; equal lower and
    # upper targets avoid counting the tolerance twice. const_tol here is relative to d.
    b_lower = rhs_avg
    b_upper = rhs_avg
    scale = float(np.max(np.abs(d_q))) if d_q.size else 0.0
    if scale == 0.0:
        raise ValueError("ECSW target d = G 1 is zero: the training matrix integrates to nothing.")

    nnls_solver = NNLSSolver(
        verbosity=verbosity,
        n_outer=nnls_n_outer,
        n_inner=nnls_n_inner,
        const_tol=const_tol * scale,
        zero_tol=zero_tol
    )

    print("\nStarting NNLS solve...")
    x, flag = nnls_solver.solve(V_q_eff, b_lower, b_upper)
    print(f"\nSolve complete with exit flag: {flag}")
    print("\nNumber of nonzero elements in x:", np.sum(x > 0), "out of", len(x))

    if plot:
        plt.figure()
        plt.title('NNLS Solution')
        plt.xlabel('Index')
        plt.ylabel('Value')
        plt.stem(x)

    qoi_all_elem = qoi @ np.ones(qoi.shape[1])
    qoi_hyper = qoi @ x
    error_h = np.linalg.norm(qoi_all_elem - qoi_hyper) / np.linalg.norm(qoi_all_elem)
    print("Hyper-reduced error (normalized):", error_h)

    return x, flag
