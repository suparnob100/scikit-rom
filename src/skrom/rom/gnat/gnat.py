"""GNAT training and online update helpers.

TL;DR
-----
This module trains GNAT sample rows and solves small sampled Newton updates.

Notes
-----
GNAT uses gappy POD to approximate nonlinear residuals.  This implementation
uses one shared basis for residuals and Jacobian actions.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import qr

from skrom.utils.reduced_basis.svd import svd_mode_selector


def collect_gnat_snapshots(residuals, *, free_dofs=None):
    """Validate and stack residual vectors from nonlinear iterations.

    Parameters
    ----------
    residuals : array_like or iterable of array_like
        Residual vectors collected during training.
    free_dofs : array_like of int, optional
        Global free-DOF indices to keep when residuals include constrained DOFs.
    """
    if isinstance(residuals, np.ndarray) and residuals.ndim in {1, 2}:
        matrix = np.atleast_2d(np.asarray(residuals, dtype=float))
    else:
        vectors = [np.asarray(value, dtype=float).ravel() for value in residuals]
        if not vectors:
            raise ValueError("GNAT residual snapshots must not be empty.")
        width = vectors[0].size
        if any(vector.size != width for vector in vectors):
            raise ValueError("All GNAT residual snapshots must have equal size.")
        matrix = np.vstack(vectors)
    if matrix.ndim != 2 or matrix.size == 0:
        raise ValueError(
            "GNAT residual snapshots must form a non-empty 2-D matrix."
        )
    if not np.all(np.isfinite(matrix)):
        raise ValueError("GNAT residual snapshots must contain finite values.")
    if free_dofs is not None:
        indices = _index_vector(free_dofs, "free_dofs")
        if indices.max() >= matrix.shape[1]:
            raise ValueError("free_dofs lies outside the residual snapshot vectors.")
        matrix = matrix[:, indices]
        if matrix.size == 0:
            raise ValueError(
                "GNAT residual snapshots must remain non-empty after applying "
                "free_dofs."
            )
    return matrix


class GNAT:
    """Train the gappy-POD operators used by GNAT.

    Parameters
    ----------
    sampling_space : skfem Basis or mesh-like object
        Space used to map sampled DOFs to finite elements.
    residual_snapshots : ndarray, shape (n_snapshots, n_dofs)
        Residuals collected at nonlinear iterations.
    tol : float, default=1e-6
        Relative POD reconstruction-error tolerance.
    n_modes : int, optional
        Explicit residual-basis size.  Overrides ``tol`` when supplied.
    n_samples : int, optional
        Number of sampled residual rows.  It must be at least the largest
        residual/Jacobian basis dimension.  By default it is the number of
        working basis vectors plus ``oversampling``.
    oversampling : int, default=0
        Extra sampled rows used when ``n_samples`` is omitted.
    free_dofs : ndarray, optional
        Global indices represented by snapshot columns for compact free-DOF
        storage.
    normalize_snapshots : bool, default=False
        Normalize every numerically nonzero snapshot before computing its POD
        basis.
    """

    def __init__(
        self,
        sampling_space,
        residual_snapshots,
        *,
        tol=1e-6,
        n_modes=None,
        n_samples=None,
        oversampling=0,
        free_dofs=None,
        normalize_snapshots=False,
        verbose=False,
    ):
        self.sampling_space = sampling_space
        self.mesh = getattr(sampling_space, "mesh", sampling_space)
        self.residual_snapshots = _snapshot_matrix(
            residual_snapshots,
            "residual_snapshots",
            normalize=normalize_snapshots,
        )
        self.tol = _tolerance(tol, "tol")
        self.n_modes_requested = _optional_positive_integer(n_modes, "n_modes")
        self.n_samples_requested = _optional_positive_integer(
            n_samples,
            "n_samples",
        )
        self.oversampling = _nonnegative_integer(oversampling, "oversampling")
        self.free_dofs = (
            None if free_dofs is None else _index_vector(free_dofs, "free_dofs")
        )
        self.normalize_snapshots = bool(normalize_snapshots)
        self.verbose = bool(verbose)

        self._validate_dof_mapping()

    def fit(self):
        """Compute POD bases, sample rows, sample mesh, and gappy operators."""
        (
            self.residual_basis,
            self.residual_singular_values,
        ) = _pod_basis(
            self.residual_snapshots,
            self.tol,
            self.n_modes_requested,
        )

        self.jacobian_basis = self.residual_basis
        self.jacobian_singular_values = self.residual_singular_values

        working_basis = self.residual_basis
        minimum_samples = self.residual_basis.shape[1]
        if self.n_samples_requested is None:
            n_samples = min(
                working_basis.shape[0],
                working_basis.shape[1] + self.oversampling,
            )
        else:
            n_samples = self.n_samples_requested
        if not minimum_samples <= n_samples <= working_basis.shape[0]:
            raise ValueError(
                "n_samples must lie between the largest GNAT basis dimension "
                f"({minimum_samples}) and the number of snapshot DOFs "
                f"({working_basis.shape[0]})."
            )

        self.local_sample_indices = _gappy_sample_rows(
            working_basis,
            n_samples,
        )
        sampled_residual_basis = self.residual_basis[
            self.local_sample_indices
        ]
        _require_full_column_rank(sampled_residual_basis, "residual")

        self.residual_gappy_operator = np.linalg.pinv(sampled_residual_basis)
        self.jacobian_gappy_operator = self.residual_gappy_operator
        self.sample_indices = self._global_sample_indices(
            self.local_sample_indices
        )
        self.element_weights = self._element_mask(self.sample_indices)
        self.residual_condition = float(np.linalg.cond(sampled_residual_basis))
        self.jacobian_condition = self.residual_condition

        if self.verbose:
            print(
                "GNAT retained "
                f"{self.residual_basis.shape[1]} residual modes and selected "
                f"{self.sample_indices.size} sampled DOFs on "
                f"{np.count_nonzero(self.element_weights)} elements."
            )
        return self

    def approximate_residual(self, sampled_residual):
        """Return residual POD coefficients from sampled residual entries."""
        return self.residual_gappy_operator @ np.asarray(sampled_residual)

    def approximate_jacobian_action(self, sampled_jacobian_action):
        """Map sampled Jacobian actions into residual-basis coordinates."""
        return self.jacobian_gappy_operator @ np.asarray(
            sampled_jacobian_action
        )

    def gauss_newton_step(
        self, sampled_residual, sampled_jacobian_action, *, rcond=None
    ):
        """Compute one GNAT Gauss--Newton update from sampled quantities.

        The residual and the Jacobian action share one gappy operator
        (``jacobian_gappy_operator`` is ``residual_gappy_operator``).
        ``rcond`` is passed to the least-squares solve.
        """
        return solve_gnat_step(
            sampled_residual,
            sampled_jacobian_action,
            self.residual_gappy_operator,
            rcond=rcond,
        )

    def _validate_dof_mapping(self):
        n_dofs = self.residual_snapshots.shape[1]
        if hasattr(self.sampling_space, "N"):
            n_full = int(self.sampling_space.N)
        elif hasattr(self.mesh, "p"):
            n_full = int(np.asarray(self.mesh.p).shape[1])
        else:
            raise TypeError(
                "GNAT training requires a scikit-fem Basis or mesh-like object."
            )
        if self.free_dofs is None:
            if n_dofs != n_full:
                raise ValueError(
                    "GNAT snapshot columns must match the supplied sampling "
                    "space DOFs; pass free_dofs when snapshots use a compact "
                    "unconstrained subset."
                )
            return
        if self.free_dofs.size != n_dofs:
            raise ValueError(
                "free_dofs must contain one global index per snapshot DOF."
            )
        if self.free_dofs.max() >= n_full:
            raise ValueError("free_dofs lies outside the supplied sampling space.")

    def _global_sample_indices(self, local_rows):
        if self.free_dofs is None:
            return local_rows.copy()
        return self.free_dofs[local_rows]

    def _element_mask(self, global_rows):
        if hasattr(self.sampling_space, "element_dofs"):
            element_dofs = np.asarray(
                self.sampling_space.element_dofs,
                dtype=np.intp,
            ).T
            n_full = int(self.sampling_space.N)
        elif hasattr(self.mesh, "t") and hasattr(self.mesh, "p"):
            element_dofs = np.asarray(self.mesh.t, dtype=np.intp).T
            n_full = int(self.mesh.p.shape[1])
            if self.free_dofs is None and self.residual_snapshots.shape[1] != n_full:
                raise ValueError(
                    "A mesh can map samples only for scalar vertex-based "
                    "spaces; pass the scikit-fem Basis for other spaces."
                )
        else:
            raise TypeError(
                "GNAT training requires a scikit-fem Basis or mesh-like object."
            )
        if global_rows.size and global_rows.max() >= n_full:
            raise ValueError(
                "A sampled global DOF lies outside the supplied sampling space."
            )
        return np.any(np.isin(element_dofs, global_rows), axis=1).astype(float)


def solve_gnat_step(
    sampled_residual,
    sampled_jacobian_action,
    residual_gappy_operator,
    *,
    rcond=None,
):
    """Solve the sampled least-squares problem for one GNAT update.

    The returned vector minimizes the projected sampled residual.
    """
    residual_operator = np.asarray(residual_gappy_operator)
    residual = residual_operator @ np.asarray(sampled_residual)
    jacobian = residual_operator @ np.asarray(sampled_jacobian_action)
    if residual.ndim != 1:
        raise ValueError("sampled_residual must describe one residual vector.")
    if jacobian.ndim != 2 or jacobian.shape[0] != residual.size:
        raise ValueError(
            "Approximated residual and Jacobian action must have matching rows."
        )
    step, _, _, _ = np.linalg.lstsq(jacobian, -residual, rcond=rcond)
    return step


def _snapshot_matrix(values, name, *, normalize):
    matrix = np.asarray(values, dtype=float)
    if matrix.ndim != 2 or matrix.size == 0:
        raise ValueError(f"{name} must be a non-empty two-dimensional array.")
    if not np.all(np.isfinite(matrix)):
        raise ValueError(f"{name} must contain only finite values.")
    if not normalize:
        return matrix
    norms = np.linalg.norm(matrix, axis=1)
    scale = float(norms.max(initial=0.0))
    threshold = (
        np.finfo(matrix.dtype).eps * max(matrix.shape) * scale
    )
    normalized = np.zeros_like(matrix)
    nonzero = norms > threshold
    normalized[nonzero] = matrix[nonzero] / norms[nonzero, None]
    return normalized


def _pod_basis(snapshots, tolerance, requested_modes):
    selected, basis, singular_values = svd_mode_selector(
        snapshots,
        tolerance,
        return_singular_values=True,
    )
    # Apply the matrix_rank tolerance to the POD spectrum already computed.
    rank_tolerance = (
        singular_values[0] * max(snapshots.shape) * np.finfo(singular_values.dtype).eps
    )
    rank = np.count_nonzero(singular_values > rank_tolerance)
    if rank == 0:
        raise ValueError(
            "GNAT snapshots have zero numerical rank; collect residuals at "
            "non-converged nonlinear iterations."
        )
    count = selected if requested_modes is None else requested_modes
    count = min(count, rank)
    return basis[:, :count], singular_values


def _gappy_sample_rows(basis, n_samples):
    """Select well-conditioned gappy-POD rows by pivoted QR and leverage."""
    _, _, pivots = qr(basis.T, pivoting=True, mode="economic")
    rank = basis.shape[1]
    selected = np.asarray(pivots[: min(rank, n_samples)], dtype=np.intp)
    if selected.size == n_samples:
        return selected

    remaining = np.setdiff1d(
        np.arange(basis.shape[0], dtype=np.intp),
        selected,
        assume_unique=True,
    )
    while selected.size < n_samples:
        sampled = basis[selected]
        gram_inverse = np.linalg.pinv(sampled.T @ sampled)
        candidates = basis[remaining]
        leverage = np.einsum(
            "ij,jk,ik->i",
            candidates,
            gram_inverse,
            candidates,
            optimize=True,
        )
        best = int(np.argmax(leverage))
        selected = np.append(selected, remaining[best])
        remaining = np.delete(remaining, best)
    return selected


def _require_full_column_rank(sampled_basis, name):
    if np.linalg.matrix_rank(sampled_basis) != sampled_basis.shape[1]:
        raise ValueError(
            f"Selected rows do not span the {name} basis; increase n_samples."
        )


def _tolerance(value, name):
    result = float(value)
    if not 0.0 <= result < 1.0:
        raise ValueError(f"{name} must lie in [0, 1).")
    return result


def _nonnegative_integer(value, name):
    if not isinstance(value, (int, np.integer)) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer.")
    return int(value)


def _optional_positive_integer(value, name):
    if value is None:
        return None
    if not isinstance(value, (int, np.integer)) or value <= 0:
        raise ValueError(f"{name} must be a positive integer when supplied.")
    return int(value)


def _index_vector(values, name):
    """Return a non-empty, unique vector of non-negative integer indices."""
    raw = np.asarray(values)
    if raw.size == 0:
        raise ValueError(f"{name} must not be empty.")
    if not np.issubdtype(raw.dtype, np.integer):
        raise ValueError(f"{name} must contain integer indices.")
    indices = raw.astype(np.intp, copy=False).ravel()
    if indices.min() < 0:
        raise ValueError(f"{name} must contain non-negative indices.")
    if np.unique(indices).size != indices.size:
        raise ValueError(f"{name} must not contain duplicate indices.")
    return indices


__all__ = ["GNAT", "collect_gnat_snapshots", "solve_gnat_step"]
