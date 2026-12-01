"""DEIM and S-OPT sampling for nonlinear reduced-order models.

TL;DR
-----
Build a nonlinear POD basis, select sampled DOFs with DEIM or S-OPT, and
construct the reduced gappy-POD operator used during online assembly.
"""

from __future__ import annotations

import numpy as np

from skrom.utils.reduced_basis.svd import svd_mode_selector


class deim:
    """Train a DEIM/gappy-POD operator from nonlinear snapshots.

    Parameters
    ----------
    mesh : skfem Basis or mesh-like object
        Prefer a scikit-fem ``Basis``. Its ``element_dofs`` table maps sampled
        global DOFs to every element required for exact sampled assembly. A mesh
        is accepted only for scalar vertex-based spaces whose DOFs are nodes.
    F_nl : ndarray, shape (n_snapshots, n_dofs)
        Nonlinear-function or residual snapshots.
    V_sel : ndarray, shape (n_dofs, n_reduced_modes)
        Reduced test basis. For compact free-DOF data, pass ``free_dofs``.
    tol_f : float
        Relative POD reconstruction-error tolerance.
    extra_modes : int
        Additional nonlinear POD modes retained after tolerance selection.
    n_modes : int, optional
        Number of nonlinear POD modes to retain, in place of the ``tol_f``
        selection (``extra_modes`` is still added). ``None`` uses ``tol_f``.
    oversampling : int
        Sampling points in addition to the retained nonlinear POD modes.
    free_dofs : ndarray, optional
        Global DOF indices represented by the columns of ``F_nl`` and rows of
        ``V_sel`` when compact boundary-condition storage is used.
    verbose : bool
        Print the selected mode and sample counts.
    """

    def __init__(
        self,
        mesh,
        F_nl,
        V_sel,
        tol_f=1e-2,
        extra_modes=0,
        oversampling=0,
        free_dofs=None,
        verbose=False,
        n_modes=None,
    ):
        self.sampling_space = mesh
        self.mesh = getattr(mesh, "mesh", mesh)
        self.F_nl = np.asarray(F_nl, dtype=float)
        self.V = np.asarray(V_sel, dtype=float)
        self.tol_f = float(tol_f)
        self.extra_modes = _nonnegative_integer(extra_modes, "extra_modes")
        self.n_modes_requested = (
            None if n_modes is None else _nonnegative_integer(n_modes, "n_modes")
        )
        self.oversampling = _nonnegative_integer(
            oversampling,
            "oversampling",
        )
        self.free_dofs = (
            None
            if free_dofs is None
            else np.asarray(free_dofs, dtype=np.intp).ravel()
        )
        self.verbose = bool(verbose)
        self._validate_inputs()

    def _validate_inputs(self):
        if self.F_nl.ndim != 2 or self.F_nl.size == 0:
            raise ValueError(
                "F_nl must have shape (n_snapshots, n_dofs) and be non-empty."
            )
        if not np.all(np.isfinite(self.F_nl)):
            raise ValueError("F_nl must contain only finite values.")
        if self.V.ndim != 2 or self.V.shape[0] != self.F_nl.shape[1]:
            raise ValueError(
                "V_sel rows must match the number of F_nl snapshot DOFs."
            )
        if not np.all(np.isfinite(self.V)):
            raise ValueError("V_sel must contain only finite values.")
        if not 0.0 <= self.tol_f < 1.0:
            raise ValueError("tol_f must lie in [0, 1).")

        if self.free_dofs is not None:
            if self.free_dofs.size != self.F_nl.shape[1]:
                raise ValueError(
                    "free_dofs must contain one global index per snapshot DOF."
                )
            if self.free_dofs.size and self.free_dofs.min() < 0:
                raise ValueError("free_dofs must contain non-negative indices.")
            if np.unique(self.free_dofs).size != self.free_dofs.size:
                raise ValueError("free_dofs must not contain duplicate indices.")

    def select_elems(self, sopt=False, *, selection=None):
        """Select sampled DOFs and construct the reduced interpolation operator.

        ``selection`` may be ``"deim"`` or ``"sopt"``. The legacy
        ``sopt=True`` spelling remains supported.
        """
        strategy = _selection_name(selection, sopt)
        selected, nonlinear_basis, singular_values = svd_mode_selector(
            self.F_nl,
            self.tol_f,
            return_singular_values=True,
        )
        available_modes = nonlinear_basis.shape[1]
        if self.n_modes_requested:     # a fixed count replaces the tolerance (extra_modes still added)
            selected = self.n_modes_requested
        n_modes = min(selected + self.extra_modes, available_modes)
        if n_modes <= 0:
            raise ValueError("At least one nonlinear POD mode is required.")

        self.U_fs = nonlinear_basis[:, :n_modes]
        self.singular_values = singular_values
        self.n_f_sel = n_modes
        n_samples = n_modes + self.oversampling
        if n_samples > self.U_fs.shape[0]:
            raise ValueError(
                f"Requested {n_samples} samples for only "
                f"{self.U_fs.shape[0]} available DOFs."
            )

        if strategy == "sopt":
            sampled_basis, local_rows, _ = self.sopt_red(
                self.U_fs,
                n_modes,
                num_samples=n_samples,
            )
        else:
            sampled_basis, local_rows = self.deim_red(
                self.U_fs,
                n_modes,
                num_samples=n_samples,
            )

        local_rows = np.asarray(local_rows, dtype=np.intp)
        global_rows = self._global_sample_indices(local_rows)
        self.xi = self._element_mask(global_rows)
        self.sampled_rows = global_rows
        self.local_sampled_rows = local_rows
        self.selection = strategy
        self.sampled_basis = sampled_basis
        self.interpolation_condition = float(np.linalg.cond(sampled_basis))
        self.deim_mat = self.V.T @ self.U_fs @ np.linalg.pinv(sampled_basis)

        if self.verbose:
            print(
                f"Selected {n_modes} nonlinear modes and {n_samples} "
                f"{strategy.upper()} samples."
            )
        return self.deim_mat, global_rows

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
            n_full = int(self.mesh.p.shape[1])
            if self.free_dofs is None and self.F_nl.shape[1] != n_full:
                raise ValueError(
                    "A mesh can map DEIM samples only for scalar vertex-based "
                    "spaces. Pass the scikit-fem Basis for higher-order, vector, "
                    "mixed, or compact free-DOF spaces."
                )
            element_dofs = np.asarray(self.mesh.t, dtype=np.intp).T
        else:
            raise TypeError(
                "DEIM training requires a scikit-fem Basis or mesh-like object."
            )

        if global_rows.size and global_rows.max() >= n_full:
            raise ValueError(
                "A sampled global DOF lies outside the supplied sampling space."
            )
        return np.any(np.isin(element_dofs, global_rows), axis=1).astype(float)

    @staticmethod
    def deim_red(f_basis, num_f_basis_vectors_used, *, num_samples=None):
        """Select rows using original or oversampled greedy DEIM.

        When ``num_samples`` equals the number of modes, this is the original
        Chaturantabut-Sorensen recursion. Larger values follow the oversampled
        gappy-POD recursion described by Lauzon et al.
        """
        basis = _truncated_basis(f_basis, num_f_basis_vectors_used)
        n_dofs, n_modes = basis.shape
        n_samples = n_modes if num_samples is None else int(num_samples)
        if not n_modes <= n_samples <= n_dofs:
            raise ValueError(
                "num_samples must be between the retained mode count and DOF count."
            )

        sampled_rows = [int(np.argmax(np.abs(basis[:, 0])))]
        if n_samples == 1:
            return basis[sampled_rows, :], sampled_rows

        if n_modes == 1:
            order = np.argsort(-np.abs(basis[:, 0]), kind="stable")
            sampled_rows = order[:n_samples].astype(int).tolist()
            return basis[sampled_rows, :], sampled_rows

        samples_per_mode = int(np.ceil((n_samples - 1) / (n_modes - 1)))
        for mode in range(1, n_modes):
            for _ in range(samples_per_mode):
                previous = basis[:, :mode]
                sampled_previous = previous[sampled_rows, :]
                coefficients = np.linalg.pinv(sampled_previous) @ basis[
                    sampled_rows,
                    mode,
                ]
                residual = np.abs(
                    basis[:, mode] - previous @ coefficients
                )
                residual[sampled_rows] = -np.inf
                sampled_rows.append(int(np.argmax(residual)))
                if len(sampled_rows) == n_samples:
                    return basis[sampled_rows, :], sampled_rows

        return basis[sampled_rows, :], sampled_rows

    @staticmethod
    def sopt_red(
        f_basis,
        num_f_basis_vectors_used,
        *,
        num_samples=None,
    ):
        """Select rows by maximizing the S-OPT objective.

        The optimized scores below are algebraically equivalent to greedily
        maximizing ``S(Z.T @ Q)``. Returned sampled rows preserve the same order
        as ``Z_indices`` so the pseudoinverse and online samples remain aligned.
        """
        basis = _truncated_basis(f_basis, num_f_basis_vectors_used)
        Q, _ = np.linalg.qr(basis, mode="reduced")
        n_dofs, n_modes = Q.shape
        n_samples = n_modes if num_samples is None else int(num_samples)
        if not n_modes <= n_samples <= n_dofs:
            raise ValueError(
                "num_samples must be between the retained mode count and DOF count."
            )

        first = int(np.argmax(np.abs(Q[:, 0])))
        selected = [first]
        remaining = np.delete(np.arange(n_dofs, dtype=np.intp), first)

        for column in range(1, n_modes):
            chosen = np.asarray(selected, dtype=np.intp)
            A = Q[chosen, :column]
            gram_inverse = np.linalg.inv(A.T @ A)
            c = Q[chosen, column]
            g = gram_inverse @ (A.T @ c)
            column_norms = np.sum(A * A, axis=0)
            c_norm = float(c @ c)

            R = Q[remaining, :column]
            gamma = Q[remaining, column]
            B = R @ gram_inverse
            rtb = np.sum(R * B, axis=1)
            log_first = np.log(np.maximum(1.0 + rtb, 1e-300))
            log_first -= np.sum(
                np.log(np.maximum(column_norms[None, :] + R * R, 1e-300)),
                axis=1,
            )

            cta = c @ A
            scores = np.full(remaining.size, -np.inf)
            identity = np.eye(column)
            for candidate in range(remaining.size):
                denominator = 1.0 + rtb[candidate]
                total_norm = c_norm + gamma[candidate] ** 2
                if denominator <= 0.0 or total_norm <= 0.0:
                    continue
                projection = identity - np.outer(
                    B[candidate],
                    R[candidate],
                ) / denominator
                alpha = (
                    (cta + gamma[candidate] * R[candidate])
                    @ projection
                    @ (g + gamma[candidate] * B[candidate])
                )
                second = total_norm - alpha
                if second > 0.0:
                    scores[candidate] = (
                        log_first[candidate]
                        + np.log(second)
                        - np.log(total_norm)
                    )

            best_position = _best_score_position(
                scores,
                Q,
                selected,
                remaining,
                column + 1,
            )
            selected.append(int(remaining[best_position]))
            remaining = np.delete(remaining, best_position)

        if n_samples > n_modes:
            A = Q[selected, :]
            gram_inverse = np.linalg.pinv(A.T @ A)
            column_norms = np.sum(A * A, axis=0)

            for _ in range(n_samples - n_modes):
                R = Q[remaining, :]
                V = R @ gram_inverse
                leverage = np.sum(V * R, axis=1)
                scores = np.log(np.maximum(1.0 + leverage, 1e-300))
                scores -= np.sum(
                    np.log(
                        np.maximum(
                            column_norms[None, :] + R * R,
                            1e-300,
                        )
                    ),
                    axis=1,
                )
                best_position = _best_score_position(
                    scores,
                    Q,
                    selected,
                    remaining,
                    n_modes,
                )
                best_row = R[best_position]
                best_update = V[best_position]
                denominator = 1.0 + leverage[best_position]
                selected.append(int(remaining[best_position]))
                remaining = np.delete(remaining, best_position)
                gram_inverse -= np.outer(
                    best_update,
                    best_update,
                ) / denominator
                column_norms += best_row * best_row

        selected_mask = np.zeros(n_dofs, dtype=bool)
        selected_mask[selected] = True
        return basis[selected, :], selected, selected_mask


def _nonnegative_integer(value, name):
    if not isinstance(value, (int, np.integer)) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer.")
    return int(value)


def _selection_name(selection, legacy_sopt):
    if selection is None:
        return "sopt" if legacy_sopt else "deim"
    name = (
        str(selection)
        .strip()
        .lower()
        .replace("-", "")
        .replace("_", "")
        .replace(" ", "")
    )
    if name not in {"deim", "sopt"}:
        raise ValueError("selection must be 'deim' or 'sopt'.")
    if legacy_sopt and name != "sopt":
        raise ValueError("sopt=True conflicts with selection='deim'.")
    return name


def _truncated_basis(f_basis, requested_modes):
    basis = np.asarray(f_basis, dtype=float)
    if basis.ndim != 2 or basis.size == 0:
        raise ValueError("f_basis must be a non-empty two-dimensional array.")
    modes = min(int(requested_modes), basis.shape[1])
    if modes <= 0:
        raise ValueError("At least one basis vector is required.")
    return basis[:, :modes]


def _sopt_value(matrix):
    gram = matrix.T @ matrix
    sign, log_determinant = np.linalg.slogdet(gram)
    column_norms = np.linalg.norm(matrix, axis=0)
    if sign <= 0.0 or np.any(column_norms == 0.0):
        return -np.inf
    return (
        0.5 * log_determinant - np.sum(np.log(column_norms))
    ) / matrix.shape[1]


def _best_score_position(scores, Q, selected, remaining, column_count):
    if np.any(np.isfinite(scores)):
        return int(np.argmax(scores))
    exact_scores = np.array(
        [
            _sopt_value(Q[[*selected, int(candidate)], :column_count])
            for candidate in remaining
        ]
    )
    return int(np.argmax(exact_scores))


DEIM = deim

__all__ = ["DEIM", "deim"]
