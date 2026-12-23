"""Optional PETSc linear-solver helpers.

TL;DR
-----
This module converts SciPy matrices to PETSc objects and solves linear systems.
"""

from __future__ import annotations

import threading
from contextlib import contextmanager

import numpy as np

try:  # pragma: no cover - availability depends on the local optional extra
    from petsc4py import PETSc
except Exception:  # pragma: no cover
    PETSc = None


_PETSC_SOLVE_LOCK = threading.RLock()


def petsc_available() -> bool:
    """Return whether ``petsc4py`` is importable in the current environment."""

    return PETSc is not None


def _require_petsc():
    """Return PETSc or raise a clear optional-dependency error."""
    if PETSc is None:
        raise ImportError("petsc4py is required for PETSc linear solver helpers.")
    return PETSc


@contextmanager
def petsc_options_scope(petsc_options=None):
    """Set PETSc options for the enclosed calls only.

    PETSc keeps its options in one database shared by every solver in the process. Options left there would also
    apply to later, unrelated solves, so the previous values are put back on exit, also after an error. Some
    preconditioners read their options only when they are set up, so keep the first solve inside the scope.
    """
    if not petsc_options:
        yield
        return
    options = _require_petsc().Options()
    with _PETSC_SOLVE_LOCK:
        before = {key: options.getString(key) if options.hasName(key) else None for key in petsc_options}
        try:
            for key, value in petsc_options.items():
                options.setValue(key, "" if value is None else str(value))
            yield
        finally:
            for key, value in before.items():
                if value is None:
                    options.delValue(key)
                else:
                    options.setValue(key, value)


def csr_to_petsc_mat(A_csr, comm=None):
    """Convert a SciPy CSR matrix to an assembled PETSc AIJ matrix."""

    petsc = _require_petsc()
    if comm is None:
        comm = petsc.COMM_SELF

    A_csr = A_csr.tocsr()
    indptr = A_csr.indptr.astype(petsc.IntType, copy=False)
    indices = A_csr.indices.astype(petsc.IntType, copy=False)
    data = A_csr.data.astype(np.float64, copy=False)

    matrix = petsc.Mat().createAIJ(size=A_csr.shape, csr=(indptr, indices, data), comm=comm)
    matrix.assemble()
    return matrix


def make_ksp(
    A_petsc,
    *,
    ksp_type: str = "gmres",
    pc_type: str = "ilu",
    rtol: float = 1e-8,
    atol: float = 0.0,
    max_it: int = 2000,
    petsc_options: dict | None = None,
):
    """Create and configure a PETSc KSP object for an assembled matrix."""

    petsc = _require_petsc()
    ksp = petsc.KSP().create(A_petsc.comm)
    ksp.setOperators(A_petsc)
    ksp.setType(ksp_type)
    ksp.getPC().setType(pc_type)
    ksp.setTolerances(rtol=rtol, atol=atol, max_it=max_it)
    with petsc_options_scope(petsc_options):
        ksp.setFromOptions()
        if petsc_options:
            ksp.setUp()     # nested solvers (multigrid levels, blocks) read their options here
    try:
        ksp.setReusePreconditioner(True)
    except Exception:
        pass
    return ksp


def petsc_solve(ksp, b_np):
    """Solve one right-hand side with a configured PETSc KSP object."""

    petsc = _require_petsc()
    b_np = np.ascontiguousarray(b_np, dtype=np.float64)
    x_np = np.zeros_like(b_np)

    b = petsc.Vec().createWithArray(b_np, comm=ksp.comm)
    x = petsc.Vec().createWithArray(x_np, comm=ksp.comm)

    try:
        with _PETSC_SOLVE_LOCK:
            ksp.solve(b, x)
            reason = ksp.getConvergedReason()
            if reason <= 0:
                raise RuntimeError(
                    "PETSc KSP did not converge "
                    f"(reason={reason}, iterations={ksp.getIterationNumber()})."
                )
            return x.getArray(readonly=True).copy()
    finally:
        b.destroy()
        x.destroy()


class PetscLinearSolver:
    """Reusable PETSc linear solver for a fixed CSR matrix."""

    def __init__(
        self,
        A_csr,
        *,
        ksp_type: str = "gmres",
        pc_type: str = "ilu",
        rtol: float = 1e-8,
        atol: float = 0.0,
        max_it: int = 2000,
        comm=None,
    ):
        """Build a reusable PETSc solver for a fixed matrix."""
        petsc = _require_petsc()
        if comm is None:
            comm = petsc.COMM_SELF

        with _PETSC_SOLVE_LOCK:
            self.A = csr_to_petsc_mat(A_csr, comm=comm)
            self.ksp = make_ksp(
                self.A,
                ksp_type=ksp_type,
                pc_type=pc_type,
                rtol=rtol,
                atol=atol,
                max_it=max_it,
            )

    def solve(self, rhs):
        """Solve one right-hand side with the stored KSP object."""
        return petsc_solve(self.ksp, rhs)

    def destroy(self):
        """Release PETSc objects owned by this solver."""
        for obj_name in ("ksp", "A"):
            obj = getattr(self, obj_name, None)
            if obj is not None:
                obj.destroy()
                setattr(self, obj_name, None)


def solve_petsc_system(
    matrix,
    rhs,
    *,
    method: str = "gmres",
    pc_type: str = "ilu",
    rtol: float = 1e-8,
    atol: float = 0.0,
    maxit: int = 2000,
    petsc_options: dict | None = None,
):
    """Solve one dense or sparse linear system with sequential PETSc."""

    petsc = _require_petsc()
    from scipy.sparse import issparse

    rhs = np.asarray(rhs, dtype=np.float64)
    petsc_matrix = ksp = None
    try:
        with _PETSC_SOLVE_LOCK:
            if issparse(matrix):
                petsc_matrix = csr_to_petsc_mat(matrix, comm=petsc.COMM_SELF)
            else:
                values = np.ascontiguousarray(matrix, dtype=np.float64)
                petsc_matrix = petsc.Mat().createDense(
                    size=values.shape,
                    array=values,
                    comm=petsc.COMM_SELF,
                )
                petsc_matrix.assemble()

            with petsc_options_scope(petsc_options):
                ksp = make_ksp(
                    petsc_matrix,
                    ksp_type=method,
                    pc_type=pc_type,
                    rtol=rtol,
                    atol=atol,
                    max_it=maxit,
                    petsc_options=petsc_options,
                )
                return petsc_solve(ksp, rhs)
    finally:
        for petsc_object in (ksp, petsc_matrix):
            if petsc_object is not None:
                petsc_object.destroy()


__all__ = [
    "PETSc",
    "PetscLinearSolver",
    "csr_to_petsc_mat",
    "make_ksp",
    "petsc_available",
    "petsc_options_scope",
    "petsc_solve",
    "solve_petsc_system",
]
