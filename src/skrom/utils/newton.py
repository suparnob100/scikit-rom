"""Public Newton solver API and shared iteration controls.

TL;DR
-----
Import Newton workflows from this module:

- ``solve_fom_newton`` for full-order finite-element systems
- ``solve_rom_newton`` for reduced and hyper-reduced systems
- ``solve_newton_continuation`` for prescribed load stepping

Notes
-----
The FOM and ROM entry points lazily load their implementation modules to avoid
pulling finite-element or ROM dependencies into lightweight utility imports.
Legacy names remain available in their original modules for compatibility.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from .petsc import petsc_available, solve_petsc_system


@dataclass(frozen=True)
class NewtonLinearSystem:
    """Linear correction system returned by a Newton continuation callback.

    ``matrix @ correction = rhs`` is solved on ``solution_indices`` when those
    indices are provided; the correction is then scattered into the full state.
    """

    matrix: Any
    rhs: Any
    solution_indices: Any = None


def _petsc_available() -> bool:
    return petsc_available()


def _solve_with_petsc(
    matrix,
    rhs: np.ndarray,
    *,
    method: str,
    pc_type: str,
    rtol: float,
    atol: float,
    maxit: int,
    petsc_options: dict | None,
) -> np.ndarray:
    """Solve one dense or sparse linear system with sequential PETSc.

    PETSc objects are created on ``COMM_SELF`` and guarded by a process-wide
    lock.  This keeps threaded parameter sweeps safe while finite-element
    assembly remains parallel.
    """

    return solve_petsc_system(
        matrix,
        rhs,
        method=method,
        pc_type=pc_type,
        rtol=rtol,
        atol=atol,
        maxit=maxit,
        petsc_options=petsc_options,
    )


def solve_newton_linear_system(
    matrix,
    rhs,
    *,
    linear_backend: str = "auto",
    linear_method: str = "gmres",
    linear_rtol: float = 1e-8,
    linear_atol: float = 0.0,
    linear_maxit: int = 2000,
    petsc_pc: str = "ilu",
    petsc_options: dict | None = None,
) -> np.ndarray:
    """Solve a Newton correction with PETSc and a SciPy fallback."""

    from scipy.sparse import issparse
    from scipy.sparse.linalg import cg, gmres, minres, spsolve

    shape = matrix.shape
    rhs = np.asarray(rhs, dtype=np.float64)
    if len(shape) != 2 or shape[0] != shape[1]:
        raise ValueError(f"Newton matrix must be square, got {shape}.")
    if rhs.shape != (shape[0],):
        raise ValueError(
            f"Newton right-hand side must have shape ({shape[0]},), "
            f"got {rhs.shape}."
        )

    backend = linear_backend.lower()
    if backend not in {"auto", "petsc", "scipy", "scipy_iter", "numpy"}:
        raise ValueError(
            'linear_backend must be "auto", "petsc", or "scipy".'
        )

    # Creating PETSc objects costs more than solving a small dense reduced
    # system directly.  Explicit ``petsc`` still always honors the request.
    if backend == "auto" and not issparse(matrix) and shape[0] <= 256:
        return np.linalg.solve(np.asarray(matrix, dtype=np.float64), rhs)

    if backend in {"auto", "petsc"} and _petsc_available():
        try:
            return _solve_with_petsc(
                matrix,
                rhs,
                method=linear_method,
                pc_type=petsc_pc,
                rtol=linear_rtol,
                atol=linear_atol,
                maxit=linear_maxit,
                petsc_options=petsc_options,
            )
        except RuntimeError:
            if backend == "petsc":
                raise
    elif backend == "petsc":
        raise RuntimeError("PETSc was requested but petsc4py is unavailable.")

    if backend == "scipy_iter":
        methods = {"cg": cg, "gmres": gmres, "minres": minres}
        try:
            solver = methods[linear_method.lower()]
        except KeyError as exc:
            raise ValueError(
                'linear_method must be "cg", "gmres", or "minres".'
            ) from exc
        kwargs = {"rtol": linear_rtol, "maxiter": linear_maxit}
        if solver is not minres:
            kwargs["atol"] = linear_atol
        solution, info = solver(matrix, rhs, **kwargs)
        if info != 0:
            raise RuntimeError(
                f"SciPy {linear_method} did not converge (info={info})."
            )
        return np.asarray(solution, dtype=np.float64)

    if issparse(matrix):
        return np.asarray(spsolve(matrix, rhs), dtype=np.float64)
    return np.linalg.solve(np.asarray(matrix, dtype=np.float64), rhs)


def validate_newton_options(
    *,
    tol: float,
    maxit: int,
    alpha: float = 1.0,
    damp_freq: int | None = None,
) -> None:
    """Validate common Newton iteration controls.
    
    TL;DR
    -----
    Validate common Newton iteration controls.
    """
    if not np.isfinite(tol) or tol <= 0.0:
        raise ValueError("tol must be a positive finite number.")
    if not isinstance(maxit, (int, np.integer)) or maxit <= 0:
        raise ValueError("maxit must be a positive integer.")
    if not np.isfinite(alpha) or alpha <= 0.0:
        raise ValueError("alpha must be a positive finite number.")
    if damp_freq is not None and (
        not isinstance(damp_freq, (int, np.integer)) or damp_freq < 0
    ):
        raise ValueError("damp_freq must be a non-negative integer or None.")


def handle_newton_nonconvergence(
    state: np.ndarray,
    *,
    solver_name: str,
    maxit: int,
    raise_on_nonconvergence: bool,
    verbose: bool,
) -> np.ndarray:
    """Raise or return the final iterate after a failed Newton solve.
    
    TL;DR
    -----
    Raise or return the final iterate after a failed Newton solve.
    """
    message = f"{solver_name} did not converge within {maxit} iterations."
    if raise_on_nonconvergence:
        raise RuntimeError(message)
    if verbose:
        print(f"[{solver_name}] {message}")
    return state


def solve_newton_continuation(
    step_fn: Callable,
    u0: np.ndarray,
    *args,
    nsteps: int,
    tol: float,
    maxit: int = 10,
    prepare_step_fn: Callable | None = None,
    merit_fn: Callable | None = None,
    backtrack_factor: float = 0.5,
    max_backtracks: int = 12,
    linear_backend: str = "auto",
    linear_method: str = "gmres",
    linear_rtol: float = 1e-8,
    linear_atol: float = 0.0,
    linear_maxit: int = 2000,
    petsc_pc: str = "ilu",
    petsc_options: dict | None = None,
    verbose: bool = False,
    raise_on_nonconvergence: bool = True,
    **kwargs,
) -> np.ndarray:
    """Run Newton corrections over a prescribed continuation path.
    
    TL;DR
    -----
    Advance through every load step and converge each Newton correction.
    
    ``step_fn(u, load_factor, *args, **kwargs)`` must return the full Newton
        correction for the current state and load factor.
    """
    validate_newton_options(tol=tol, maxit=maxit)
    if not isinstance(nsteps, (int, np.integer)) or nsteps <= 0:
        raise ValueError("nsteps must be a positive integer.")
    if not 0.0 < backtrack_factor < 1.0:
        raise ValueError("backtrack_factor must be between zero and one.")
    if not isinstance(max_backtracks, (int, np.integer)) or max_backtracks < 0:
        raise ValueError("max_backtracks must be a non-negative integer.")

    u = np.array(u0, dtype=np.float64, copy=True)
    if verbose:
        print(
            "[Newton continuation] "
            f"linear backend = {linear_backend.upper()}, "
            f"KSP = {linear_method}, PC = {petsc_pc}"
        )
    for step in range(nsteps):
        load_factor = (step + 1.0) / nsteps
        if prepare_step_fn is not None:
            prepared = prepare_step_fn(u, load_factor, *args, **kwargs)
            if prepared is not None:
                prepared = np.asarray(prepared, dtype=np.float64)
                if prepared.shape != u.shape:
                    raise ValueError(
                        "prepare_step_fn returned shape "
                        f"{prepared.shape}; expected {u.shape}."
                    )
                u = prepared.copy()

        for itr in range(maxit):
            correction = step_fn(u, load_factor, *args, **kwargs)
            if isinstance(correction, NewtonLinearSystem):
                solved = solve_newton_linear_system(
                    correction.matrix,
                    correction.rhs,
                    linear_backend=linear_backend,
                    linear_method=linear_method,
                    linear_rtol=linear_rtol,
                    linear_atol=linear_atol,
                    linear_maxit=linear_maxit,
                    petsc_pc=petsc_pc,
                    petsc_options=petsc_options,
                )
                if correction.solution_indices is None:
                    raw_delta = solved
                else:
                    indices = np.asarray(
                        correction.solution_indices,
                        dtype=np.intp,
                    ).ravel()
                    if solved.shape != (indices.size,):
                        raise ValueError(
                            "Solved correction has shape "
                            f"{solved.shape}; expected ({indices.size},)."
                        )
                    raw_delta = np.zeros_like(u)
                    raw_delta[indices] = solved
            else:
                raw_delta = np.asarray(correction, dtype=np.float64)
            if raw_delta.shape != u.shape:
                raise ValueError(
                    f"step_fn returned shape {raw_delta.shape}; expected {u.shape}."
                )
            if not np.all(np.isfinite(raw_delta)):
                raise RuntimeError(
                    f"Newton load step {step + 1}/{nsteps} produced "
                    "a non-finite correction."
                )

            scale = 1.0
            if merit_fn is not None:
                merit = float(merit_fn(u, load_factor, *args, **kwargs))
                accepted = False
                for _ in range(max_backtracks + 1):
                    trial = u + scale * raw_delta
                    trial_merit = float(
                        merit_fn(trial, load_factor, *args, **kwargs)
                    )
                    if np.isfinite(trial_merit) and (
                        not np.isfinite(merit) or trial_merit < merit
                    ):
                        accepted = True
                        break
                    scale *= backtrack_factor

                if not accepted:
                    if np.linalg.norm(raw_delta) < tol:
                        scale = 1.0
                    else:
                        raise RuntimeError(
                            f"Newton load step {step + 1}/{nsteps} line search "
                            f"failed after {max_backtracks} backtracks."
                        )

            # The full correction decides convergence: a step cut by the line search is small
            # even far from a solution.
            u += scale * raw_delta
            step_norm = float(np.linalg.norm(raw_delta))

            if verbose:
                print(
                    f"[Newton load {step + 1}/{nsteps}] "
                    f"iter {itr + 1:2d}, correction norm = {step_norm:.3e}, "
                    f"alpha = {scale:.3e}"
                )

            if step_norm < tol:
                break
        else:
            return handle_newton_nonconvergence(
                u,
                solver_name=f"Newton load step {step + 1}/{nsteps}",
                maxit=maxit,
                raise_on_nonconvergence=raise_on_nonconvergence,
                verbose=verbose,
            )

    return u


def solve_fom_newton(*args, **kwargs) -> np.ndarray:
    """Solve a full-order finite-element nonlinear system with Newton's method."""

    from skrom.fom.fem_utils import solve_fom_newton as implementation

    return implementation(*args, **kwargs)


def solve_rom_newton(*args, **kwargs) -> np.ndarray:
    """Solve a reduced or hyper-reduced nonlinear system with Newton's method."""

    from skrom.rom.rom_utils import solve_rom_newton as implementation

    return implementation(*args, **kwargs)


# Backward compatibility for code written before the public API was clarified.
newton_load_steps = solve_newton_continuation


__all__ = [
    "NewtonLinearSystem",
    "handle_newton_nonconvergence",
    "newton_load_steps",
    "solve_fom_newton",
    "solve_newton_continuation",
    "solve_newton_linear_system",
    "solve_rom_newton",
    "validate_newton_options",
]
