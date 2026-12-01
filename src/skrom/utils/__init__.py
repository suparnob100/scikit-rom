"""Utility package.

TL;DR
-----
This package collects shared data, dynamics, reduced-basis, import, and visualization helpers.

Notes
-----
Individual subpackages hold the concrete utilities used across FOM, ROM, and hyper-ROM workflows.
"""

from .newton import (
    NewtonLinearSystem,
    solve_fom_newton,
    solve_newton_continuation,
    solve_newton_linear_system,
    solve_rom_newton,
)
from .petsc import (
    PetscLinearSolver,
    csr_to_petsc_mat,
    make_ksp,
    petsc_available,
    petsc_solve,
    solve_petsc_system,
)

__all__ = [
    "NewtonLinearSystem",
    "PetscLinearSolver",
    "csr_to_petsc_mat",
    "make_ksp",
    "petsc_available",
    "petsc_solve",
    "solve_petsc_system",
    "solve_fom_newton",
    "solve_newton_continuation",
    "solve_newton_linear_system",
    "solve_rom_newton",
]
