"""Execution-mode helpers for notebook workflows.

TL;DR
-----
Use ``configure_serial_execution`` before serial FOM, ROM, or hyper-ROM runs.
"""

from __future__ import annotations

import os


_SERIAL_LIMITER = None
_THREAD_VARIABLES = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


def configure_serial_execution() -> dict:
    """Limit numerical libraries to one thread and require one PETSc rank."""
    global _SERIAL_LIMITER

    for variable in _THREAD_VARIABLES:
        os.environ[variable] = "1"

    if _SERIAL_LIMITER is None:
        from threadpoolctl import threadpool_limits

        _SERIAL_LIMITER = threadpool_limits(limits=1)

    petsc_processes = 1
    try:
        from petsc4py import PETSc

        petsc_processes = PETSc.COMM_WORLD.getSize()
    except ImportError:
        pass

    if petsc_processes != 1:
        raise RuntimeError(
            "Serial execution requires one PETSc/MPI process; "
            f"found {petsc_processes}."
        )

    return {
        "petsc_processes": petsc_processes,
        "thread_limit": 1,
    }


__all__ = ["configure_serial_execution"]
