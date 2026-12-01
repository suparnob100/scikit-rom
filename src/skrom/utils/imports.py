"""Shared imports for scikit-rom modules.

TL;DR
-----
This module centralizes common numerical, finite element, plotting, sampling, and optional PETSc imports.

Notes
-----
It gives the rest of the package a broad convenience namespace while keeping optional dependency checks in one place.
"""

# Import standard Python libraries for system interaction and time handling
import os  # Operating system utilities
import sys  # System-specific parameters and functions
import time  # Time-related functions
import random  # Random number generation
from importlib import reload  # Dynamic module reloading

# Modify system path to include the directory of this script for local imports
# desired_path = os.path.join(os.path.dirname(__file__))  # Determine the directory of the current file
# sys.path.append(desired_path)  # Append the directory to the system path

import numpy as np  # Array operations and numerical computing
import sympy as sp  # Symbolic mathematics
from scipy import sparse  # Sparse matrix data structures
from scipy.sparse import linalg  # Sparse linear algebra
from itertools import product  # Cartesian product generator

from skfem import *  # Finite element assembly and solving
from scipy.linalg import lu_factor, lu_solve, norm  # Dense linear algebra routines

import matplotlib.pyplot as plt  # MATLAB-like plotting interface
from matplotlib.ticker import MaxNLocator  # Max number of ticks locator
from pyamg import smoothed_aggregation_solver  # Algebraic multigrid solver
from scipy.sparse import csc_matrix  # Compressed sparse column matrix format
from scipy.sparse.linalg import splu, spilu, LinearOperator, cg  # Sparse direct and iterative solvers

from scipy.stats.qmc import Sobol  # Sobol sequence sampler
from scipy.stats.qmc import LatinHypercube  # Latin Hypercube sampler
import importlib  # Import utilities
try:
    from pyDOE import lhs  # Latin Hypercube design of experiments
except ImportError:  # pragma: no cover - package import casing varies
    from pydoe import lhs
from pathlib import Path  # Filesystem path abstraction
from scipy.linalg import qr  # QR decomposition
from scipy.sparse import issparse, csr_matrix

def _petsc_is_available() -> bool:
    """Check whether the optional PETSc solver stack is available.
    
    TL;DR
    -----
    Check whether the optional PETSc solver stack is available.
    
    
    Notes
    -----
    This helper keeps optional PETSc imports from being required at module import time.
    """
    try:
        import petsc4py  # noqa: F401
        from petsc4py import PETSc  # noqa: F401
        return True
    except Exception:
        return False

PETSC_AVAILABLE = _petsc_is_available()
