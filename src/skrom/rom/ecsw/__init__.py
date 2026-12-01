"""ECSW hyper-reduction package.

TL;DR
-----
This package groups Energy-Conserving Sampling and Weighting tools for sparse weighted assembly.

Notes
-----
It includes NNLS solvers, hyper-reduction training, and weighted form assemblers.
"""

from .bilinear_form_hyperrom_ecsw import BilinearFormHYPERROM_ecsw
from .hyperreduce import hyperreduce
from .linear_form_hyperrom_ecsw import LinearFormHYPERROM_ecsw

__all__ = [
    "BilinearFormHYPERROM_ecsw",
    "LinearFormHYPERROM_ecsw",
    "hyperreduce",
]
