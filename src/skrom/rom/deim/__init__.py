"""DEIM hyper-reduction package.

TL;DR
-----
This package groups DEIM-based tools for selecting interpolation points and assembling hyper-reduced forms.

Notes
-----
The implementation supports both bilinear and linear form hyper-reduction.
"""

from .bilinear_form_hyperrom_deim import BilinearFormHYPERROM_deim
from .deim import DEIM, deim
from .linear_form_hyperrom_deim import LinearFormHYPERROM_deim

__all__ = [
    "BilinearFormHYPERROM_deim",
    "DEIM",
    "LinearFormHYPERROM_deim",
    "deim",
]
