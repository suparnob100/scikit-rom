"""ECM hyper-reduction package.

TL;DR
-----
This package exposes Empirical Cubature Method helpers and form assemblers.

Notes
-----
It connects dense ECM weights, active element lookup, and weighted bilinear or linear assembly classes.
"""

from .helpers import (
    dense_ecm_weights,
    flat_to_element_gauss_weights,
    active_ecm_elements,
)
from .bilinear_form_hyperrom_ecm import BilinearFormHYPERROM_ecm
from .linear_form_hyperrom_ecm import LinearFormHYPERROM_ecm
from .nonlinear_form_hyperrom_ecm import NonlinearFormHYPERROM_ecm


def __getattr__(name):
    """Load ECM training helpers only when requested."""
    if name in {"ECM", "ECM_from_skrom"}:
        from .train_ecm import ECM, ECM_from_skrom

        return {"ECM": ECM, "ECM_from_skrom": ECM_from_skrom}[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "dense_ecm_weights",
    "flat_to_element_gauss_weights",
    "active_ecm_elements",
    "BilinearFormHYPERROM_ecm",
    "LinearFormHYPERROM_ecm",
    "NonlinearFormHYPERROM_ecm",
    "ECM",
    "ECM_from_skrom",
]
