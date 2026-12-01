"""Reduced-basis utility package.

TL;DR
-----
This package groups helpers for choosing and managing reduced basis modes.

Notes
-----
The SVD selector utilities live in the svd module; POD variants
(weighted, randomized, incremental, hierarchical) live in the pod module.
"""

from .svd import (
    svd_mode_selector,
    svd_mode_selector_var,
    svd_tolerance_explorer,
)
from .pod import (
    IncrementalPOD,
    fem_inner_product,
    hierarchical_pod,
    incremental_pod,
    pod,
    randomized_pod,
    weighted_pod,
)

__all__ = [
    "IncrementalPOD",
    "fem_inner_product",
    "hierarchical_pod",
    "incremental_pod",
    "pod",
    "randomized_pod",
    "weighted_pod",
    "svd_mode_selector",
    "svd_mode_selector_var",
    "svd_tolerance_explorer",
]
