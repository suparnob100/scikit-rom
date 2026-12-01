"""Reduced-order modeling package.

TL;DR
-----
This package collects projection, error analysis, sampling, and hyper-reduction tools for ROM workflows.

Notes
-----
It exposes the core ROM, DEIM/S-OPT, GNAT, ECSW, and ECM implementations.
"""

from .ecm import (
    dense_ecm_weights,
    flat_to_element_gauss_weights,
    active_ecm_elements,
    BilinearFormHYPERROM_ecm,
    LinearFormHYPERROM_ecm,
    NonlinearFormHYPERROM_ecm,
)
from .hyperreduction import (
    HyperReductionData,
    HyperReductionMethod,
    collect_hyperreduction_snapshots,
    create_hyperreduced_bilinear_form,
    create_hyperreduced_linear_form,
    create_hyperreduced_nonlinear_form,
    normalize_hyperreduction_method,
    train_hyperreduction,
)
from .gnat import (
    GNAT,
    BilinearFormHYPERROM_gnat,
    LinearFormHYPERROM_gnat,
    collect_gnat_snapshots,
    solve_gnat_step,
)
from .nonlinear_form_rom import NonlinearFormROM

__all__ = [
    "HyperReductionData",
    "HyperReductionMethod",
    "collect_hyperreduction_snapshots",
    "create_hyperreduced_bilinear_form",
    "create_hyperreduced_linear_form",
    "create_hyperreduced_nonlinear_form",
    "normalize_hyperreduction_method",
    "train_hyperreduction",
    "GNAT",
    "BilinearFormHYPERROM_gnat",
    "LinearFormHYPERROM_gnat",
    "collect_gnat_snapshots",
    "solve_gnat_step",
    "dense_ecm_weights",
    "flat_to_element_gauss_weights",
    "active_ecm_elements",
    "BilinearFormHYPERROM_ecm",
    "LinearFormHYPERROM_ecm",
    "NonlinearFormHYPERROM_ecm",
    "NonlinearFormROM",
]
