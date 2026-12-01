"""Curated imports for scikit-rom notebooks.

TL;DR
-----
Call ``skrom.notebook_setup.bootstrap_notebook`` during setup, then use
``from skrom.notebook import *`` for the stable, shared notebook API.

Notes
-----
This module intentionally defines a small ``__all__``.  It replaces the older
general-purpose wildcard imports without exposing unrelated SciPy, scikit-fem,
or standard-library names.
"""

import numpy as np

from .problem_classes import masterclass as master
from .problem_classes import masterclass_parallel
from .utils.execution import configure_serial_execution
from .rom import (
    NonlinearFormROM,
    collect_hyperreduction_snapshots,
    train_hyperreduction,
)
from .rom.linear_form_rom import LinearFormROM
from .rom.rom_error_est import (
    compute_rom_error_metrics_flat,
    generate_rom_error_report,
    plot_rom_error_diagnostics_flat,
)
from .rom.rom_error_est_t import (
    compute_rom_error_metrics_flat as compute_transient_rom_error_metrics,
    generate_rom_error_report as generate_transient_rom_error_report,
    plot_rom_param_diagnostics_t as plot_transient_rom_diagnostics,
)
from .rom.rom_utils import (
    compute_nonlinear_snapshots,
    load_rom_data,
    reconstruct_solution,
)
from .utils.reduced_basis.svd import (
    svd_mode_selector,
    svd_tolerance_explorer,
)
from .utils.visualization import (
    animate_parameter_sweep,
    apply_plot_style,
    display_animation,
    generate_vtk,
    plot_deim_weights,
    plot_ecsw_weights,
    plot_field_family,
    plot_parameter_samples,
    plot_rom_snapshot,
    plot_scalar_field,
    plot_scalar_field_comparison,
    plot_singular_values,
    pod_mode_explorer,
    rom_explorer,
    rom_explorer_from_problem,
    save_animation,
    save_deim_vtk,
    save_ecsw_vtk,
    save_ecm_vtk,
    save_hyperreduction_vtk,
    save_vtk_time_series,
    set_color_palette,
)

# Applying the bundled publication style here keeps every notebook consistent
# without repeating setup cells.  Notebook-specific palettes may override only
# the color cycle after this import.
PLOT_STYLE_PATH = apply_plot_style()

__all__ = [
    "LinearFormROM",
    "NonlinearFormROM",
    "PLOT_STYLE_PATH",
    "animate_parameter_sweep",
    "apply_plot_style",
    "collect_hyperreduction_snapshots",
    "compute_nonlinear_snapshots",
    "compute_rom_error_metrics_flat",
    "compute_transient_rom_error_metrics",
    "configure_serial_execution",
    "display_animation",
    "generate_rom_error_report",
    "generate_transient_rom_error_report",
    "generate_vtk",
    "load_rom_data",
    "master",
    "masterclass_parallel",
    "np",
    "plot_deim_weights",
    "plot_ecsw_weights",
    "plot_field_family",
    "plot_parameter_samples",
    "plot_rom_snapshot",
    "plot_rom_error_diagnostics_flat",
    "plot_scalar_field",
    "plot_scalar_field_comparison",
    "plot_singular_values",
    "plot_transient_rom_diagnostics",
    "reconstruct_solution",
    "pod_mode_explorer",
    "rom_explorer",
    "rom_explorer_from_problem",
    "save_animation",
    "save_deim_vtk",
    "save_ecsw_vtk",
    "save_ecm_vtk",
    "save_hyperreduction_vtk",
    "save_vtk_time_series",
    "set_color_palette",
    "svd_mode_selector",
    "svd_tolerance_explorer",
    "train_hyperreduction",
]
