"""Public visualization helpers.

TL;DR
-----
Public visualization helpers.
"""

from .color_palette import (
    COLOR_PALETTE,
    apply_plot_style,
    plot_style_path,
    set_color_palette,
)
from .generate_vtk import (
    generate_vtk,
    plot_scalar_field,
    plot_scalar_field_comparison,
    save_deim_vtk,
    save_gnat_vtk,
    save_ecsw_vtk,
    save_ecm_vtk,
    save_hyperreduction_vtk,
    save_refined_vector_scalar_solution,
    save_vtk_solution,
    save_vtk_time_series,
    save_vtk_time_series_point,
    save_vtu_point_vertexsample,
    save_vtu_time_series_point,
    save_vtu_time_series_point_vertexsample,
)
from .interactive import (
    animate_parameter_sweep,
    display_animation,
    plot_rom_snapshot,
    pod_mode_explorer,
    rom_explorer,
    rom_explorer_from_problem,
    save_animation,
)
from .plot_utils import (
    barcode_plot,
    plot_deim_weights,
    plot_ecsw_weights,
    plot_field_family,
    plot_parameter_samples,
    plot_singular_values,
    plot_weights,
)

__all__ = [
    "COLOR_PALETTE",
    "animate_parameter_sweep",
    "apply_plot_style",
    "barcode_plot",
    "display_animation",
    "generate_vtk",
    "plot_deim_weights",
    "plot_ecsw_weights",
    "plot_field_family",
    "plot_parameter_samples",
    "plot_rom_snapshot",
    "plot_scalar_field",
    "plot_scalar_field_comparison",
    "plot_singular_values",
    "plot_weights",
    "plot_style_path",
    "pod_mode_explorer",
    "rom_explorer",
    "rom_explorer_from_problem",
    "save_animation",
    "save_deim_vtk",
    "save_gnat_vtk",
    "save_ecsw_vtk",
    "save_ecm_vtk",
    "save_hyperreduction_vtk",
    "save_refined_vector_scalar_solution",
    "save_vtk_solution",
    "save_vtk_time_series",
    "save_vtk_time_series_point",
    "save_vtu_point_vertexsample",
    "save_vtu_time_series_point",
    "save_vtu_time_series_point_vertexsample",
    "set_color_palette",
]
