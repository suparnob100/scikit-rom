"""Compatibility imports for VTU helpers.

TL;DR
-----
Compatibility imports for VTU helpers.

The implementations live in :mod:`skrom.utils.visualization.generate_vtk` so
VTK and VTU series share validation, orientation, and naming behavior.
"""

from .generate_vtk import (
    save_vtu_point_vertexsample,
    save_vtu_time_series_point,
    save_vtu_time_series_point_vertexsample,
)

__all__ = [
    "save_vtu_point_vertexsample",
    "save_vtu_time_series_point",
    "save_vtu_time_series_point_vertexsample",
]
