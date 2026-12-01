"""Consistent Matplotlib colors used by the examples.

TL;DR
-----
Consistent Matplotlib colors used by the examples.
"""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from cycler import cycler

COLOR_PALETTE = (
    "#1f77b4",
    "#ff7f0e",
    "#ffbb78",
    "#2ca02c",
    "#98df8a",
    "#d62728",
    "#ff9896",
    "#9467bd",
    "#c5b0d5",
    "#8c564b",
    "#c49c94",
    "#e377c2",
    "#f7b6d2",
    "#7f7f7f",
    "#c7c7c7",
    "#bcbd22",
    "#dbdb8d",
    "#17becf",
    "#9edae5",
)

__all__ = [
    "COLOR_PALETTE",
    "apply_plot_style",
    "plot_style_path",
    "set_color_palette",
]


def plot_style_path() -> Path:
    """Return the bundled publication Matplotlib style."""
    style_path = Path(__file__).with_name("publication.mplstyle").resolve()
    if not style_path.is_file():
        raise RuntimeError(f"Matplotlib style file not found: {style_path}")
    return style_path


def apply_plot_style() -> Path:
    """Apply the bundled publication style and return its path."""
    style_path = plot_style_path()
    plt.style.use(style_path)
    mpl.rcParams["font.family"] = ["serif"]
    return style_path


def set_color_palette(colors=COLOR_PALETTE):
    """Apply a color cycle and return the colors as a tuple.
    
    TL;DR
    -----
    Apply a color cycle and return the colors as a tuple.
    """
    colors = tuple(colors)
    if not colors:
        raise ValueError("colors must contain at least one color.")
    mpl.rcParams["axes.prop_cycle"] = cycler(color=colors)
    return colors
