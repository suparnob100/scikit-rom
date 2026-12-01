"""Small, side-effect-free plotting helpers for ROM diagnostics.

TL;DR
-----
Small, side-effect-free plotting helpers for ROM diagnostics.
"""

from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import numpy as np

__all__ = [
    "barcode_plot",
    "plot_deim_weights",
    "plot_ecsw_weights",
    "plot_field_family",
    "plot_parameter_samples",
    "plot_singular_values",
    "plot_weights",
]


def _weights_1d(weights) -> np.ndarray:
    values = np.asarray(weights, dtype=float)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("weights must be a non-empty one-dimensional array.")
    if not np.all(np.isfinite(values)):
        raise ValueError("weights must contain only finite values.")
    return values


def _finish(fig, show: bool):
    fig.tight_layout()
    if show:
        plt.show()


def _cycle_colors(count: int) -> tuple[str, ...]:
    """Return colors from the active Matplotlib style cycle."""
    colors = mpl.rcParams["axes.prop_cycle"].by_key().get("color", ())
    if not colors:
        colors = ("C0",)
    return tuple(colors[index % len(colors)] for index in range(count))


def plot_weights(
    weights,
    *,
    ax=None,
    figsize=(12, 3),
    xlabel="Mesh elements",
    ylabel=None,
    nbins=6,
    marker_color=None,
    stem_color="#a6a6a6",
    show=False,
):
    """Plot a one-dimensional weight vector as a stem plot.
    
    TL;DR
    -----
    Plot a one-dimensional weight vector as a stem plot.
    """
    values = _weights_1d(weights)
    if marker_color is None:
        marker_color = _cycle_colors(1)[0]
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    markerline, stemlines, _ = ax.stem(
        np.arange(values.size),
        values,
        linefmt=marker_color,
        markerfmt="o",
        basefmt=" ",
    )
    markerline.set_color(marker_color)
    markerline.set_markersize(5)
    stemlines.set_color(stem_color)
    ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=nbins, integer=True))
    _finish(fig, show)
    return fig, ax


def plot_parameter_samples(
    training_params,
    testing_params,
    *,
    dimensions=(0, 1),
    xlabel=None,
    ylabel=None,
    labels=("Training", "Testing"),
    colors=None,
    marker_size=50,
    ax=None,
    figsize=(6.4, 4),
    show=False,
    validation_params=None,
    validation_label="Validation",
    validation_color=None,
):
    """Plot two sets of parameter samples using the same coordinate columns.

    Pass ``validation_params`` to draw a third (validation) set.
    
    TL;DR
    -----
    Plot two sets of parameter samples using the same coordinate columns.
    """
    training = np.asarray(training_params, dtype=float)
    testing = np.asarray(testing_params, dtype=float)
    dims = tuple(dimensions)
    if training.ndim != 2 or testing.ndim != 2:
        raise ValueError("training_params and testing_params must be 2D arrays.")
    if len(dims) != 2 or min(dims) < 0:
        raise ValueError("dimensions must contain two non-negative column indices.")
    if max(dims) >= training.shape[1] or max(dims) >= testing.shape[1]:
        raise ValueError("dimensions exceed the available parameter columns.")
    if colors is None:
        colors = _cycle_colors(2)
    if len(labels) != 2 or len(colors) != 2:
        raise ValueError("labels and colors must each contain two entries.")

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    ax.scatter(
        training[:, dims[0]],
        training[:, dims[1]],
        s=marker_size,
        color=colors[0],
        label=labels[0],
    )
    ax.scatter(
        testing[:, dims[0]],
        testing[:, dims[1]],
        s=marker_size,
        color=colors[1],
        label=labels[1],
    )
    if validation_params is not None:
        validation = np.asarray(validation_params, dtype=float)
        if validation.ndim != 2 or max(dims) >= validation.shape[1]:
            raise ValueError("validation_params must be 2D with the same columns.")
        ax.scatter(
            validation[:, dims[0]],
            validation[:, dims[1]],
            s=marker_size,
            color=validation_color or _cycle_colors(3)[2],
            marker="D",
            label=validation_label,
        )
    ax.set(
        xlabel=xlabel or f"parameter {dims[0]}",
        ylabel=ylabel or f"parameter {dims[1]}",
    )
    ax.legend()
    _finish(fig, show)
    return fig, ax


def plot_field_family(
    coordinates,
    fields,
    *,
    xlabel="x",
    ylabel="field",
    labels=None,
    ax=None,
    figsize=(5, 3.5),
    show=False,
    **plot_kwargs,
):
    """Plot one or more one-dimensional fields against shared coordinates.
    
    TL;DR
    -----
    Plot one or more one-dimensional fields against shared coordinates.
    """
    x = np.asarray(coordinates, dtype=float).reshape(-1)
    values = np.asarray(fields, dtype=float)
    if values.ndim == 1:
        values = values[np.newaxis, :]
    if values.ndim != 2 or values.shape[1] != x.size:
        raise ValueError(
            f"fields must have shape (n_fields, {x.size}), got {values.shape}."
        )
    if labels is not None and len(labels) != values.shape[0]:
        raise ValueError("labels must contain one entry per field.")
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    for index, field in enumerate(values):
        label = None if labels is None else labels[index]
        ax.plot(x, field, label=label, **plot_kwargs)
    ax.set(xlabel=xlabel, ylabel=ylabel)
    if labels is not None:
        ax.legend()
    _finish(fig, show)
    return fig, ax


def plot_singular_values(
    singular_values,
    *,
    ax=None,
    figsize=(5, 3.5),
    xlabel="Index",
    ylabel="Singular value",
    show=False,
    **plot_kwargs,
):
    """Plot singular-value decay on a logarithmic vertical axis.
    
    TL;DR
    -----
    Plot singular-value decay on a logarithmic vertical axis.
    """
    values = _weights_1d(singular_values)
    if np.any(values < 0):
        raise ValueError("singular_values must be non-negative.")
    plot_values = np.maximum(values, np.finfo(float).tiny)
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    defaults = {"marker": "o"}
    defaults.update(plot_kwargs)
    ax.semilogy(np.arange(1, values.size + 1), plot_values, **defaults)
    ax.set(xlabel=xlabel, ylabel=ylabel)
    _finish(fig, show)
    return fig, ax


def plot_ecsw_weights(weights, *, show=False, **kwargs):
    """Plot ECSW element weights.
    
    TL;DR
    -----
    Plot ECSW element weights.
    """
    kwargs.setdefault("ylabel", r"$\xi^*$")
    return plot_weights(weights, show=show, **kwargs)


def plot_deim_weights(
    weights,
    *,
    zoom_indices=(0, 1),
    zoom_loc="upper left",
    zoom_size=("25%", "40%"),
    zoom_title="Zoomed-in view",
    show=False,
    **kwargs,
):
    """Plot DEIM weights with an inset for two selected entries.
    
    TL;DR
    -----
    Plot DEIM weights with an inset for two selected entries.
    """
    values = _weights_1d(weights)
    indices = np.asarray(zoom_indices, dtype=int)
    if indices.shape != (2,) or np.any(indices < 0) or np.any(indices >= values.size):
        raise ValueError(
            f"zoom_indices must contain two valid indices for {values.size} weights."
        )

    fig, ax = plot_weights(values, show=False, **kwargs)
    inset = inset_axes(
        ax,
        width=zoom_size[0],
        height=zoom_size[1],
        loc=zoom_loc,
        borderpad=2,
    )
    zoom_values = values[indices]
    markerline, stemlines, _ = inset.stem(
        indices,
        zoom_values,
        linefmt="#a6a6a6",
        markerfmt="o",
        basefmt=" ",
    )
    markerline.set_color(_cycle_colors(1)[0])
    stemlines.set_color("#a6a6a6")
    inset.set_xticks(indices)
    inset.set_yticks([])
    inset.set_title(zoom_title, fontsize=10)

    low = min(0.0, float(zoom_values.min()))
    high = max(0.0, float(zoom_values.max()))
    padding = max(high - low, 1.0) * 0.1
    inset.set_ylim(low - padding, high + padding)
    inset.set_xlim(indices.min() - 1, indices.max() + 1)

    left = indices.min() - 0.5
    bottom = min(0.0, float(zoom_values.min()))
    height = max(float(np.ptp(np.r_[zoom_values, 0.0])), padding)
    ax.add_patch(
        Rectangle(
            (left, bottom),
            float(np.ptp(indices)) + 1.0,
            height,
            edgecolor="red",
            linestyle="--",
            linewidth=1.0,
            fill=False,
        )
    )
    _finish(fig, show)
    return fig, ax


def barcode_plot(
    training_params,
    testing_params,
    *,
    x_min=None,
    x_max=None,
    dim=0,
    sort=True,
    clip_to_range=True,
    mode="stack",
    test_offset=1,
    bar_size=18,
    bar_width=2.5,
    figsize=(9, 2),
    ax=None,
    show=False,
):
    """Plot training and testing parameter locations as compact vertical marks.
    
    TL;DR
    -----
    Plot training and testing parameter locations as compact vertical marks.
    """

    def parameter_values(parameters):
        values = np.asarray(parameters, dtype=float)
        if values.ndim == 1:
            return values
        if values.ndim == 2 and 0 <= dim < values.shape[1]:
            return values[:, dim]
        raise ValueError(
            f"Expected 1D parameters or a valid column in a 2D array, got {values.shape}."
        )

    train = parameter_values(training_params)
    test = parameter_values(testing_params)
    if not np.all(np.isfinite(np.r_[train, test])):
        raise ValueError("parameter arrays must contain only finite values.")
    if sort:
        train = np.sort(train)
        test = np.sort(test)

    combined = np.r_[train, test]
    if combined.size == 0 and (x_min is None or x_max is None):
        raise ValueError("x_min and x_max are required when both inputs are empty.")
    lower = float(np.min(combined)) if x_min is None else float(x_min)
    upper = float(np.max(combined)) if x_max is None else float(x_max)
    if lower > upper:
        raise ValueError("x_min must be less than or equal to x_max.")
    if lower == upper:
        padding = max(abs(lower), 1.0) * 0.01
        lower -= padding
        upper += padding

    if clip_to_range:
        train = train[(train >= lower) & (train <= upper)]
        test = test[(test >= lower) & (test <= upper)]

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    if mode == "stack":
        train_y, test_y = 0.0, 1.0
    elif mode == "overlap":
        train_y, test_y = 0.0, float(test_offset)
    else:
        raise ValueError("mode must be 'stack' or 'overlap'.")

    ax.plot(
        train,
        np.full(train.shape, train_y),
        linestyle="None",
        marker="|",
        markersize=bar_size,
        markeredgewidth=bar_width,
    )
    ax.plot(
        test,
        np.full(test.shape, test_y),
        linestyle="None",
        marker="|",
        markersize=bar_size,
        markeredgewidth=bar_width,
    )
    ax.set(
        xlim=(lower, upper),
        yticks=[train_y, test_y],
        yticklabels=["train", "test"],
        xlabel="parameter value",
    )
    padding = 0.6
    ax.set_ylim(min(train_y, test_y) - padding, max(train_y, test_y) + padding)
    ax.grid(True, axis="x", linestyle=":", linewidth=0.8)
    _finish(fig, show)
    return fig, ax
