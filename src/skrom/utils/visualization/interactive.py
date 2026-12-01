"""Interactive and animated visualization for cached ROM results.

TL;DR
-----
Compare cached FOM, ROM, and hyper-ROM fields in a responsive Plotly viewer,
animate parameter sweeps, and inspect POD modes without invoking a solver.
"""

from __future__ import annotations

from collections.abc import Mapping
from html import escape
from itertools import combinations
from pathlib import Path
import re
import warnings

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.collections import LineCollection
from matplotlib.tri import Triangulation
import numpy as np


_REFERENCE_NAMES = ("FOM", "HF", "FULL", "REFERENCE")
_COLORS = (
    "#0072B2",
    "#D55E00",
    "#009E73",
    "#CC79A7",
    "#E69F00",
    "#56B4E9",
)
_REFERENCE_COLOR = "#202124"
_MESH_COLOR = "#C7CCD4"
_ERROR_COLOR = "#B2182B"
_FONT_FAMILY = (
    "Lora, Latin Modern Roman, Latin Modern, STIXGeneral, "
    "Times New Roman, serif"
)


def _json_values(values):
    """Return plain Python values safe for Plotly widget synchronization."""
    return np.asarray(values).tolist()


def _log_error_values(reference, approximation):
    """Keep round-off-level errors legible on a logarithmic axis."""
    reference = np.asarray(reference, dtype=float)
    approximation = np.asarray(approximation, dtype=float)
    scale = max(
        1.0,
        float(np.max(np.abs(reference))),
        float(np.max(np.abs(approximation))),
    )
    floor = np.finfo(float).eps * scale
    return np.maximum(np.abs(approximation - reference), floor)


def _model_fields(fields) -> dict[str, np.ndarray]:
    if isinstance(fields, Mapping):
        models = {
            str(name): np.asarray(values, dtype=float)
            for name, values in fields.items()
        }
    else:
        models = {"Field": np.asarray(fields, dtype=float)}
    if not models:
        raise ValueError("fields must contain at least one model.")
    if any(values.ndim < 2 for values in models.values()):
        raise ValueError(
            "Each field array must have a leading sample axis and at least "
            "one field axis."
        )
    sample_counts = {values.shape[0] for values in models.values()}
    if len(sample_counts) != 1:
        raise ValueError("All field arrays must contain the same sample count.")
    if not all(np.all(np.isfinite(values)) for values in models.values()):
        raise ValueError("fields must contain only finite values.")
    return models


def _parameter_array(parameters, sample_count: int) -> np.ndarray:
    values = np.asarray(parameters, dtype=float)
    if values.ndim == 1:
        values = values[:, np.newaxis]
    if values.ndim != 2 or values.shape[0] != sample_count:
        raise ValueError(
            "parameters must have shape (n_samples, n_parameters); "
            f"expected {sample_count} samples, got {values.shape}."
        )
    if not np.all(np.isfinite(values)):
        raise ValueError("parameters must contain only finite values.")
    return values


def _parameter_labels(labels, parameter_count: int) -> tuple[str, ...]:
    if labels is None:
        return tuple(
            rf"$\mu_{index + 1}$" for index in range(parameter_count)
        )
    result = tuple(str(label) for label in labels)
    if len(result) != parameter_count:
        raise ValueError(
            "parameter_labels must contain one label per parameter."
        )
    return result


def _widget_parameter_label(label: str, index: int) -> str:
    """Convert simple LaTeX notation to widget-safe Unicode text."""
    greek = {
        r"\alpha": "α",
        r"\beta": "β",
        r"\gamma": "γ",
        r"\delta": "δ",
        r"\epsilon": "ε",
        r"\eta": "η",
        r"\theta": "θ",
        r"\kappa": "κ",
        r"\lambda": "λ",
        r"\mu": "μ",
        r"\nu": "ν",
        r"\rho": "ρ",
        r"\sigma": "σ",
        r"\tau": "τ",
        r"\phi": "φ",
        r"\omega": "ω",
        r"\Gamma": "Γ",
        r"\Delta": "Δ",
        r"\Lambda": "Λ",
        r"\Sigma": "Σ",
        r"\Phi": "Φ",
        r"\Omega": "Ω",
    }
    subscript = str.maketrans("0123456789+-=()", "₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎")
    superscript = str.maketrans("0123456789+-=()", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾")
    result = str(label).replace("$", "")
    for command, symbol in greek.items():
        result = result.replace(command, symbol)
    result = re.sub(
        r"_\{([^{}]+)\}|_([A-Za-z0-9+\-=()])",
        lambda match: (match.group(1) or match.group(2)).translate(subscript),
        result,
    )
    result = re.sub(
        r"\^\{([^{}]+)\}|\^([A-Za-z0-9+\-=()])",
        lambda match: (match.group(1) or match.group(2)).translate(superscript),
        result,
    )
    result = re.sub(r"\\(?:mathrm|text|operatorname)\{([^{}]+)\}", r"\1", result)
    result = result.replace(r"\,", " ").replace(r"\ ", " ")
    result = result.replace("{", "").replace("}", "")
    return re.sub(r"\s+", " ", result).strip()


def _varying_parameter_indices(parameters: np.ndarray) -> np.ndarray:
    """Return the parameter columns that vary across cached samples."""
    if parameters.shape[0] < 2:
        return np.arange(parameters.shape[1], dtype=int)
    indices = np.flatnonzero(
        np.any(
            ~np.isclose(
                parameters,
                parameters[0],
                rtol=1.0e-10,
                atol=1.0e-12,
            ),
            axis=0,
        )
    )
    return (
        indices
        if indices.size
        else np.arange(parameters.shape[1], dtype=int)
    )


def _sample_order(parameters: np.ndarray, parameter_index: int) -> np.ndarray:
    if not 0 <= parameter_index < parameters.shape[1]:
        raise ValueError(
            f"parameter_index must be in [0, {parameters.shape[1] - 1}]."
        )
    return np.argsort(parameters[:, parameter_index], kind="stable")


def _time_count(models: Mapping[str, np.ndarray], time_values) -> int | None:
    if time_values is None:
        return None
    counts = {values.shape[1] for values in models.values()}
    if len(counts) != 1:
        raise ValueError(
            "Transient field arrays must share the same time-axis length."
        )
    count = counts.pop()
    times = np.asarray(time_values, dtype=float).reshape(-1)
    if times.size != count:
        raise ValueError(
            f"time_values contains {times.size} entries; expected {count}."
        )
    return count


def _field_at(
    values: np.ndarray,
    sample_index: int,
    time_index: int | None,
) -> np.ndarray:
    field = values[sample_index]
    if time_index is not None:
        field = field[time_index]
    return np.asarray(field, dtype=float).reshape(-1)


def _basis_dimension(basis) -> int | None:
    if basis is None:
        return None
    return int(np.asarray(basis.mesh.p).shape[0])


def _is_vector_basis(basis) -> bool:
    if basis is None or not hasattr(basis, "nodal_dofs"):
        return False
    nodal_dofs = np.asarray(basis.nodal_dofs)
    return nodal_dofs.ndim == 2 and nodal_dofs.shape[0] > 1


def _render_kind(kind: str, field: np.ndarray, basis, coordinates) -> str:
    normalized = str(kind).strip().lower()
    if normalized not in {"auto", "line", "scalar", "displacement"}:
        raise ValueError(
            'kind must be "auto", "line", "scalar", or "displacement".'
        )
    if normalized != "auto":
        return normalized
    if coordinates is not None:
        return "line"
    if basis is not None and _is_vector_basis(basis):
        return "displacement"
    if basis is not None and field.size == basis.N:
        if _basis_dimension(basis) == 1:
            return "line"
        return "scalar"
    return "line"


def _reference_and_approximations(models):
    names = list(models)
    reference = next(
        (
            name
            for candidate in _REFERENCE_NAMES
            for name in names
            if name.upper() == candidate
        ),
        names[0],
    )
    approximations = [name for name in names if name != reference]
    return reference, approximations


def _line_data(field: np.ndarray, basis, coordinates):
    if coordinates is not None:
        x = np.asarray(coordinates, dtype=float).reshape(-1)
        values = field
    elif basis is not None:
        x = np.asarray(basis.mesh.p[0], dtype=float).reshape(-1)
        nodal_dofs = np.asarray(basis.nodal_dofs)
        if (
            field.size == basis.N
            and nodal_dofs.ndim == 2
            and nodal_dofs.shape[0] == 1
        ):
            values = field[nodal_dofs[0]]
        else:
            values = field
    else:
        x = np.arange(field.size, dtype=float)
        values = field
    if x.size != values.size:
        raise ValueError(
            f"coordinates contains {x.size} points but the field has "
            f"{values.size} values."
        )
    order = np.argsort(x, kind="stable")
    if order.size > 5000:
        order = order[np.linspace(0, order.size - 1, 5000, dtype=np.intp)]
    return x[order], np.asarray(values)[order]


def _nodal_scalar(field, basis):
    values = np.asarray(field, dtype=float).reshape(-1)
    nodal_dofs = np.asarray(basis.nodal_dofs)
    node_count = np.asarray(basis.mesh.p).shape[1]
    if values.size == node_count:
        return values
    if (
        values.size == basis.N
        and nodal_dofs.ndim == 2
        and nodal_dofs.shape[0] == 1
    ):
        return values[nodal_dofs[0]]
    raise ValueError(
        f"Scalar field has {values.size} values; expected {node_count} "
        f"nodal values or {basis.N} basis values."
    )


def _nodal_displacement(field, basis):
    values = np.asarray(field, dtype=float).reshape(-1)
    nodal_dofs = np.asarray(basis.nodal_dofs)
    dimension = _basis_dimension(basis)
    if values.size != basis.N:
        raise ValueError(
            f"Displacement field has {values.size} values; expected {basis.N}."
        )
    if nodal_dofs.shape[0] < dimension:
        raise ValueError(
            "The vector basis does not provide one nodal component per "
            "mesh dimension."
        )
    return values[nodal_dofs[:dimension]]


def _triangles(mesh):
    connectivity = np.asarray(mesh.t, dtype=np.intp)
    if connectivity.shape[0] == 3:
        return connectivity.T
    if connectivity.shape[0] == 4 and np.asarray(mesh.p).shape[0] == 2:
        first = connectivity[[0, 1, 2]].T
        second = connectivity[[0, 2, 3]].T
        return np.vstack((first, second))
    raise ValueError("Scalar plotting currently requires a 2D triangle mesh.")


def _mesh_edges(mesh):
    points = np.asarray(mesh.p)
    dimension = points.shape[0]
    if dimension == 1:
        connectivity = np.asarray(mesh.t, dtype=np.intp)
        edges = connectivity[:2].T
    elif (
        dimension == 3
        and hasattr(mesh, "edges")
        and hasattr(mesh, "boundary_edges")
    ):
        boundary_edge_indices = np.asarray(
            mesh.boundary_edges(), dtype=np.intp
        )
        edges = np.asarray(mesh.edges, dtype=np.intp)[
            :, boundary_edge_indices
        ].T
    elif dimension == 2 and hasattr(mesh, "facets"):
        edges = np.asarray(mesh.facets, dtype=np.intp).T
    elif dimension == 3 and hasattr(mesh, "facets"):
        facets = np.asarray(mesh.facets, dtype=np.intp)
        if hasattr(mesh, "boundary_facets"):
            facets = facets[:, np.asarray(mesh.boundary_facets())]
        collected = set()
        for face in facets.T:
            for left, right in combinations(np.asarray(face).tolist(), 2):
                collected.add(tuple(sorted((int(left), int(right)))))
        edges = np.asarray(sorted(collected), dtype=np.intp)
    else:
        connectivity = np.asarray(mesh.t, dtype=np.intp)
        collected = {
            tuple(sorted((int(left), int(right))))
            for element in connectivity.T
            for left, right in combinations(element.tolist(), 2)
        }
        edges = np.asarray(sorted(collected), dtype=np.intp)
    if edges.ndim != 2 or edges.shape[1] != 2:
        raise ValueError("Could not extract mesh edges for visualization.")
    return edges


def _line_segments(points, edges):
    return np.asarray(points).T[np.asarray(edges, dtype=np.intp)]


def _plotly_wire_coordinates(points, edges):
    points = np.asarray(points, dtype=float)
    edge_points = points[:, np.asarray(edges, dtype=np.intp)]
    result = []
    for dimension in range(points.shape[0]):
        coordinate = []
        for start, end in edge_points[dimension]:
            coordinate.extend((float(start), float(end), None))
        result.append(coordinate)
    return result


def _global_scalar_limits(models, basis):
    minimum = np.inf
    maximum = -np.inf
    for values in models.values():
        flattened = np.asarray(values, dtype=float).reshape(-1, values.shape[-1])
        for field in flattened:
            nodal = _nodal_scalar(field, basis)
            minimum = min(minimum, float(nodal.min()))
            maximum = max(maximum, float(nodal.max()))
    if minimum == maximum:
        padding = max(abs(minimum), 1.0) * 1e-9
        minimum -= padding
        maximum += padding
    return minimum, maximum


def _metric_value(metrics, model, sample_index):
    if metrics is None or model not in metrics:
        return None
    values = np.asarray(metrics[model], dtype=float).reshape(-1)
    if not 0 <= sample_index < values.size:
        return None
    return float(values[sample_index])


def _parameter_text(parameters, labels, sample_index, time_values, time_index):
    entries = [
        f"{label} = {value:.5g}"
        for label, value in zip(labels, parameters[sample_index])
    ]
    if time_values is not None:
        entries.append(
            f"time = {np.asarray(time_values).reshape(-1)[time_index]:.5g}"
        )
    return "   |   ".join(entries)


def _model_title(model, relative_errors, speedups, sample_index):
    details = []
    error = _metric_value(relative_errors, model, sample_index)
    speedup = _metric_value(speedups, model, sample_index)
    if error is not None:
        details.append(f"error {error:.3g}%")
    if speedup is not None:
        details.append(f"speed-up {speedup:.3g}x")
    return model if not details else f"{model} ({', '.join(details)})"


def _figure_size(kind, model_count, dimension):
    if kind == "line":
        return (8.5, 5.2)
    if kind == "scalar":
        return (4.2 * model_count, 6.0 if model_count > 1 else 4.5)
    if dimension == 3:
        return (10.5, 6.3)
    return (9.0, 4.8)


def _plot_line_comparison(
    fig,
    models,
    reference,
    approximations,
    basis,
    coordinates,
    sample_index,
    time_index,
    relative_errors,
    speedups,
):
    if approximations:
        grid = fig.add_gridspec(2, 1, height_ratios=(3.2, 1), hspace=0.08)
        ax = fig.add_subplot(grid[0])
        error_ax = fig.add_subplot(grid[1], sharex=ax)
        ax.tick_params(labelbottom=False)
    else:
        ax = fig.add_subplot(1, 1, 1)
        error_ax = None

    reference_field = _field_at(
        models[reference], sample_index, time_index
    )
    x, reference_values = _line_data(reference_field, basis, coordinates)
    ax.plot(
        x,
        reference_values,
        color=_REFERENCE_COLOR,
        linewidth=2.4,
        label=reference,
        zorder=5,
    )
    for index, name in enumerate(approximations):
        field = _field_at(models[name], sample_index, time_index)
        model_x, values = _line_data(field, basis, coordinates)
        color = _COLORS[index % len(_COLORS)]
        ax.plot(
            model_x,
            values,
            color=color,
            linewidth=1.8,
            linestyle="--",
            label=_model_title(
                name, relative_errors, speedups, sample_index
            ),
        )
        if error_ax is not None:
            error_ax.semilogy(
                model_x,
                _log_error_values(reference_values, values),
                color=color,
                linewidth=1.5,
                label=name,
            )
    ax.set_ylabel("solution")
    ax.legend(loc="best", frameon=True)
    ax.grid(True, alpha=0.25)
    if error_ax is not None:
        error_ax.set(xlabel="x", ylabel=r"$|e|$")
        error_ax.grid(True, alpha=0.25)
    else:
        ax.set_xlabel("x")
    return np.asarray([axis for axis in (ax, error_ax) if axis is not None])


def _plot_scalar_comparison(
    fig,
    models,
    reference,
    approximations,
    basis,
    sample_index,
    time_index,
    color_limits,
    relative_errors,
    speedups,
):
    names = [reference, *approximations]
    columns = len(names)
    rows = 2 if approximations else 1
    axes = np.empty((rows, columns), dtype=object)
    points = np.asarray(basis.mesh.p)
    triangulation = Triangulation(
        points[0], points[1], triangles=_triangles(basis.mesh)
    )
    reference_field = _nodal_scalar(
        _field_at(models[reference], sample_index, time_index), basis
    )
    top_mappable = None
    errors = []
    for column, name in enumerate(names):
        ax = fig.add_subplot(rows, columns, column + 1)
        axes[0, column] = ax
        field = _nodal_scalar(
            _field_at(models[name], sample_index, time_index), basis
        )
        top_mappable = ax.tripcolor(
            triangulation,
            field,
            shading="gouraud",
            cmap="viridis",
            vmin=color_limits[0],
            vmax=color_limits[1],
        )
        ax.set_title(
            name
            if name == reference
            else _model_title(
                name, relative_errors, speedups, sample_index
            )
        )
        ax.set_aspect("equal")
        ax.set(xlabel="x", ylabel="y")
        if name != reference:
            errors.append(_log_error_values(reference_field, field))

    fig.colorbar(
        top_mappable,
        ax=axes[0].tolist(),
        shrink=0.82,
        pad=0.02,
        label="solution",
    )
    if approximations:
        log_errors = [np.log10(error) for error in errors]
        minimum_error = min(float(error.min()) for error in log_errors)
        maximum_error = max(float(error.max()) for error in log_errors)
        if np.isclose(minimum_error, maximum_error):
            minimum_error -= 0.5
            maximum_error += 0.5
        axes[1, 0] = fig.add_subplot(rows, columns, columns + 1)
        axes[1, 0].axis("off")
        error_mappable = None
        for column, (name, log_error) in enumerate(
            zip(approximations, log_errors), start=1
        ):
            ax = fig.add_subplot(rows, columns, columns + column + 1)
            axes[1, column] = ax
            error_mappable = ax.tripcolor(
                triangulation,
                log_error,
                shading="gouraud",
                cmap="magma",
                vmin=minimum_error,
                vmax=maximum_error,
            )
            ax.set_title(f"log10(|{name} - {reference}|)")
            ax.set_aspect("equal")
            ax.set(xlabel="x", ylabel="y")
        fig.colorbar(
            error_mappable,
            ax=axes[1, 1:].tolist(),
            shrink=0.82,
            pad=0.02,
            label="log10(absolute error)",
        )
    return axes.reshape(-1)


def _plot_displacement_comparison(
    fig,
    models,
    reference,
    approximations,
    basis,
    sample_index,
    time_index,
    deformation_scale,
    relative_errors,
    speedups,
):
    points = np.asarray(basis.mesh.p)
    edges = _mesh_edges(basis.mesh)
    dimension = points.shape[0]
    projection = "3d" if dimension == 3 else None
    ax = fig.add_subplot(1, 1, 1, projection=projection)

    segments = _line_segments(points, edges)
    if dimension == 2:
        ax.add_collection(
            LineCollection(
                segments,
                colors=_MESH_COLOR,
                linewidths=0.7,
                label="undeformed",
            )
        )
    else:
        wire = _plotly_wire_coordinates(points, edges)
        ax.plot(
            wire[0],
            wire[1],
            wire[2],
            color=_MESH_COLOR,
            linewidth=0.5,
            alpha=0.65,
        )

    names = [reference, *approximations]
    for index, name in enumerate(names):
        displacement = _nodal_displacement(
            _field_at(models[name], sample_index, time_index), basis
        )
        deformed = points + float(deformation_scale) * displacement
        color = (
            _REFERENCE_COLOR
            if name == reference
            else _COLORS[(index - 1) % len(_COLORS)]
        )
        linewidth = 1.6 if name == reference else 1.1
        label = (
            name
            if name == reference
            else _model_title(
                name, relative_errors, speedups, sample_index
            )
        )
        if dimension == 2:
            ax.add_collection(
                LineCollection(
                    _line_segments(deformed, edges),
                    colors=color,
                    linewidths=linewidth,
                    label=label,
                )
            )
        else:
            wire = _plotly_wire_coordinates(deformed, edges)
            ax.plot(
                wire[0],
                wire[1],
                wire[2],
                color=color,
                linewidth=linewidth,
                label=label,
            )
    combined = [points]
    for name in names:
        displacement = _nodal_displacement(
            _field_at(models[name], sample_index, time_index), basis
        )
        combined.append(points + float(deformation_scale) * displacement)
    combined_points = np.hstack(combined)
    padding = 0.04 * np.maximum(np.ptp(combined_points, axis=1), 1.0)
    ax.set_xlim(
        combined_points[0].min() - padding[0],
        combined_points[0].max() + padding[0],
    )
    if dimension > 1:
        ax.set_ylim(
            combined_points[1].min() - padding[1],
            combined_points[1].max() + padding[1],
        )
    if dimension == 3:
        ax.set_zlim(
            combined_points[2].min() - padding[2],
            combined_points[2].max() + padding[2],
        )
        if hasattr(ax, "set_box_aspect"):
            ax.set_box_aspect(np.maximum(np.ptp(combined_points, axis=1), 1e-9))
        ax.set(xlabel="x", ylabel="y", zlabel="z")
    else:
        ax.set_aspect("equal")
        ax.set(xlabel="x", ylabel="y")
    ax.legend(loc="best", fontsize="small")
    return np.asarray([ax], dtype=object)


def plot_rom_snapshot(
    parameters,
    fields,
    *,
    sample_index=0,
    model_names=None,
    basis=None,
    coordinates=None,
    time_values=None,
    time_index=None,
    parameter_labels=None,
    kind="auto",
    deformation_scale=1.0,
    relative_errors=None,
    speedups=None,
    color_limits=None,
    title=None,
    figsize=None,
    fig=None,
    show=False,
):
    """Plot one polished comparison from cached FOM and ROM fields."""
    models = _model_fields(fields)
    sample_count = next(iter(models.values())).shape[0]
    params = _parameter_array(parameters, sample_count)
    labels = _parameter_labels(parameter_labels, params.shape[1])
    time_count = _time_count(models, time_values)
    sample_index = int(sample_index)
    if not 0 <= sample_index < sample_count:
        raise ValueError(f"sample_index must be in [0, {sample_count - 1}].")
    if time_count is not None:
        time_index = time_count - 1 if time_index is None else int(time_index)
        if not 0 <= time_index < time_count:
            raise ValueError("time_index is outside the available time range.")
    elif time_index is not None:
        raise ValueError("time_values is required when time_index is supplied.")

    selected = list(models) if model_names is None else list(model_names)
    missing = [name for name in selected if name not in models]
    if missing:
        raise ValueError(f"Unknown model names: {missing}.")
    selected_models = {name: models[name] for name in selected}
    reference, approximations = _reference_and_approximations(selected_models)
    first_field = _field_at(
        selected_models[reference], sample_index, time_index
    )
    selected_kind = _render_kind(kind, first_field, basis, coordinates)
    if selected_kind == "scalar" and color_limits is None:
        color_limits = _global_scalar_limits(selected_models, basis)

    dimension = _basis_dimension(basis)
    if fig is None:
        fig = plt.figure(
            figsize=figsize
            or _figure_size(selected_kind, len(selected_models), dimension),
            constrained_layout=True,
        )
    else:
        fig.clear()
        fig.set_constrained_layout(True)
        if figsize is not None:
            fig.set_size_inches(*figsize)

    if selected_kind == "line":
        axes = _plot_line_comparison(
            fig,
            selected_models,
            reference,
            approximations,
            basis,
            coordinates,
            sample_index,
            time_index,
            relative_errors,
            speedups,
        )
    elif selected_kind == "scalar":
        axes = _plot_scalar_comparison(
            fig,
            selected_models,
            reference,
            approximations,
            basis,
            sample_index,
            time_index,
            color_limits,
            relative_errors,
            speedups,
        )
    else:
        axes = _plot_displacement_comparison(
            fig,
            selected_models,
            reference,
            approximations,
            basis,
            sample_index,
            time_index,
            deformation_scale,
            relative_errors,
            speedups,
        )

    parameter_text = _parameter_text(
        params, labels, sample_index, time_values, time_index
    )
    fig.suptitle(parameter_text if title is None else str(title))
    if show:
        plt.show()
    return fig, axes


def _import_widgets():
    try:
        import ipywidgets as widgets
    except ImportError:
        return None
    return widgets


def _import_plotly():
    try:
        import anywidget  # noqa: F401
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
    except ImportError:
        return None
    return go, make_subplots


def _widget_header(title, subtitle):
    widgets = _import_widgets()
    return widgets.HTML(
        value=(
            "<div style='padding:12px 15px;border-left:5px solid #3366CC;"
            "background:linear-gradient(90deg,#EEF3FF,#FBFCFF);"
            f"border-radius:7px;font-family:{_FONT_FAMILY}'>"
            "<div style='font-size:19px;font-weight:700;color:#17233C'>"
            f"{title}</div>"
            f"<div style='color:#526078;margin-top:4px'>{subtitle}</div>"
            "</div>"
        )
    )


def _widget_summary(
    parameters,
    labels,
    sample_index,
    time_values,
    time_index,
    *,
    primary_index=0,
    varying_indices=None,
):
    values = np.asarray(parameters[sample_index], dtype=float).reshape(-1)
    primary_index = int(np.clip(primary_index, 0, values.size - 1))
    varying = (
        np.asarray(varying_indices, dtype=int).reshape(-1)
        if varying_indices is not None
        else np.arange(values.size, dtype=int)
    )
    fixed_count = max(values.size - varying.size, 0)
    entries = [
        (
            "<span style='display:inline-block;padding:5px 9px;margin:2px;"
            "border:1px solid #DADCE0;border-radius:12px;background:white'>"
            f"{escape(label)}: <b>{value:.5g}</b></span>"
        )
        for label, value in zip(labels, values)
    ]
    if time_values is not None:
        time = np.asarray(time_values).reshape(-1)[time_index]
        entries.append(
            "<span style='display:inline-block;padding:5px 9px;margin:2px;"
            "border:1px solid #DADCE0;border-radius:12px;background:white'>"
            f"time: <b>{time:.5g}</b></span>"
        )
    count_text = f"{varying.size} varying"
    if fixed_count:
        count_text += f" &middot; {fixed_count} fixed"
    return (
        f"<div style='padding:5px 0;font-family:{_FONT_FAMILY}'>"
        "<span style='display:inline-block;padding:7px 11px;margin-right:8px;"
        "border:1px solid #CBD5E1;border-radius:12px;background:white'>"
        f"{escape(labels[primary_index])}: "
        f"<b>{values[primary_index]:.5g}</b></span>"
        f"<span style='color:#64748B;font-size:0.92em'>{count_text}</span>"
        "<details style='display:inline-block;margin-left:12px'>"
        "<summary style='cursor:pointer;color:#315FD4'>All parameters</summary>"
        f"<div style='padding-top:5px'>{''.join(entries)}</div>"
        "</details></div>"
    )


def _widget_metrics(model, relative_errors, speedups, sample_index):
    cards = []
    error = _metric_value(relative_errors, model, sample_index)
    speedup = _metric_value(speedups, model, sample_index)
    for label, value, suffix, color in (
        ("Model", model, "", "#0072B2"),
        ("Relative error", error, "%", "#B2182B"),
        ("Speed-up", speedup, "x", "#009E73"),
    ):
        if value is None:
            continue
        formatted = value if isinstance(value, str) else f"{value:.4g}{suffix}"
        cards.append(
            "<div style='display:inline-block;min-width:125px;padding:8px 12px;"
            "margin:3px;border:1px solid #E3E6EA;border-radius:7px;"
            f"background:white;font-family:{_FONT_FAMILY}'>"
            f"<div style='font-size:11px;color:#6B7280'>{label}</div>"
            f"<div style='font-size:18px;font-weight:650;color:{color}'>"
            f"{formatted}</div></div>"
        )
    return "".join(cards)


def _base_plotly_layout(figure, *, height=560):
    figure.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=55, r=35, t=70, b=45),
        font=dict(
            family=_FONT_FAMILY,
            size=15,
            color="#202124",
        ),
        paper_bgcolor="#FCFCFF",
        plot_bgcolor="#F7F8FC",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.01,
            xanchor="left",
            x=0.0,
            bgcolor="rgba(255,255,255,0.75)",
        ),
        hoverlabel=dict(
            font=dict(family=_FONT_FAMILY, size=13),
            bgcolor="white",
        ),
        uirevision="skrom-view",
    )


def _new_line_figure(go, make_subplots, reference, approximation):
    figure = go.FigureWidget(
        make_subplots(
            rows=2,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.08,
            row_heights=(0.74, 0.26),
        )
    )
    figure.add_trace(
        go.Scatter(
            mode="lines",
            name=reference,
            line=dict(color=_REFERENCE_COLOR, width=3),
            hovertemplate="x=%{x:.5g}<br>FOM=%{y:.6g}<extra></extra>",
        ),
        row=1,
        col=1,
    )
    figure.add_trace(
        go.Scatter(
            mode="lines",
            name=approximation,
            line=dict(color=_COLORS[1], width=2.5, dash="dash"),
            hovertemplate="x=%{x:.5g}<br>model=%{y:.6g}<extra></extra>",
        ),
        row=1,
        col=1,
    )
    figure.add_trace(
        go.Scatter(
            mode="lines",
            name="absolute error",
            line=dict(color=_ERROR_COLOR, width=1.8),
            hovertemplate="x=%{x:.5g}<br>|error|=%{y:.3e}<extra></extra>",
            showlegend=False,
        ),
        row=2,
        col=1,
    )
    _base_plotly_layout(figure, height=560)
    figure.update_yaxes(title_text="solution", row=1, col=1)
    figure.update_yaxes(title_text="|error|", type="log", row=2, col=1)
    figure.update_xaxes(title_text="x", row=2, col=1)
    return figure


def _new_scalar_figure(go, make_subplots, reference, approximation):
    figure = go.FigureWidget(
        make_subplots(
            rows=1,
            cols=3,
            specs=[[{"type": "scene"}] * 3],
            column_widths=(0.35, 0.35, 0.30),
            horizontal_spacing=0.04,
            subplot_titles=(reference, approximation, "absolute error"),
        )
    )
    for column, colorscale, colorbar_x in (
        (1, "Viridis", 0.675),
        (2, "Viridis", 0.675),
        (3, "Magma", 1.025),
    ):
        figure.add_trace(
            go.Mesh3d(
                flatshading=False,
                colorscale=colorscale,
                showscale=column in (2, 3),
                colorbar=dict(
                    x=colorbar_x,
                    thickness=12,
                    len=0.62,
                    y=0.5,
                    title=(
                        "solution"
                        if column == 2
                        else "log10(|error|)"
                    ),
                ),
                hovertemplate=(
                    "x=%{x:.4g}<br>y=%{y:.4g}<br>"
                    + (
                        "value=%{intensity:.6g}<extra></extra>"
                        if column < 3
                        else "|error|=%{customdata:.3e}<extra></extra>"
                    )
                ),
            ),
            row=1,
            col=column,
        )
    _base_plotly_layout(figure, height=520)
    scene = dict(
        camera=dict(
            eye=dict(x=0.0, y=0.0, z=2.5),
            projection=dict(type="orthographic"),
        ),
        aspectmode="data",
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        zaxis=dict(visible=False, range=(-0.05, 0.05)),
        bgcolor="rgba(0,0,0,0)",
    )
    figure.update_layout(scene=scene, scene2=scene, scene3=scene)
    return figure


def _new_displacement_figure(
    go, make_subplots, reference, approximation, dimension
):
    plot_type = "scene" if dimension == 3 else "xy"
    figure = go.FigureWidget(
        make_subplots(
            rows=1,
            cols=2,
            specs=[[{"type": plot_type}, {"type": plot_type}]],
            column_widths=(0.68, 0.32),
            horizontal_spacing=0.06,
            subplot_titles=(
                f"{reference} and {approximation}",
                "nodal displacement error",
            ),
        )
    )
    scatter = go.Scatter3d if dimension == 3 else go.Scatter
    line_common = dict(mode="lines", hoverinfo="skip")
    figure.add_trace(
        scatter(
            name="undeformed",
            line=dict(color=_MESH_COLOR, width=1),
            opacity=0.65,
            **line_common,
        ),
        row=1,
        col=1,
    )
    figure.add_trace(
        scatter(
            name=reference,
            line=dict(color=_REFERENCE_COLOR, width=3),
            **line_common,
        ),
        row=1,
        col=1,
    )
    figure.add_trace(
        scatter(
            name=approximation,
            line=dict(color=_COLORS[1], width=2),
            **line_common,
        ),
        row=1,
        col=1,
    )
    if dimension == 3:
        figure.add_trace(
            go.Scatter3d(
                mode="lines",
                line=dict(color="#AEB7C5", width=1),
                opacity=0.30,
                hoverinfo="skip",
                showlegend=False,
            ),
            row=1,
            col=2,
        )
        figure.add_trace(
            go.Scatter3d(
                mode="markers",
                name="error",
                marker=dict(
                    size=3,
                    colorscale="Magma",
                    colorbar=dict(
                        title="||u error||",
                        thickness=12,
                        tickformat=".1e",
                    ),
                    showscale=True,
                ),
                hovertemplate=(
                    "x=%{x:.4g}<br>y=%{y:.4g}<br>z=%{z:.4g}<br>"
                    "|u error|=%{marker.color:.3e}<extra></extra>"
                ),
                showlegend=False,
            ),
            row=1,
            col=2,
        )
    else:
        figure.add_trace(
            go.Scatter(
                mode="markers",
                name="error",
                marker=dict(
                    size=6,
                    colorscale="Magma",
                    colorbar=dict(title="|u error|", thickness=12),
                    showscale=True,
                ),
                hovertemplate=(
                    "x=%{x:.4g}<br>y=%{y:.4g}<br>"
                    "|u error|=%{marker.color:.3e}<extra></extra>"
                ),
                showlegend=False,
            ),
            row=1,
            col=2,
        )
    _base_plotly_layout(figure, height=590 if dimension == 3 else 500)
    if dimension == 3:
        scene = dict(
            aspectmode="data",
            camera=dict(
                eye=dict(x=1.55, y=1.35, z=0.90),
                projection=dict(type="orthographic"),
            ),
            xaxis_title="x",
            yaxis_title="y",
            zaxis_title="z",
            bgcolor="rgba(0,0,0,0)",
        )
        figure.update_layout(scene=scene, scene2=scene)
    else:
        figure.update_xaxes(title_text="x")
        figure.update_yaxes(title_text="y")
    return figure


def _create_rom_figure(
    go,
    make_subplots,
    kind,
    reference,
    approximation,
    basis,
):
    if kind == "line":
        return _new_line_figure(
            go, make_subplots, reference, approximation
        )
    if kind == "scalar":
        return _new_scalar_figure(
            go, make_subplots, reference, approximation
        )
    return _new_displacement_figure(
        go,
        make_subplots,
        reference,
        approximation,
        _basis_dimension(basis),
    )


def _update_rom_figure(
    figure,
    kind,
    models,
    reference,
    approximation,
    basis,
    coordinates,
    sample_index,
    time_index,
    deformation_scale,
    color_limits,
    show_undeformed,
):
    reference_field = _field_at(
        models[reference], sample_index, time_index
    )
    approximation_field = _field_at(
        models[approximation], sample_index, time_index
    )
    with figure.batch_update():
        if kind == "line":
            x, reference_values = _line_data(
                reference_field, basis, coordinates
            )
            model_x, model_values = _line_data(
                approximation_field, basis, coordinates
            )
            figure.data[0].x = _json_values(x)
            figure.data[0].y = _json_values(reference_values)
            figure.data[0].name = reference
            figure.data[1].x = _json_values(model_x)
            figure.data[1].y = _json_values(model_values)
            figure.data[1].name = approximation
            figure.data[2].x = _json_values(model_x)
            figure.data[2].y = _json_values(
                _log_error_values(reference_values, model_values)
            )
            return

        if kind == "scalar":
            points = np.asarray(basis.mesh.p)
            triangles = _triangles(basis.mesh)
            reference_values = _nodal_scalar(reference_field, basis)
            model_values = _nodal_scalar(approximation_field, basis)
            error = _log_error_values(reference_values, model_values)
            log_error = np.log10(error)
            for trace, values in zip(
                figure.data,
                (reference_values, model_values, log_error),
            ):
                trace.x = _json_values(points[0])
                trace.y = _json_values(points[1])
                trace.z = [0.0] * points.shape[1]
                trace.i = _json_values(triangles[:, 0])
                trace.j = _json_values(triangles[:, 1])
                trace.k = _json_values(triangles[:, 2])
                trace.intensity = _json_values(values)
            if color_limits is None:
                cmin = float(
                    min(reference_values.min(), model_values.min())
                )
                cmax = float(
                    max(reference_values.max(), model_values.max())
                )
                if np.isclose(cmin, cmax):
                    padding = max(abs(cmin), 1.0) * 1.0e-12
                    cmin -= padding
                    cmax += padding
                active_color_limits = (cmin, cmax)
            else:
                active_color_limits = color_limits
            for trace in figure.data[:2]:
                trace.cmin, trace.cmax = active_color_limits
            figure.data[2].customdata = _json_values(error)
            error_min = float(log_error.min())
            error_max = float(log_error.max())
            if np.isclose(error_min, error_max):
                error_min -= 0.5
                error_max += 0.5
            figure.data[2].cmin = error_min
            figure.data[2].cmax = error_max
            figure.layout.annotations[1].text = approximation
            return

        points = np.asarray(basis.mesh.p)
        edges = _mesh_edges(basis.mesh)
        reference_displacement = _nodal_displacement(reference_field, basis)
        model_displacement = _nodal_displacement(
            approximation_field, basis
        )
        reference_points = (
            points + float(deformation_scale) * reference_displacement
        )
        model_points = (
            points + float(deformation_scale) * model_displacement
        )
        wires = (
            _plotly_wire_coordinates(points, edges),
            _plotly_wire_coordinates(reference_points, edges),
            _plotly_wire_coordinates(model_points, edges),
        )
        for trace, wire in zip(figure.data[:3], wires):
            trace.x = wire[0]
            trace.y = wire[1]
            if points.shape[0] == 3:
                trace.z = wire[2]
        figure.data[0].visible = bool(show_undeformed)
        error = np.linalg.norm(
            model_displacement - reference_displacement, axis=0
        )
        error_trace_index = 4 if points.shape[0] == 3 else 3
        if points.shape[0] == 3:
            error_wire = _plotly_wire_coordinates(reference_points, edges)
            error_context = figure.data[3]
            error_context.x = error_wire[0]
            error_context.y = error_wire[1]
            error_context.z = error_wire[2]
        error_trace = figure.data[error_trace_index]
        error_trace.x = _json_values(reference_points[0])
        error_trace.y = _json_values(reference_points[1])
        if points.shape[0] == 3:
            error_trace.z = _json_values(reference_points[2])
        error_trace.marker.color = _json_values(error)
        error_trace.marker.cmin = 0.0
        error_trace.marker.cmax = max(
            float(error.max()), np.finfo(float).eps
        )
        figure.data[2].name = approximation
        figure.layout.annotations[0].text = (
            f"{reference} and {approximation}"
        )


def rom_explorer(
    parameters,
    fields,
    *,
    basis=None,
    coordinates=None,
    time_values=None,
    parameter_labels=None,
    parameter_index=0,
    scalar_color_scale="sample",
    kind="auto",
    deformation_scale=1.0,
    show_undeformed=True,
    relative_errors=None,
    speedups=None,
    figsize=None,
    display_widget=False,
):
    """Return a responsive cached FOM/ROM/hyper-ROM comparison viewer."""
    models = _model_fields(fields)
    sample_count = next(iter(models.values())).shape[0]
    params = _parameter_array(parameters, sample_count)
    labels = _parameter_labels(parameter_labels, params.shape[1])
    widget_labels = tuple(
        _widget_parameter_label(label, index)
        for index, label in enumerate(labels)
    )
    varying_indices = _varying_parameter_indices(params)
    parameter_index = int(
        np.clip(parameter_index, 0, params.shape[1] - 1)
    )
    if parameter_index not in varying_indices:
        parameter_index = int(varying_indices[0])
    if scalar_color_scale not in {"sample", "global"}:
        raise ValueError(
            "scalar_color_scale must be either 'sample' or 'global'."
        )
    time_count = _time_count(models, time_values)
    reference, approximations = _reference_and_approximations(models)
    if not approximations:
        approximations = [reference]
    first_time = None if time_count is None else time_count - 1
    first_field = _field_at(models[reference], 0, first_time)
    selected_kind = _render_kind(kind, first_field, basis, coordinates)

    widgets = _import_widgets()
    plotly = _import_plotly()
    if widgets is None or plotly is None:
        warnings.warn(
            "Plotly, anywidget, and ipywidgets are required for live notebook "
            "controls; returning a static comparison.",
            RuntimeWarning,
            stacklevel=2,
        )
        return plot_rom_snapshot(
            params,
            models,
            sample_index=0,
            basis=basis,
            coordinates=coordinates,
            time_values=time_values,
            time_index=first_time,
            parameter_labels=labels,
            kind=selected_kind,
            deformation_scale=deformation_scale,
            relative_errors=relative_errors,
            speedups=speedups,
            figsize=figsize,
        )[0]

    go, make_subplots = plotly
    selected_model = approximations[0]
    figure = _create_rom_figure(
        go,
        make_subplots,
        selected_kind,
        reference,
        selected_model,
        basis,
    )
    global_color_limits = None
    order = _sample_order(params, parameter_index)
    sample = widgets.IntSlider(
        value=0,
        min=0,
        max=sample_count - 1,
        step=1,
        description="Sample",
        continuous_update=False,
        layout=widgets.Layout(width="360px"),
        style={"description_width": "55px"},
    )
    sample_play = widgets.Play(
        value=0,
        min=0,
        max=sample_count - 1,
        step=1,
        interval=450,
        description="Sweep",
    )
    widgets.jslink((sample_play, "value"), (sample, "value"))
    previous_sample = widgets.Button(
        description="Previous",
        icon="chevron-left",
        tooltip="Show the previous cached sample",
        disabled=True,
        layout=widgets.Layout(width="110px"),
    )
    next_sample = widgets.Button(
        description="Next",
        icon="chevron-right",
        tooltip="Show the next cached sample",
        disabled=sample_count <= 1,
        layout=widgets.Layout(width="95px"),
    )
    model = widgets.Dropdown(
        options=approximations,
        value=selected_model,
        description="Compare",
        layout=widgets.Layout(width="230px"),
        style={"description_width": "65px"},
    )
    sweep_parameter = widgets.Dropdown(
        options=[
            (widget_labels[index], int(index))
            for index in varying_indices
        ],
        value=parameter_index,
        description="Order by",
        layout=widgets.Layout(width="220px"),
        style={"description_width": "65px"},
    )
    color_scale = None
    if selected_kind == "scalar":
        color_scale = widgets.Dropdown(
            options=(("Per sample", "sample"), ("Global", "global")),
            value=scalar_color_scale,
            description="Color scale",
            layout=widgets.Layout(width="235px"),
            style={"description_width": "80px"},
        )
    time = None
    time_play = None
    if time_count is not None:
        time = widgets.IntSlider(
            value=time_count - 1,
            min=0,
            max=time_count - 1,
            step=1,
            description="Time",
            continuous_update=False,
            layout=widgets.Layout(width="360px"),
            style={"description_width": "55px"},
        )
        time_play = widgets.Play(
            value=time_count - 1,
            min=0,
            max=time_count - 1,
            step=1,
            interval=120,
            description="Evolve",
        )
        widgets.jslink((time_play, "value"), (time, "value"))

    display_scale = None
    true_aspect = None
    undeformed = None
    if selected_kind == "displacement":
        initial_scale = float(deformation_scale)
        display_scale = widgets.FloatSlider(
            value=initial_scale,
            min=0.0,
            max=max(2.0, 2.0 * initial_scale),
            step=max(0.05, initial_scale / 20.0),
            description="Deformation",
            continuous_update=False,
            readout_format=".2f",
            layout=widgets.Layout(width="330px"),
            style={"description_width": "90px"},
        )
        undeformed = widgets.Checkbox(
            value=bool(show_undeformed),
            description="Undeformed",
            indent=False,
            layout=widgets.Layout(width="125px"),
        )
        if _basis_dimension(basis) == 2:
            true_aspect = widgets.Checkbox(
                value=False,
                description="True aspect",
                indent=False,
                layout=widgets.Layout(width="115px"),
            )

    summary = widgets.HTML()
    metrics = widgets.HTML()

    def redraw(*_):
        nonlocal global_color_limits
        sample_index = int(order[sample.value])
        time_index = None if time is None else int(time.value)
        if (
            color_scale is not None
            and color_scale.value == "global"
            and global_color_limits is None
        ):
            global_color_limits = _global_scalar_limits(models, basis)
        _update_rom_figure(
            figure,
            selected_kind,
            models,
            reference,
            model.value,
            basis,
            coordinates,
            sample_index,
            time_index,
            (
                float(deformation_scale)
                if display_scale is None
                else display_scale.value
            ),
            (
                global_color_limits
                if color_scale is not None
                and color_scale.value == "global"
                else None
            ),
            True if undeformed is None else undeformed.value,
        )
        summary.value = _widget_summary(
            params,
            widget_labels,
            sample_index,
            time_values,
            time_index,
            primary_index=int(sweep_parameter.value),
            varying_indices=varying_indices,
        )
        metrics.value = _widget_metrics(
            model.value, relative_errors, speedups, sample_index
        )
        previous_sample.disabled = sample.value <= sample.min
        next_sample.disabled = sample.value >= sample.max

    def update_aspect(*_):
        anchor = "x" if true_aspect.value else None
        anchor2 = "x2" if true_aspect.value else None
        with figure.batch_update():
            figure.layout.yaxis.scaleanchor = anchor
            figure.layout.yaxis.scaleratio = 1 if anchor else None
            figure.layout.yaxis2.scaleanchor = anchor2
            figure.layout.yaxis2.scaleratio = 1 if anchor2 else None

    def reorder(change):
        nonlocal order
        order = _sample_order(params, int(change["new"]))
        sample.value = 0
        redraw()

    def select_previous(_):
        sample.value = max(sample.min, sample.value - 1)

    def select_next(_):
        sample.value = min(sample.max, sample.value + 1)

    previous_sample.on_click(select_previous)
    next_sample.on_click(select_next)
    sample.observe(redraw, names="value")
    model.observe(redraw, names="value")
    sweep_parameter.observe(reorder, names="value")
    if color_scale is not None:
        color_scale.observe(redraw, names="value")
    if time is not None:
        time.observe(redraw, names="value")
    if display_scale is not None:
        display_scale.observe(redraw, names="value")
    if undeformed is not None:
        undeformed.observe(redraw, names="value")
    if true_aspect is not None:
        true_aspect.observe(update_aspect, names="value")
        update_aspect()
    redraw()

    control_items = [
        sample_play,
        previous_sample,
        sample,
        next_sample,
        model,
        sweep_parameter,
    ]
    if color_scale is not None:
        control_items.append(color_scale)
    controls = widgets.HBox(
        control_items,
        layout=widgets.Layout(
            display="flex", flex_flow="row wrap", grid_gap="8px"
        ),
    )
    children = [
        _widget_header(
            "Cached ROM explorer",
            "FOM comparison with live parameter controls; no solver is called.",
        ),
        controls,
    ]
    if time is not None:
        children.append(
            widgets.HBox(
                [time_play, time],
                layout=widgets.Layout(grid_gap="8px"),
            )
        )
    if display_scale is not None:
        display_controls = [display_scale, undeformed]
        if true_aspect is not None:
            display_controls.append(true_aspect)
        children.append(
            widgets.HBox(
                display_controls,
                layout=widgets.Layout(grid_gap="8px"),
            )
        )
    children.extend((summary, figure, metrics))
    result = widgets.VBox(
        children,
        layout=widgets.Layout(width="100%", grid_gap="7px"),
    )
    result._skrom_figure = figure
    result._skrom_controls = {
        "sample": sample,
        "sample_play": sample_play,
        "previous_sample": previous_sample,
        "next_sample": next_sample,
        "model": model,
        "parameter": sweep_parameter,
        "color_scale": color_scale,
        "time": time,
        "time_play": time_play,
        "display_scale": display_scale,
        "undeformed": undeformed,
        "true_aspect": true_aspect,
        "summary": summary,
    }
    result._skrom_varying_parameter_indices = varying_indices
    if display_widget:
        from IPython.display import display

        display(result)
    return result


def rom_explorer_from_problem(
    problem,
    *,
    time_values=None,
    display_widget=False,
    **kwargs,
):
    """Build one explorer containing every available ROM approximation.

    TL;DR
    -----
    Collect the cached FOM, standard ROM, and every named hyper-ROM retained
    by the problem instance, then expose them through one model dropdown.
    """
    fields = {"FOM": np.asarray(problem.fos_test_data)}
    errors = {}
    speedups = {}

    rom_solutions = np.asarray(getattr(problem, "rom_solutions", []))
    if rom_solutions.size:
        fields["ROM"] = rom_solutions
        rom_errors = np.asarray(getattr(problem, "rom_error", []))
        rom_speedups = np.asarray(getattr(problem, "speed_up", []))
        if rom_errors.size:
            errors["ROM"] = rom_errors
        if rom_speedups.size:
            speedups["ROM"] = rom_speedups

    for name, result in getattr(problem, "rom_results", {}).items():
        solutions = np.asarray(result["solutions"])
        if solutions.size:
            fields[str(name)] = solutions
        if result.get("relative_errors") is not None:
            errors[str(name)] = np.asarray(result["relative_errors"])
        if result.get("speedups") is not None:
            speedups[str(name)] = np.asarray(result["speedups"])

    sample_count = min(values.shape[0] for values in fields.values())
    fields = {
        name: values[:sample_count]
        for name, values in fields.items()
    }
    errors = {
        name: values[:sample_count]
        for name, values in errors.items()
        if values.size >= sample_count
    }
    speedups = {
        name: values[:sample_count]
        for name, values in speedups.items()
        if values.size >= sample_count
    }
    parameters = np.asarray(problem.param_list_test)[:sample_count]

    if time_values is None and fields["FOM"].ndim == 3:
        time_values = np.arange(fields["FOM"].shape[1])

    return rom_explorer(
        parameters,
        fields,
        basis=getattr(problem, "basis", None),
        time_values=time_values,
        relative_errors=errors or None,
        speedups=speedups or None,
        display_widget=display_widget,
        **kwargs,
    )


def animate_parameter_sweep(
    parameters,
    fields,
    *,
    basis=None,
    coordinates=None,
    time_values=None,
    time_index=None,
    parameter_labels=None,
    parameter_index=0,
    kind="auto",
    deformation_scale=1.0,
    relative_errors=None,
    speedups=None,
    interval=350,
    repeat=True,
    ping_pong=False,
    figsize=None,
):
    """Animate cached fields over a parameter sweep using the comparison view."""
    models = _model_fields(fields)
    sample_count = next(iter(models.values())).shape[0]
    params = _parameter_array(parameters, sample_count)
    order = _sample_order(params, int(parameter_index))
    if ping_pong and order.size > 2:
        order = np.concatenate((order, order[-2:0:-1]))
    time_count = _time_count(models, time_values)
    if time_count is not None and time_index is None:
        time_index = time_count - 1
    first_field = _field_at(
        next(iter(models.values())), int(order[0]), time_index
    )
    selected_kind = _render_kind(kind, first_field, basis, coordinates)
    color_limits = (
        _global_scalar_limits(models, basis)
        if selected_kind == "scalar"
        else None
    )
    reference, _ = _reference_and_approximations(models)
    dimension = _basis_dimension(basis)
    fig = plt.figure(
        figsize=figsize
        or _figure_size(selected_kind, len(models), dimension),
        constrained_layout=True,
    )

    def update(frame):
        plot_rom_snapshot(
            params,
            models,
            sample_index=int(order[frame]),
            basis=basis,
            coordinates=coordinates,
            time_values=time_values,
            time_index=time_index,
            parameter_labels=parameter_labels,
            kind=selected_kind,
            deformation_scale=deformation_scale,
            relative_errors=relative_errors,
            speedups=speedups,
            color_limits=color_limits,
            figsize=figsize,
            fig=fig,
            show=False,
        )
        return tuple(fig.axes)

    animation = FuncAnimation(
        fig,
        update,
        frames=order.size,
        interval=float(interval),
        repeat=bool(repeat),
        blit=False,
    )
    animation._skrom_frame_order = order
    animation._skrom_reference_model = reference
    return animation


def display_animation(animation, *, format="jshtml"):
    """Display a Matplotlib animation inside a notebook."""
    from IPython.display import HTML, display

    selected = str(format).strip().lower()
    if selected == "jshtml":
        html = animation.to_jshtml()
    elif selected in {"html5", "video", "html5_video"}:
        html = animation.to_html5_video()
    else:
        raise ValueError('format must be "jshtml" or "html5".')
    result = HTML(html)
    display(result)
    return result


def save_animation(animation, output, *, fps=60, dpi=120):
    """Save a parameter or POD animation as a smooth GIF or MP4."""
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix.lower()
    if suffix == ".gif":
        writer = "pillow"
    elif suffix == ".mp4":
        writer = "ffmpeg"
    else:
        raise ValueError("Animation output must end in .gif or .mp4.")
    animation.save(path, writer=writer, fps=float(fps), dpi=int(dpi))
    return path


def _pod_scale(mode, basis, amplitude):
    if amplitude != "auto":
        return float(amplitude)
    if basis is None or not _is_vector_basis(basis):
        return 1.0
    displacement = _nodal_displacement(mode, basis)
    maximum = float(np.linalg.norm(displacement, axis=0).max())
    if maximum == 0.0:
        return 1.0
    points = np.asarray(basis.mesh.p)
    spans = np.ptp(points, axis=1)
    positive_spans = spans[spans > np.finfo(float).eps]
    characteristic_length = (
        float(positive_spans.min())
        if positive_spans.size
        else float(np.linalg.norm(spans))
    )
    return 0.15 * characteristic_length / maximum


def _new_pod_figure(go, kind, basis):
    dimension = _basis_dimension(basis)
    figure = go.FigureWidget()
    if kind == "line":
        figure.add_trace(
            go.Scatter(
                mode="lines",
                line=dict(color="#3366CC", width=4),
                fill="tozeroy",
                fillcolor="rgba(51,102,204,0.14)",
                hovertemplate="x=%{x:.5g}<br>mode=%{y:.6g}<extra></extra>",
                showlegend=False,
            )
        )
    elif kind == "scalar":
        figure.add_trace(
            go.Mesh3d(
                colorscale=[
                    [0.0, "#3B4CC0"],
                    [0.25, "#7DA0F9"],
                    [0.5, "#F7F7F7"],
                    [0.75, "#F08A72"],
                    [1.0, "#B40426"],
                ],
                reversescale=True,
                flatshading=False,
                colorbar=dict(
                    title="mode amplitude",
                    thickness=14,
                    len=0.72,
                ),
                hovertemplate=(
                    "x=%{x:.4g}<br>y=%{y:.4g}<br>"
                    "mode=%{intensity:.6g}<extra></extra>"
                ),
                showlegend=False,
            )
        )
    else:
        scatter = go.Scatter3d if dimension == 3 else go.Scatter
        figure.add_trace(
            scatter(
                mode="lines",
                line=dict(color="#B8C0CC", width=2),
                opacity=0.8,
                hoverinfo="skip",
                name="undeformed",
            )
        )
        figure.add_trace(
            scatter(
                mode="lines",
                line=dict(color="#D55E00", width=4),
                hoverinfo="skip",
                name="mode shape",
            )
        )
    _base_plotly_layout(figure, height=520 if dimension != 3 else 620)
    figure.update_layout(
        title=dict(text="POD mode 1", x=0.02, xanchor="left"),
        margin=dict(l=60, r=45, t=75, b=55),
    )
    if kind == "line":
        figure.update_xaxes(
            title_text="Spatial coordinate",
            gridcolor="#E4E8F0",
            zeroline=False,
        )
        figure.update_yaxes(
            title_text="Mode amplitude",
            gridcolor="#DCE1EA",
            zerolinecolor="#AEB8C8",
        )
    elif kind == "displacement" and dimension == 2:
        figure.update_xaxes(
            title_text="x",
            gridcolor="#E4E8F0",
            scaleanchor="y",
            scaleratio=1,
        )
        figure.update_yaxes(title_text="y", gridcolor="#E4E8F0")
    elif kind in {"scalar", "displacement"}:
        scene = dict(
            aspectmode="data",
            xaxis_title="x",
            yaxis_title="y",
            zaxis_title="" if kind == "scalar" else "z",
            bgcolor="rgba(0,0,0,0)",
        )
        if kind == "scalar":
            scene.update(
                camera=dict(
                    eye=dict(x=0.0, y=0.0, z=2.5),
                    projection=dict(type="orthographic"),
                ),
                xaxis=dict(visible=False),
                yaxis=dict(visible=False),
                zaxis=dict(visible=False, range=(-0.05, 0.05)),
            )
        figure.update_layout(scene=scene)
    return figure


def _update_pod_figure(
    figure,
    kind,
    mode_matrix,
    mode_index,
    basis,
    coordinates,
    reference,
    show_reference,
    amplitude,
    display_scale,
):
    mode = mode_matrix[:, mode_index]
    if show_reference:
        field = reference + mode
    else:
        field = mode
    with figure.batch_update():
        if kind == "line":
            x, values = _line_data(field, basis, coordinates)
            figure.data[0].x = _json_values(x)
            figure.data[0].y = _json_values(values)
            limit = max(float(np.max(np.abs(values))), np.finfo(float).eps)
            figure.layout.yaxis.range = (-1.08 * limit, 1.08 * limit)
        elif kind == "scalar":
            points = np.asarray(basis.mesh.p)
            triangles = _triangles(basis.mesh)
            values = _nodal_scalar(field, basis)
            limit = max(float(np.max(np.abs(values))), np.finfo(float).eps)
            trace = figure.data[0]
            trace.x = _json_values(points[0])
            trace.y = _json_values(points[1])
            trace.z = [0.0] * points.shape[1]
            trace.i = _json_values(triangles[:, 0])
            trace.j = _json_values(triangles[:, 1])
            trace.k = _json_values(triangles[:, 2])
            trace.intensity = _json_values(values)
            trace.cmin = -limit
            trace.cmax = limit
        else:
            points = np.asarray(basis.mesh.p)
            edges = _mesh_edges(basis.mesh)
            dimension = points.shape[0]
            reference_displacement = (
                _nodal_displacement(reference, basis)
                if show_reference
                else np.zeros_like(_nodal_displacement(mode, basis))
            )
            scale = (
                _pod_scale(mode, basis, amplitude) * float(display_scale)
            )
            deformed = points + reference_displacement
            deformed = (
                deformed
                + scale * _nodal_displacement(mode, basis)
            )
            for trace, wire in zip(
                figure.data[:2],
                (
                    _plotly_wire_coordinates(points, edges),
                    _plotly_wire_coordinates(deformed, edges),
                ),
            ):
                trace.x = wire[0]
                trace.y = wire[1]
                if dimension == 3:
                    trace.z = wire[2]
        figure.layout.title.text = f"POD mode {mode_index + 1}"


def pod_mode_explorer(
    modes,
    *,
    basis=None,
    coordinates=None,
    mean=None,
    singular_values=None,
    kind="auto",
    amplitude="auto",
    show_mean=False,
    figsize=None,
    display_widget=False,
):
    """Return a stable POD mode-shape explorer with quantitative diagnostics."""
    mode_matrix = np.asarray(modes, dtype=float)
    if mode_matrix.ndim != 2 or mode_matrix.shape[1] == 0:
        raise ValueError("modes must have shape (n_dofs, n_modes).")
    if not np.all(np.isfinite(mode_matrix)):
        raise ValueError("modes must contain only finite values.")
    reference = (
        np.zeros(mode_matrix.shape[0], dtype=float)
        if mean is None
        else np.asarray(mean, dtype=float).reshape(-1)
    )
    if reference.shape != (mode_matrix.shape[0],):
        raise ValueError(
            f"mean must have shape ({mode_matrix.shape[0]},)."
        )
    if show_mean and mean is None:
        raise ValueError("show_mean=True requires a mean field.")
    if singular_values is None:
        spectrum = np.ones(mode_matrix.shape[1], dtype=float)
    else:
        spectrum = np.asarray(singular_values, dtype=float).reshape(-1)
        if spectrum.size < mode_matrix.shape[1]:
            raise ValueError(
                "singular_values must contain at least one value per mode."
            )
        spectrum = spectrum[: mode_matrix.shape[1]]
        if np.any(spectrum < 0.0) or not np.all(np.isfinite(spectrum)):
            raise ValueError(
                "singular_values must be finite and non-negative."
            )
    denominator = float(np.sum(spectrum**2))
    energy = (
        spectrum**2 / denominator
        if denominator > 0.0
        else np.zeros_like(spectrum)
    )
    selected_kind = _render_kind(
        kind, mode_matrix[:, 0], basis, coordinates
    )

    widgets = _import_widgets()
    plotly = _import_plotly()
    if widgets is None or plotly is None:
        warnings.warn(
            "Plotly, anywidget, and ipywidgets are required for live notebook "
            "controls; returning the first POD mode as a static plot.",
            RuntimeWarning,
            stacklevel=2,
        )
        fig, _ = plot_rom_snapshot(
            [[1.0]],
            {"POD mode 1": [mode_matrix[:, 0]]},
            basis=basis,
            coordinates=coordinates,
            kind=selected_kind,
            figsize=figsize,
        )
        return fig

    go, _ = plotly
    mode = widgets.IntSlider(
        value=1,
        min=1,
        max=mode_matrix.shape[1],
        step=1,
        description="Mode",
        continuous_update=False,
        layout=widgets.Layout(width="520px"),
        style={"description_width": "70px"},
    )
    display_scale = widgets.FloatSlider(
        value=1.0,
        min=0.1,
        max=3.0,
        step=0.1,
        description="Mode scale",
        continuous_update=False,
        readout_format=".2f",
        disabled=selected_kind != "displacement",
        layout=widgets.Layout(width="320px"),
        style={"description_width": "82px"},
    )
    show_reference = widgets.Checkbox(
        value=bool(show_mean),
        description="Show about mean",
        indent=False,
        disabled=mean is None,
        layout=widgets.Layout(width="150px"),
    )
    metrics = widgets.HTML()

    def build_figure(index):
        updated = _new_pod_figure(go, selected_kind, basis)
        _update_pod_figure(
            updated,
            selected_kind,
            mode_matrix,
            index,
            basis,
            coordinates,
            reference,
            show_reference.value,
            amplitude,
            display_scale.value,
        )
        return updated

    def update_metrics(index):
        cumulative = float(np.sum(energy[: index + 1]))
        relative = (
            spectrum[index] / spectrum[0] if spectrum[0] > 0.0 else 0.0
        )
        contribution = float(energy[index])
        metrics.value = (
            "<div style='display:flex;gap:10px;flex-wrap:wrap;"
            f"font-family:{_FONT_FAMILY}'>"
            "<div style='min-width:145px;padding:10px 14px;border-radius:8px;"
            "background:#EEF3FF;border:1px solid #C7D5F5'>"
            "<div style='font-size:12px;color:#425A91'>SELECTED MODE</div>"
            "<div style='font-size:24px;font-weight:700;color:#3366CC'>"
            f"{index + 1}</div></div>"
            "<div style='min-width:170px;padding:10px 14px;border-radius:8px;"
            "background:#FFF3EA;border:1px solid #F5CFB2'>"
            "<div style='font-size:12px;color:#845130'>SINGULAR VALUE RATIO"
            "</div><div style='font-size:21px;font-weight:700;color:#D55E00'>"
            f"{relative:.3e}</div></div>"
            "<div style='min-width:170px;padding:10px 14px;border-radius:8px;"
            "background:#F5EDFA;border:1px solid #DFC6EB'>"
            "<div style='font-size:12px;color:#70517F'>MODE VARIANCE</div>"
            "<div style='font-size:21px;font-weight:700;color:#9C4FB1'>"
            f"{contribution:.3%}</div></div>"
            "<div style='min-width:190px;padding:10px 14px;border-radius:8px;"
            "background:#EAF8F3;border:1px solid #B7E3D4'>"
            "<div style='font-size:12px;color:#39705F'>CUMULATIVE VARIANCE"
            "</div><div style='font-size:21px;font-weight:700;color:#00A087'>"
            f"{cumulative:.3%}</div></div></div>"
        )

    figure = build_figure(0)
    figure_container = widgets.Box(
        [figure],
        layout=widgets.Layout(width="100%"),
    )
    update_metrics(0)

    previous_mode = widgets.Button(
        description="Previous",
        icon="chevron-left",
        tooltip="Show the previous POD mode",
        disabled=True,
        layout=widgets.Layout(width="110px"),
    )
    next_mode = widgets.Button(
        description="Next",
        icon="chevron-right",
        tooltip="Show the next POD mode",
        disabled=mode.max == 1,
        layout=widgets.Layout(width="95px"),
    )

    result = widgets.VBox(
        [
            _widget_header(
                "POD mode explorer",
                "Inspect normalized, geometrically amplified mode directions "
                "and their contribution to snapshot variance.",
            ),
            widgets.HBox(
                [
                    previous_mode,
                    mode,
                    next_mode,
                    display_scale,
                    show_reference,
                ],
                layout=widgets.Layout(
                    display="flex",
                    flex_flow="row wrap",
                    align_items="center",
                    grid_gap="8px",
                ),
            ),
            metrics,
            figure_container,
        ],
        layout=widgets.Layout(width="100%", grid_gap="7px"),
    )
    result._skrom_figure = figure
    result._skrom_figure_container = figure_container

    def redraw(*_):
        index = mode.value - 1
        replacement = build_figure(index)
        figure_container.children = (replacement,)
        result._skrom_figure = replacement
        previous_mode.disabled = mode.value <= mode.min
        next_mode.disabled = mode.value >= mode.max
        update_metrics(index)

    def select_previous(_):
        mode.value = max(mode.min, mode.value - 1)

    def select_next(_):
        mode.value = min(mode.max, mode.value + 1)

    previous_mode.on_click(select_previous)
    next_mode.on_click(select_next)
    mode.observe(redraw, names="value")
    display_scale.observe(redraw, names="value")
    show_reference.observe(redraw, names="value")

    result._skrom_controls = {
        "mode": mode,
        "previous": previous_mode,
        "next": next_mode,
        "display_scale": display_scale,
        "show_reference": show_reference,
    }
    if display_widget:
        from IPython.display import display

        display(result)
    return result
__all__ = [
    "animate_parameter_sweep",
    "display_animation",
    "plot_rom_snapshot",
    "pod_mode_explorer",
    "rom_explorer",
    "rom_explorer_from_problem",
    "save_animation",
]
