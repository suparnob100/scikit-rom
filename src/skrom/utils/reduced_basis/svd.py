"""SVD mode selection with optional diagnostics.

TL;DR
-----
SVD mode selection with optional diagnostics.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "svd_mode_selector",
    "svd_mode_selector_var",
    "svd_tolerance_explorer",
]


_FONT_FAMILY = (
    "Lora, Latin Modern Roman, Latin Modern, STIXGeneral, "
    "Times New Roman, serif"
)
_DECAY_COLOR = "#3366CC"
_TOLERANCE_COLOR = "#E64B35"
_RANK_COLOR = "#00A087"


def _mode_count_from_decay(values, tolerance):
    selected = np.flatnonzero(np.asarray(values) < float(tolerance))
    return int(selected[0] + 1) if selected.size else 1


def _relative_reconstruction_error(singular_values):
    spectrum = np.asarray(singular_values, dtype=float).reshape(-1)
    if spectrum.size == 0:
        raise ValueError("singular_values must contain at least one value.")
    if np.any(spectrum < 0.0) or not np.all(np.isfinite(spectrum)):
        raise ValueError(
            "singular_values must be finite and non-negative."
        )
    reverse_energy = np.cumsum(spectrum[::-1] ** 2)
    if reverse_energy[-1] == 0.0:
        return np.full(spectrum.shape, np.finfo(float).eps)
    return np.maximum(
        np.sqrt(reverse_energy[::-1] / reverse_energy[-1]),
        np.finfo(float).eps,
    )


def _svd_decay_explorer(
    values,
    tolerance,
    *,
    ylabel,
    title,
    display_widget=False,
):
    try:
        import anywidget  # noqa: F401
        import ipywidgets as widgets
        import plotly.graph_objects as go
    except ImportError:
        return None

    decay = np.asarray(values, dtype=float).reshape(-1)
    if decay.size == 0:
        raise ValueError("values must contain at least one decay value.")
    if tolerance <= 0.0 or not np.isfinite(tolerance):
        raise ValueError("tolerance must be a positive finite number.")

    modes = np.arange(1, decay.size + 1)
    positive = decay[decay > 0.0]
    lower = max(
        float(positive.min()) * 0.1 if positive.size else 1e-16,
        1e-16,
    )
    minimum_exponent = min(
        float(np.floor(np.log10(lower))),
        float(np.floor(np.log10(tolerance))) - 1.0,
    )
    maximum_exponent = max(
        0.0,
        float(np.ceil(np.log10(tolerance))) + 1.0,
    )

    figure = go.FigureWidget()
    figure.add_trace(
        go.Scatter(
            x=modes.tolist(),
            y=decay.tolist(),
            mode="lines+markers",
            name="truncation error",
            line=dict(color=_DECAY_COLOR, width=3),
            marker=dict(
                color="#7AA6F7",
                line=dict(color="white", width=1),
                size=8,
            ),
            fill="tozeroy",
            fillcolor="rgba(51,102,204,0.10)",
            hovertemplate=(
                "retained modes = %{x}<br>"
                "relative error = %{y:.3e}<extra></extra>"
            ),
        )
    )
    figure.add_trace(
        go.Scatter(
            x=[1, int(decay.size)],
            y=[float(tolerance), float(tolerance)],
            mode="lines",
            name="error tolerance",
            line=dict(color=_TOLERANCE_COLOR, width=3, dash="dash"),
            hovertemplate="tolerance = %{y:.3e}<extra></extra>",
        )
    )
    figure.add_trace(
        go.Scatter(
            x=[1, 1],
            y=[lower, 1.0],
            mode="lines",
            name="selected rank",
            line=dict(color=_RANK_COLOR, width=2, dash="dot"),
            hoverinfo="skip",
        )
    )
    figure.add_trace(
        go.Scatter(
            x=[1],
            y=[float(decay[0])],
            mode="markers",
            name="first admissible rank",
            marker=dict(
                color=_RANK_COLOR,
                line=dict(color="white", width=2),
                size=14,
                symbol="diamond",
            ),
            hovertemplate=(
                "selected modes = %{x}<br>"
                "error = %{y:.3e}<extra></extra>"
            ),
        )
    )
    figure.update_layout(
        template="plotly_white",
        title=dict(text=title, x=0.02, xanchor="left"),
        height=510,
        margin=dict(l=72, r=34, t=72, b=60),
        font=dict(family=_FONT_FAMILY, size=15, color="#202124"),
        paper_bgcolor="#FCFCFF",
        plot_bgcolor="#F7F8FC",
        hoverlabel=dict(
            font=dict(family=_FONT_FAMILY, size=13),
            bgcolor="white",
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.01,
            xanchor="right",
            x=1.0,
            bgcolor="rgba(255,255,255,0.8)",
        ),
        uirevision="skrom-svd-decay",
    )
    figure.update_xaxes(
        title="Number of retained modes",
        dtick=1 if decay.size <= 20 else None,
        gridcolor="#E4E8F0",
        zeroline=False,
    )
    figure.update_yaxes(
        title=ylabel,
        type="log",
        gridcolor="#DCE1EA",
        zeroline=False,
    )

    slider = widgets.FloatLogSlider(
        value=float(tolerance),
        base=10.0,
        min=minimum_exponent,
        max=maximum_exponent,
        step=0.05,
        description="Tolerance",
        continuous_update=False,
        readout_format=".2e",
        layout=widgets.Layout(width="520px"),
        style={"description_width": "82px"},
    )
    summary = widgets.HTML()
    font_style = (
        f"font-family:{_FONT_FAMILY};"
    )

    result = widgets.VBox(
        [
            widgets.HTML(
                value=(
                    "<div style='padding:12px 15px;border-left:5px solid "
                    f"{_DECAY_COLOR};background:linear-gradient(90deg,"
                    "#EEF3FF,#FBFCFF);border-radius:7px;"
                    f"{font_style}'>"
                    "<div style='font-size:19px;font-weight:700;color:#17233C'>"
                    "Interactive SVD tolerance</div>"
                    "<div style='margin-top:4px;color:#526078'>Move the "
                    "tolerance. The orange threshold and green selected-rank "
                    "marker update together.</div></div>"
                )
            ),
            slider,
            figure,
            summary,
        ],
        layout=widgets.Layout(width="100%", grid_gap="7px"),
    )

    def redraw(*_):
        admissible = np.flatnonzero(decay < slider.value)
        selected_rank = _mode_count_from_decay(decay, slider.value)
        selected_error = float(decay[selected_rank - 1])
        selection_label = (
            "SELECTED MODES" if admissible.size else "SELECTOR FALLBACK"
        )
        figure.data[3].name = (
            "first admissible rank"
            if admissible.size
            else "rank-1 fallback"
        )
        with figure.batch_update():
            figure.data[1].y = [float(slider.value), float(slider.value)]
            figure.data[2].x = [selected_rank, selected_rank]
            figure.data[2].y = [lower, max(1.0, float(decay.max()))]
            figure.data[3].x = [selected_rank]
            figure.data[3].y = [selected_error]
        summary.value = (
            "<div style='display:flex;gap:10px;flex-wrap:wrap;"
            f"{font_style}'>"
            "<div style='min-width:170px;padding:10px 14px;border-radius:8px;"
            "background:#EAF8F3;border:1px solid #B7E3D4'>"
            f"<div style='font-size:12px;color:#39705F'>{selection_label}</div>"
            f"<div style='font-size:24px;font-weight:700;color:{_RANK_COLOR}'>"
            f"{selected_rank}</div></div>"
            "<div style='min-width:170px;padding:10px 14px;border-radius:8px;"
            "background:#FFF1EE;border:1px solid #F5C2B8'>"
            "<div style='font-size:12px;color:#8D4A3D'>ERROR TOLERANCE</div>"
            f"<div style='font-size:21px;font-weight:700;color:"
            f"{_TOLERANCE_COLOR}'>{slider.value:.3e}</div></div>"
            "<div style='min-width:170px;padding:10px 14px;border-radius:8px;"
            "background:#EEF3FF;border:1px solid #C7D5F5'>"
            "<div style='font-size:12px;color:#425A91'>ERROR AT RANK</div>"
            f"<div style='font-size:21px;font-weight:700;color:{_DECAY_COLOR}'>"
            f"{selected_error:.3e}</div></div></div>"
        )
        result._skrom_selected_mode_count = selected_rank

    slider.observe(redraw, names="value")
    redraw()
    result._skrom_figure = figure
    result._skrom_controls = {"tolerance": slider}
    if display_widget:
        from IPython.display import display

        display(result)
    return result


def svd_tolerance_explorer(
    singular_values,
    tolerance=1e-3,
    *,
    display_widget=False,
):
    """Interactively explore POD rank versus reconstruction tolerance.

    TL;DR
    -----
    Move a logarithmic tolerance slider to update the error threshold and
    selected POD rank without recomputing the SVD.
    """
    decay = _relative_reconstruction_error(singular_values)
    result = _svd_decay_explorer(
        decay,
        tolerance,
        ylabel="Relative truncated reconstruction error",
        title="POD truncation error",
        display_widget=display_widget,
    )
    if result is None:
        return _plot_decay(
            decay,
            tolerance,
            "Relative truncated reconstruction error",
            show=display_widget,
        )
    return result


def _plot_decay(values, tolerance, ylabel, *, show=False, **kwargs):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import AutoMinorLocator, LogLocator, MaxNLocator

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.semilogy(
        np.arange(1, values.size + 1),
        values,
        "-o",
        ms=4,
        lw=2,
        **kwargs,
    )
    ax.axhline(tolerance, color="black", linestyle="--")
    ax.yaxis.set_major_locator(LogLocator(base=10.0, numticks=4))
    ax.xaxis.set_minor_locator(AutoMinorLocator())
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=7))
    ax.set(xlabel="Number of modes", ylabel=ylabel)
    ax.margins(x=0.02, y=0.02)
    fig.tight_layout()
    if show:
        plt.show()
    return fig, ax


def _svd(data):
    values = np.asarray(data)
    if values.ndim != 2 or values.size == 0:
        raise ValueError("data must be a non-empty two-dimensional array.")
    return np.linalg.svd(values.T, full_matrices=False)


def svd_mode_selector_var(
    data,
    tolerance=1e-3,
    modes=False,
    *,
    plot=False,
    show=False,
    **plot_kwargs,
):
    """Select modes using an uncaptured-variance tolerance.
    
    TL;DR
    -----
    Select modes using an uncaptured-variance tolerance.
    """
    U, singular_values, _ = _svd(data)
    total_energy = np.sum(singular_values**2)
    uncaptured = 1.0 - np.cumsum(singular_values**2) / total_energy
    uncaptured = np.maximum(uncaptured, np.finfo(float).eps)
    mode_count = _mode_count_from_decay(uncaptured, tolerance)

    if plot:
        explorer = (
            _svd_decay_explorer(
                uncaptured,
                tolerance,
                ylabel="Uncaptured variance",
                title="POD uncaptured variance",
                display_widget=True,
            )
            if show
            else None
        )
        if explorer is None:
            _plot_decay(
                uncaptured,
                tolerance,
                "Uncaptured variance",
                show=show,
                **plot_kwargs,
            )
    if modes:
        print(f"Number of modes selected: {mode_count}")
    return mode_count, U


def svd_mode_selector(
    data,
    tolerance=1e-3,
    modes=False,
    *,
    plot=False,
    show=False,
    return_singular_values=False,
    **plot_kwargs,
):
    """Select modes using a relative reconstruction-error tolerance.
    
    TL;DR
    -----
    Select modes using a relative reconstruction-error tolerance.
    """
    U, singular_values, _ = _svd(data)
    relative_error = _relative_reconstruction_error(singular_values)
    mode_count = _mode_count_from_decay(relative_error, tolerance)

    if plot:
        explorer = (
            _svd_decay_explorer(
                relative_error,
                tolerance,
                ylabel="Relative truncated reconstruction error",
                title="POD truncation error",
                display_widget=True,
            )
            if show
            else None
        )
        if explorer is None:
            _plot_decay(
                relative_error,
                tolerance,
                "Relative truncated reconstruction error",
                show=show,
                **plot_kwargs,
            )
    if modes:
        print(f"Number of modes selected: {mode_count}")
    if return_singular_values:
        return mode_count, U, singular_values
    return mode_count, U
