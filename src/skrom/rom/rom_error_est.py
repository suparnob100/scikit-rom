"""ROM error metrics and optional diagnostic plots for flat snapshot data.

TL;DR
-----
ROM error metrics and optional diagnostic plots for flat snapshot data.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

__all__ = [
    "compute_rom_error_metrics_flat",
    "generate_rom_error_report",
    "plot_rom_error_diagnostics_flat",
]


def _ratio(num, den, name, undefined, why):
    """num / den, with an explicit rule where den is zero: 0 when num is zero too (exact), else undefined (NaN)."""
    num, den = float(num), float(den)
    if den > 0:
        return num / den
    if num == 0:
        return 0.0
    undefined[name] = why
    return float("nan")


def compute_rom_error_metrics_flat(u, u_rom, K=None):
    """Accuracy metrics of ROM predictions against the full model, one row (or block) per sample.

    TL;DR
    -----
    Per-sample errors are normalised by that sample alone, so averages do not depend on how many samples there
    are (repeating a sample changes nothing). Undefined values (a relative error against an exactly zero solution,
    R^2 or explained variance of a constant solution) are NaN and listed with the reason in ``metrics["undefined"]``.

    Parameters
    ----------
    u, u_rom : array_like, shape (n_samples, ...)
        Full-model and ROM solutions, sample first; each sample is flattened.
    K : sparse or dense matrix, optional
        Energy inner product, either for one sample (n x n) or for all samples stacked (n_samples*n square).

    Notes
    -----
    ``L2_error`` is the root mean square over samples of the per-sample L2 error norm, sqrt(mean_i ||e_i||^2);
    ``relative_L2_error`` is ||E||_F / ||U||_F; ``time_avg_rel_L2_error`` is the mean of the per-sample relative
    errors. ``explained_variance`` is 1 - Var(u - u_rom) / Var(u) (doubling every prediction gives 0, not 4).
    """
    truth = np.asarray(u, dtype=float)
    reduced = np.asarray(u_rom, dtype=float)
    if truth.shape != reduced.shape:
        raise ValueError("u and u_rom must have the same shape")
    n = len(truth)
    T = truth.reshape(n, -1)
    E = T - reduced.reshape(n, -1)
    undefined = {}

    l2_i = np.linalg.norm(E, axis=1)
    norm_i = np.linalg.norm(T, axis=1)
    rel_i = np.array([_ratio(e, t, f"relative_L2_error_time[{i}]", undefined, "the full-model solution of this sample is zero")
                      for i, (e, t) in enumerate(zip(l2_i, norm_i))])
    rmse_i = np.sqrt(np.mean(E ** 2, axis=1))
    mae_i = np.mean(np.abs(E), axis=1)

    flat_t, flat_e = T.ravel(), E.ravel()
    l2 = float(np.sqrt(np.mean(l2_i ** 2)))
    rel_l2 = _ratio(np.linalg.norm(flat_e), np.linalg.norm(flat_t), "relative_L2_error", undefined, "every full-model solution is zero")
    linf = float(np.max(np.abs(flat_e)))
    rel_linf = _ratio(linf, np.max(np.abs(flat_t)), "relative_Linf_error", undefined, "every full-model solution is zero")
    ss_res = float(np.sum(flat_e ** 2))
    ss_tot = float(np.sum((flat_t - flat_t.mean()) ** 2))
    var_t, var_e = float(np.var(flat_t)), float(np.var(flat_e))
    if ss_tot > 0:
        r2 = 1.0 - ss_res / ss_tot
    elif ss_res == 0:
        r2 = 1.0
    else:
        r2 = float("nan")
        undefined["R2"] = "the full-model solution is constant, so there is no variance to explain"
    if var_t > 0:
        expvar = 1.0 - var_e / var_t
    elif var_e == 0:
        expvar = 1.0
    else:
        expvar = float("nan")
        undefined["explained_variance"] = "the full-model solution is constant, so there is no variance to explain"
    finite_rel = rel_i[np.isfinite(rel_i)]
    if finite_rel.size < rel_i.size:
        undefined["time_avg_rel_L2_error"] = f"{rel_i.size - finite_rel.size} sample(s) with a zero full-model solution are left out"

    metrics = {
        "L2_error_time": l2_i,
        "relative_L2_error_time": rel_i,
        "RMSE_time": rmse_i,
        "MAE_time": mae_i,
        "time_avg_rel_L2_error": float(np.mean(finite_rel)) if finite_rel.size else float("nan"),
        "L2_error": l2,
        "relative_L2_error": rel_l2,
        "Linf_error": linf,
        "relative_Linf_error": rel_linf,
        "RMSE": float(np.sqrt(np.mean(flat_e ** 2))),
        "MAE": float(np.mean(np.abs(flat_e))),
        "R2": float(r2),
        "explained_variance": float(expvar),
        "quantiles": {
            "median_error": float(np.percentile(np.abs(flat_e), 50)),      # of |error|, like p95_error
            "median_signed_error": float(np.percentile(flat_e, 50)),        # bias: sign shows over/under-prediction
            "p95_error": float(np.percentile(np.abs(flat_e), 95)),
        },
    }

    if K is not None:
        m = K.shape[0]
        if m == T.shape[1]:                                   # one sample's inner product: sum over samples
            e2 = sum(float(e @ (K @ e)) for e in E)
            t2 = sum(float(t @ (K @ t)) for t in T)
        elif m == flat_e.size:                                # all samples stacked (block diagonal)
            e2, t2 = float(flat_e @ (K @ flat_e)), float(flat_t @ (K @ flat_t))
        else:
            raise ValueError(f"K is {m} x {m}; expected {T.shape[1]} (one sample) or {flat_e.size} (all samples)")
        metrics["energy_norm_error"] = float(np.sqrt(max(e2, 0.0) / n))       # RMS over samples, like L2_error
        metrics["relative_energy_norm_error"] = _ratio(np.sqrt(max(e2, 0.0)), np.sqrt(max(t2, 0.0)), "relative_energy_norm_error",
                                                       undefined, "every full-model solution has zero energy")
    metrics["undefined"] = undefined
    return metrics


def _distribution_figure(values, label, figsize, palette, use_raincloud):
    fig, ax = plt.subplots(figsize=figsize)
    if use_raincloud:
        try:
            import pandas as pd
            import ptitprince as pt

            frame = pd.DataFrame({"group": "", label: values})
            pt.RainCloud(
                x="group",
                y=label,
                data=frame,
                palette=palette,
                bw=0.2,
                width_viol=1.0,
                ax=ax,
                orient="h",
                pointplot=False,
                dodge=False,
                alpha=1.0,
                width_box=0.3,
                linewidth=1,
                point_size=5,
            )
            ax.set_ylabel("")
        except (ImportError, ModuleNotFoundError):
            use_raincloud = False
    if not use_raincloud:
        ax.boxplot(values, vert=False)
        ax.set_yticks([])
    ax.set_xlabel(label)
    fig.tight_layout()
    return fig


def plot_rom_error_diagnostics_flat(
    u,
    u_rom,
    rom_relative_error,
    rom_speed_up,
    sim_axis,
    metrics,
    spatial_shape=None,
    *,
    use_raincloud=True,
    show=False,
):
    """Create flat ROM diagnostic figures and return them by name.
    
    TL;DR
    -----
    Create flat ROM diagnostic figures and return them by name.
    """
    del metrics  # Retained in the API for compatibility with existing notebooks.
    truth = np.asarray(u)
    reduced = np.asarray(u_rom)
    if truth.shape != reduced.shape or truth.ndim < 2:
        raise ValueError("u and u_rom must have the same snapshot-first shape.")
    if len(sim_axis) != 2:
        raise ValueError("sim_axis must contain the truth and ROM axis labels.")

    figures = {}
    fig, ax = plt.subplots()
    ax.scatter(truth.ravel(), reduced.ravel(), s=1)
    ax.set(
        xlabel=sim_axis[0],
        ylabel=sim_axis[1],
        title=f"{sim_axis[0]} vs. {sim_axis[1]}",
    )
    ax.axis("equal")
    figures["comparison"] = fig

    if spatial_shape is not None:
        if int(np.prod(spatial_shape)) != truth.shape[-1]:
            raise ValueError(
                f"spatial_shape={spatial_shape} does not match {truth.shape[-1]} values."
            )
        for index in sorted({0, truth.shape[0] // 2, truth.shape[0] - 1}):
            for label, field in (
                ("True", truth),
                ("ROM", reduced),
                ("Error", truth - reduced),
            ):
                fig, ax = plt.subplots()
                image = ax.pcolormesh(
                    field[index].reshape(spatial_shape),
                    shading="auto",
                )
                fig.colorbar(image, ax=ax)
                ax.set(
                    title=f"{label} @ snapshot {index}",
                    xlabel="x-index",
                    ylabel="y-index",
                )
                figures[f"{label.lower()}_{index}"] = fig

    relative_error = np.asarray(rom_relative_error, dtype=float).reshape(-1)
    speedup = np.asarray(rom_speed_up, dtype=float).reshape(-1)
    log_error = np.log10(np.maximum(relative_error, np.finfo(float).tiny))
    figures["relative_error"] = _distribution_figure(
        log_error,
        "log10(relative error)",
        (8.7, 3),
        "viridis",
        use_raincloud,
    )
    figures["speedup"] = _distribution_figure(
        speedup,
        "Speed-up",
        (8.6, 2),
        "plasma",
        use_raincloud,
    )

    if show:
        plt.show()
    return figures


def generate_rom_error_report(metrics, name="ROM Accuracy Report"):
    """Print a concise ROM accuracy report.
    
    TL;DR
    -----
    Print a concise ROM accuracy report.
    """
    print("=" * len(name))
    print(name)
    print("=" * len(name))
    for key, why in (metrics.get("undefined") or {}).items():
        print(f"{'Undefined: ' + key:<35} {why}")
    print("\nGlobal Errors:")
    print(f"{'L2 Error:':<35} {metrics['L2_error']:.4e}")
    print(f"{'Relative L2 Error:':<35} {metrics['relative_L2_error']:.4e}")
    print(f"{'Linf Error:':<35} {metrics['Linf_error']:.4e}")
    print(f"{'Relative Linf Error:':<35} {metrics['relative_Linf_error']:.4e}")
    print(f"{'RMSE:':<35} {metrics['RMSE']:.4e}")
    print(f"{'MAE:':<35} {metrics['MAE']:.4e}")
    if "energy_norm_error" in metrics:
        print(f"{'Energy Norm Error:':<35} {metrics['energy_norm_error']:.4e}")

    print("\nStatistical Fit:")
    print(f"{'R2 Score:':<35} {metrics['R2']:.4f}")
    print(f"{'Explained Variance:':<35} {metrics['explained_variance']:.4f}")

    quantiles = metrics["quantiles"]
    print("\nError Distribution:")
    print(f"{'Median Absolute Error:':<35} {quantiles['median_error']:.4e}")
    print(f"{'95th Percentile Absolute Error:':<35} {quantiles['p95_error']:.4e}")
    if 'median_signed_error' in quantiles:
        print(f"{'Median Signed Error (bias):':<35} {quantiles['median_signed_error']:.4e}")

    relative = np.asarray(metrics["relative_L2_error_time"], dtype=float)
    relative = relative[np.isfinite(relative)] if np.isfinite(relative).any() else np.array([np.nan])
    print("\nTime/Parameter-Dependent Errors:")
    print(
        f"{'Average Relative L2:':<35} "
        f"{metrics['time_avg_rel_L2_error']:.4e}"
    )
    print(f"{'Maximum Relative L2:':<35} {relative.max():.4e}")
    print(f"{'Minimum Relative L2:':<35} {relative.min():.4e}")
