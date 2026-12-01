"""Choose the reduced basis size on validation data.

TL;DR
-----
``mode_convergence`` gives train and validation error against the number of
POD modes. ``select_modes`` picks a size from that curve by the lowest
validation error, the one-standard-error rule, or an error target.
``rom_validation_curve`` does the same with real ROM solves instead of
projections. ``learning_curve`` shows how validation error falls as training
samples are added.

Notes
-----
Errors are relative errors in percent, ``100 * ||u - u_r|| / ||u||`` per
sample, the convention ``rom_simulation.run_rom_simulation`` already uses.
"""

from __future__ import annotations

import contextlib
import io
from dataclasses import dataclass, field

import numpy as np


def _as_states(samples, ndof):
    """Return an array (n_samples, n_states, ndof) from flat or transient snapshots."""
    a = np.asarray(samples)
    if a.dtype == object:
        raise TypeError("multi-field (tuple) snapshots are not supported; pass one field")
    if a.ndim == 2:
        if a.shape[1] != ndof:
            raise ValueError(f"snapshots have {a.shape[1]} dofs, basis has {ndof}")
        return a[:, None, :]
    if a.ndim == 3:
        if a.shape[2] == ndof:
            return a
        if a.shape[1] == ndof:
            return np.swapaxes(a, 1, 2)
    raise ValueError(f"cannot match snapshot shape {a.shape} to {ndof} dofs")


def _ref_for(ref, states):
    if ref is None:
        return 0.0
    r = np.asarray(ref, dtype=float)
    return r.reshape(1, 1, -1) if r.size == states.shape[2] else r.reshape(1, *states.shape[1:])


def projection_errors(V, samples, ref=None, weight=None):
    """Relative projection error (percent) of each sample onto ``span(V)``.

    The projection of ``u`` is ``ref + V V^T (u - ref)``, the best any Galerkin
    ROM on this basis can do in the Euclidean norm. Pass ``weight=M`` for modes
    orthonormal in ``<u, v> = u^T M v`` (``weighted_pod``): the projection is then
    ``ref + V V^T M (u - ref)``. Either way the error is reported in the
    Euclidean norm, like ``rom_error``. Transient samples ``(n, nt, ndof)`` give
    one error per run (all time steps together), as ``rom_error`` does.
    """
    V = np.asarray(V, dtype=float)
    s = _as_states(samples, V.shape[0]).astype(float)
    d = s - _ref_for(ref, s)
    if weight is None:
        e = d - (d @ V) @ V.T
    else:
        MV = np.asarray(weight @ V)                  # M symmetric: V^T M d = (M V)^T d
        e = d - (d @ MV) @ V.T
    num = np.linalg.norm(e.reshape(len(s), -1), axis=1)
    den = np.linalg.norm(s.reshape(len(s), -1), axis=1)
    return 100.0 * num / np.where(den > 0, den, 1.0)


@dataclass
class ModeCurve:
    """Error against basis size for training and validation samples."""

    n_modes: np.ndarray
    train_mean: np.ndarray
    val_mean: np.ndarray
    val_std: np.ndarray
    val_errors: list = field(repr=False, default_factory=list)
    source: str = "projection"

    def as_rows(self):
        return [
            {"n_modes": int(n), "train_mean_pct": float(t), "val_mean_pct": float(v), "val_std_pct": float(s)}
            for n, t, v, s in zip(self.n_modes, self.train_mean, self.val_mean, self.val_std)
        ]

    def plot(self, ax=None, show=False):
        import matplotlib.pyplot as plt

        if ax is None:
            _, ax = plt.subplots(figsize=(6.4, 4))
        if np.any(np.isfinite(self.train_mean)):
            ax.semilogy(self.n_modes, self.train_mean, "o-", label="Training")
        ax.semilogy(self.n_modes, self.val_mean, "s-", label="Validation")
        ax.fill_between(
            self.n_modes,
            np.maximum(self.val_mean - self.val_std, 1e-16),
            self.val_mean + self.val_std,
            alpha=0.2,
        )
        ax.set_xlabel("Number of modes")
        ax.set_ylabel("Mean relative error (%)")
        ax.set_title(f"Mode convergence ({self.source})")
        ax.legend()
        if show:
            plt.show()
        return ax


def _candidates(n_max, candidates):
    if candidates is None:
        candidates = np.unique(np.round(np.geomspace(1, n_max, num=min(n_max, 20))).astype(int))
    c = np.asarray(sorted(set(int(x) for x in candidates if 1 <= int(x) <= n_max)))
    if c.size == 0:
        raise ValueError("no candidate mode counts within the basis size")
    return c


def mode_convergence(U, train_samples, val_samples, ref=None, candidates=None, weight=None):
    """Projection error against basis size, on training and validation samples.

    Parameters
    ----------
    U : ndarray, shape (ndof, r)
        POD modes, for example from ``svd_mode_selector``.
    train_samples, val_samples : array_like
        Snapshots, flat ``(n, ndof)`` or transient ``(n, nt, ndof)``.
    ref : ndarray, optional
        Centering reference (``train_ref``).
    candidates : iterable of int, optional
        Mode counts to test. Defaults to about 20 log-spaced values.
    weight : sparse matrix, optional
        Inner-product matrix the modes are orthonormal in (see ``projection_errors``).
    """
    U = np.asarray(U, dtype=float)
    if len(train_samples) == 0 or len(val_samples) == 0:
        raise ValueError("mode_convergence needs at least one training and one validation sample")
    cand = _candidates(U.shape[1], candidates)
    tr, vm, vs, ve = [], [], [], []
    for n in cand:
        et = projection_errors(U[:, :n], train_samples, ref, weight)
        ev = projection_errors(U[:, :n], val_samples, ref, weight)
        tr.append(et.mean())
        vm.append(ev.mean())
        vs.append(ev.std(ddof=1) if len(ev) > 1 else 0.0)
        ve.append(ev)
    return ModeCurve(cand, np.array(tr), np.array(vm), np.array(vs), ve, "projection")


def rom_validation_curve(master, U, train_ref, val_mask, candidates=None, *, quiet=True, **rom_kwargs):
    """Run the problem's own ROM on the validation set for each basis size.

    Uses ``master.rom_simulation(test_mask=val_mask, V_sel=U[:, :n], ...)``
    so the problem's ``rom_solver`` is unchanged; only the evaluation set
    differs. ``train_mean`` is NaN because training samples are not solved.
    """
    U = np.asarray(U, dtype=float)
    cand = _candidates(U.shape[1], candidates)
    vm, vs, ve = [], [], []
    for n in cand:
        sink = io.StringIO() if quiet else None
        with contextlib.redirect_stdout(sink) if quiet else contextlib.nullcontext():
            rom = master.rom_simulation(
                V_sel=U[:, :n], n_sel=n, train_ref=train_ref, test_mask=np.asarray(val_mask, bool), **rom_kwargs
            )
            rom.run_rom_simulation()
        e = np.asarray(rom.rom_error, dtype=float)
        vm.append(e.mean())
        vs.append(e.std(ddof=1) if len(e) > 1 else 0.0)
        ve.append(e)
    nan = np.full(len(cand), np.nan)
    return ModeCurve(cand, nan, np.array(vm), np.array(vs), ve, "ROM solves")


def select_modes(curve: ModeCurve, rule="1se", target=None, *, floor=1e-8):
    """Pick a basis size from a ``ModeCurve``.

    Parameters
    ----------
    rule : {"min", "1se", "target"}
        ``min``: lowest mean validation error. ``1se``: the smallest basis
        whose validation error is within one standard error of the minimum
        (Breiman et al., 1984), which avoids paying for modes that only fit
        noise. ``target``: the smallest basis with mean validation error at or
        below ``target`` percent.
    floor : float
        Errors below ``floor`` percent count as converged. Affine problems
        reach a round-off plateau (about 1e-13 % to 1e-10 % in the examples)
        where the curve only wanders; without a floor ``min`` would pick a
        point on that noise.
    """
    n = curve.n_modes
    v = np.maximum(curve.val_mean, floor)
    if rule == "min":
        return int(n[int(np.nanargmin(v))])
    if rule == "1se":
        i = int(np.nanargmin(v))
        k = max(len(curve.val_errors[i]), 1) if curve.val_errors else 1
        se = np.std(np.maximum(curve.val_errors[i], floor), ddof=1) / np.sqrt(k) if k > 1 else 0.0
        return int(n[np.flatnonzero(v <= v[i] + se)[0]])
    if rule == "target":
        if target is None:
            raise ValueError("rule='target' needs target")
        ok = np.flatnonzero(v <= target)
        if ok.size == 0:
            raise ValueError(f"no candidate reaches {target}% validation error; best is {np.nanmin(v):.3g}%")
        return int(n[ok[0]])
    raise ValueError("rule must be 'min', '1se' or 'target'")


def learning_curve(train_samples, val_samples, sizes=None, *, tolerance=1e-6, center=True, seed=0):
    """Validation projection error as the training set grows.

    For each size ``m``, a basis is built from ``m`` randomly chosen training
    samples (centred on their mean, sized by ``svd_mode_selector`` with
    ``tolerance``) and scored on all validation samples.

    Returns
    -------
    list of dict
        ``n_train``, ``n_modes``, ``val_mean_pct``, ``val_max_pct`` per size.
    """
    from ..utils.reduced_basis.svd import svd_mode_selector

    tr = np.asarray(train_samples, dtype=float)
    ndof = tr.shape[-1] if tr.ndim == 2 else None
    if ndof is None:
        raise ValueError("learning_curve supports flat snapshots (n_samples, ndof)")
    order = np.random.default_rng(seed).permutation(len(tr))
    if sizes is None:
        sizes = np.unique(np.linspace(2, len(tr), num=min(len(tr) - 1, 8)).astype(int))
    rows = []
    for m in sizes:
        sub = tr[order[:m]]
        ref = sub.mean(axis=0) if center else None
        data = sub - (ref if center else 0.0)
        n, U = svd_mode_selector(data, tolerance=tolerance)
        n = max(int(n), 1)
        e = projection_errors(U[:, :n], val_samples, ref)
        rows.append({"n_train": int(m), "n_modes": n, "val_mean_pct": float(e.mean()), "val_max_pct": float(e.max())})
    return rows


__all__ = [
    "ModeCurve",
    "learning_curve",
    "mode_convergence",
    "projection_errors",
    "rom_validation_curve",
    "select_modes",
]
