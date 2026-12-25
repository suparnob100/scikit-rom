"""Energy closure analysis: choose the POD subspace dimension from the energy flow.

TL;DR
-----
``energy_closure`` projects the field the energy flows through onto the first
``P`` POD modes and evaluates, for every ``P``, the terms of the energy budget
on that subspace: the energy dissipated and the work done by the external
forces. ``EnergyClosure.select`` returns the smallest ``P`` for which every
term has converged, ``|1 - W(P) / W(P_max)| < tol`` (Bhattacharyya and
Cusumano, 2025, Algorithm 1; ``tol = 1e-4``).

A variance (singular value) criterion keeps the modes that carry the most
variance of the state. Localized or impulsive loads put little variance but
much energy into higher modes, so a variance-selected ROM can underestimate
the energy flowing into and out of the system; energy closure selects on that
energy flow directly.

Notes
-----
The budget terms depend on the order of the system in time:

==========================  ===============  ==================  ==============
System                      field ``w``      dissipation ``D``   work input
==========================  ===============  ==================  ==============
``M u'' + C u' + K u = f``  velocity ``u'``  damping ``C``       ``f^T u'``
``M u' + K u = f``          state ``u``      stiffness ``K``     ``f^T u``
==========================  ===============  ==================  ==============

For the second-order system ``d/dt (1/2 u'^T M u' + 1/2 u^T K u) = f^T u' - u'^T C u'``;
for the first-order system ``d/dt (1/2 u^T M u) = f^T u - u^T K u``. In both,

    W_d = int w^T D w dt,    W_f = int f^T w dt.

With the projected field ``w_P = w_ref + V_P V_P^T (w - w_ref)`` (``V_P^T W`` in
place of ``V_P^T`` for a basis orthonormal in a weighted inner product ``W``),
``W_d(P)`` and ``W_f(P)`` are the same integrals evaluated with ``w_P``, and

    e_d(P) = |1 - W_d(P) / W_d(P_max)|,   e_f(P) = |1 - W_f(P) / W_f(P_max)|,

where ``P_max`` is the largest dimension the data supports. Time integrals use
the trapezoidal rule; energies are summed over the runs supplied. A system
without external forces has no work-input term, and the rule then uses the
dissipation alone.

The criterion was developed and validated for the steady-state vibration of
structures (beams), where the energy dissipated over a period balances the
work input. The convergence errors are defined for any time window and for
first-order systems, but those uses are experimental (see
``examples/energy_closure``).

References
----------
S. Bhattacharyya and J. P. Cusumano, "Model reduction of a flexible nonsmooth
oscillator recovers its entire bifurcation structure", Int. J. Non-Linear
Mech. 178, 105194 (2025), doi:10.1016/j.ijnonlinmec.2025.105194.

S. Bhattacharyya and J. P. Cusumano, "An Energy Closure Criterion for Model
Reduction of a Kicked Euler-Bernoulli Beam", ASME J. Vib. Acoust. 143(4),
041001 (2021), doi:10.1115/1.4048663.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


_NO_WORK = 1e-12        # work below this fraction of the energies in the budget is round-off


def _weights(t):
    """Trapezoidal quadrature weights for the time points t."""
    t = np.asarray(t, float)
    w = np.zeros(len(t))
    dt = np.diff(t)
    w[:-1] += 0.5 * dt
    w[1:] += 0.5 * dt
    return w


def _runs(a, n_dof):
    """(n_t, n_dof) or (n_runs, n_t, n_dof) -> (n_runs, n_t, n_dof)."""
    a = np.asarray(a, float)
    if a.ndim == 2:
        a = a[None]
    if a.ndim != 3 or a.shape[-1] != n_dof:
        raise ValueError(f"expected histories of shape (n_runs, n_t, {n_dof}) or (n_t, {n_dof}), got {a.shape}")
    return a


def _per_run(x, i, n_runs):
    """An operator or force given once, as one entry per run, or as a callable of the run index."""
    if callable(x):
        return x(i)
    if isinstance(x, (list, tuple)):
        if len(x) != n_runs:
            raise ValueError(f"expected {n_runs} entries (one per run), got {len(x)}")
        return x[i]
    return x


def velocity_from_displacement(displacement, times):
    """Velocity histories from displacement histories by second-order finite differences in time.

    The first and last time are second-order accurate too, which needs at least three times; with two times
    the velocity is the single difference quotient.
    """
    times = np.asarray(times, float)
    return np.gradient(np.asarray(displacement, float), times, axis=-2, edge_order=2 if len(times) > 2 else 1)


@dataclass
class EnergyClosure:
    """Budget terms on the first ``P`` modes (entry ``P - 1``).

    Attributes
    ----------
    e_d : np.ndarray
        Dissipation closure error ``|1 - W_d(P) / W_d(P_max)|`` (property).
    e_f : np.ndarray
        Work-input closure error ``|1 - W_f(P) / W_f(P_max)|``; zeros when there
        is no work-input term (property). When the net work ``W_f(P_max)`` is
        zero, the ratio is undefined and the error is measured against the
        dissipated energy: ``|W_f(P) - W_f(P_max)| / W_d(P_max)``.
    """

    n_modes: np.ndarray                 # P = 1 .. P_max
    dissipated: np.ndarray              # W_d(P)
    work_input: np.ndarray | None       # W_f(P); None for a system without external forces
    dissipated_full: float              # W_d of the full-order field
    work_input_full: float | None       # W_f of the full-order field

    @property
    def e_d(self):
        """``|1 - W_d(P) / W_d(P_max)|``."""
        return np.abs(1.0 - self.dissipated / self.dissipated[-1])

    @property
    def e_f(self):
        """``|1 - W_f(P) / W_f(P_max)|`` (zeros when there is no work-input term).

        For zero net work: ``|W_f(P) - W_f(P_max)| / W_d(P_max)``.
        """
        if self.work_input is None:
            return np.zeros(len(self.n_modes))
        net, dissipated = self.work_input[-1], self.dissipated[-1]
        if abs(net) <= _NO_WORK * max(np.abs(self.work_input).max(), abs(dissipated)):
            return np.abs(self.work_input - net) / abs(dissipated)
        return np.abs(1.0 - self.work_input / net)

    def select(self, tol=1e-4, *, p_init=1):
        """Smallest ``P >= p_init`` with ``e_d(P) < tol`` and ``e_f(P) < tol``.

        The search stops at ``P_max``, which is returned when no smaller
        dimension meets the tolerance.
        """
        ok = (self.e_d < tol) & (self.e_f < tol) & (self.n_modes >= p_init)
        hit = np.flatnonzero(ok)
        return int(self.n_modes[hit[0]]) if hit.size else int(self.n_modes[-1])

    def as_rows(self):
        wf = self.work_input if self.work_input is not None else [None] * len(self.n_modes)
        return [{"n_modes": int(p), "e_d": float(a), "e_f": float(b), "dissipated": float(c),
                 "work_input": None if d is None else float(d)}
                for p, a, b, c, d in zip(self.n_modes, self.e_d, self.e_f, self.dissipated, wf)]

    def plot(self, ax=None, tol=1e-4, show=False):
        import matplotlib.pyplot as plt

        if ax is None:
            _, ax = plt.subplots(figsize=(6.4, 4))
        eps = np.finfo(float).eps
        ax.semilogy(self.n_modes, np.maximum(self.e_d, eps), "o-", label="$e_d$ (energy dissipated)")
        if self.work_input is not None:
            ax.semilogy(self.n_modes, np.maximum(self.e_f, eps), "s-", label="$e_f$ (work input)")
        if tol:
            ax.axhline(tol, color="0.4", linestyle=":", label=f"tolerance {tol:g}")
        ax.set_xlabel("Subspace dimension P")
        ax.set_ylabel("Energy convergence error")
        ax.set_title("Energy closure")
        ax.legend()
        if show:
            plt.show()
        return ax


def energy_closure(V, field, times, dissipation, force=None, *, weight=None, p_max=None, reference=None):
    """Energy dissipated and work input on the first ``P`` POD modes, for ``P = 1 .. p_max``.

    Parameters
    ----------
    V : (n_dof, n_modes) array
        POD modes, most energetic first, orthonormal (in ``weight`` if given).
    field : (n_runs, n_t, n_dof) or (n_t, n_dof) array
        Histories of the field the energy flows through: the velocity for a
        second-order system (see ``velocity_from_displacement``), the state
        for a first-order system.
    times : (n_t,) array
    dissipation : matrix, list of matrices (one per run), or ``callable(run) -> matrix``
        The dissipative operator ``D`` (dense or scipy sparse): the damping
        matrix for a second-order system, the stiffness (diffusion) matrix
        for a first-order system.
    force : (n_runs, n_t, n_dof) array, list of (n_t, n_dof) arrays, ``callable(run) -> (n_t, n_dof)``, optional
        External force histories. ``None`` for a system without forcing.
    weight : matrix, optional
        Inner-product matrix ``W`` when ``V`` is ``W``-orthonormal.
    p_max : int, optional
        Largest dimension evaluated; the reference for ``e_d`` and ``e_f``.
        Default: all columns of ``V``. Use the rank of the snapshot data.
    reference : (n_dof,) array, optional
        The state the POD was centred on, when ``field`` is the state itself:
        the projected field is ``reference + V_P V_P^T (field - reference)``.
        Leave it out for velocities.

    Returns
    -------
    EnergyClosure
    """
    V = np.asarray(V, float)
    n_dof = V.shape[0]
    P = V.shape[1] if p_max is None else int(min(p_max, V.shape[1]))
    if P < 1:
        raise ValueError("the basis has no modes")
    V = V[:, :P]
    fld = _runs(field, n_dof)
    n_runs, n_t = fld.shape[:2]
    times = np.asarray(times, float)
    if times.shape != (n_t,):
        raise ValueError(f"times must have {n_t} entries, got {times.shape}")
    w = _weights(times)
    T = float(w.sum())
    left = V if weight is None else np.asarray(weight @ V)        # modal coordinates a = left^T (field - reference)
    ref = None if reference is None else np.asarray(reference, float)
    forces = _runs(force, n_dof) if isinstance(force, np.ndarray) else None
    if forces is not None and len(forces) != n_runs:
        raise ValueError(f"force has {len(forces)} runs, field has {n_runs}")

    Wd = np.zeros(P)
    Wf = np.zeros(P) if force is not None else None
    Wd_full, Wf_full = 0.0, 0.0
    for i in range(n_runs):
        D = _per_run(dissipation, i, n_runs)
        v = fld[i]
        a = (v if ref is None else v - ref) @ left     # (n_t, P) modal coordinates
        Dr = np.asarray(V.T @ (D @ V))                 # (P, P) reduced operator
        # W_d(P) = int w_P^T D w_P dt with w_P = ref + V_P a_P
        A = (a * w[:, None]).T @ a
        Wd += np.cumsum(np.cumsum(A * Dr, axis=0), axis=1).diagonal()
        if ref is not None:
            cross = np.asarray(V.T @ (D @ ref)) + np.asarray(V.T @ (D.T @ ref))
            Wd += T * float(ref @ (D @ ref)) + np.cumsum((w @ a) * cross)
        Wd_full += float(w @ np.einsum("td,td->t", v, np.asarray((D @ v.T).T)))
        if force is not None:
            F = forces[i] if forces is not None else np.asarray(_per_run(force, i, n_runs), float)
            if F.shape != (n_t, n_dof):
                raise ValueError(f"force history of run {i} must have shape ({n_t}, {n_dof}), got {F.shape}")
            # W_f(P) = int f^T w_P dt
            Wf += np.cumsum(w @ ((F @ V) * a))
            if ref is not None:
                Wf += float(w @ (F @ ref))
            Wf_full += float(w @ np.einsum("td,td->t", F, v))
    if not Wd[-1] > 0:
        raise ValueError("the dissipated energy is zero: energy closure needs a dissipative operator "
                         "(damping for a second-order system, diffusion for a first-order one) and a nonzero field history")
    if Wf is not None and max(np.abs(Wf).max(), abs(Wf_full)) <= _NO_WORK * Wd[-1]:
        Wf = None                                       # no work at any P: dissipation alone decides
    return EnergyClosure(np.arange(1, P + 1), Wd, Wf, float(Wd_full), None if Wf is None else float(Wf_full))
