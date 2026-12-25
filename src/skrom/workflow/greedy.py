"""Weak-greedy snapshot selection.

TL;DR
-----
Start from two full-order solves, then repeatedly: solve the ROM on a pool of
candidate parameters, score each with an error indicator, run the full-order
model where the score is worst, and enrich the basis with
``rom_utils.update_basis``. Stop when the worst score is below ``tol``.
"""

from __future__ import annotations

import contextlib
import io
from dataclasses import dataclass, field

import numpy as np

from ..rom.rom_utils import update_basis
from .online import RomQuery, hierarchical_indicator
from .selection import _as_states


@dataclass
class GreedyResult:
    V: np.ndarray
    ref: np.ndarray
    picked: list
    history: list = field(default_factory=list)
    converged: bool = False

    @property
    def n_fom_solves(self):
        return len(self.picked)


def _deflate_matrix(u, ref, ndof):
    s = _as_states(np.asarray(u)[None], ndof)[0]
    return (s - np.asarray(ref).reshape(1, -1)).T  # (ndof, n_states)


def _default_start(candidates):
    z = np.asarray(candidates, float)
    z = (z - z.min(0)) / np.where(np.ptp(z, 0) > 0, np.ptp(z, 0), 1)
    centre = int(np.argmin(np.linalg.norm(z - 0.5, axis=1)))
    far = int(np.argmax(np.linalg.norm(z - z[centre], axis=1)))
    return [centre, far]


def greedy_sampling(
    query: RomQuery,
    candidates,
    *,
    indicator="hierarchical",
    tol=1e-2,
    max_iter=20,
    start=None,
    modes_per_step=1,
    monitor=None,
    verbose=True,
):
    """Build a basis by weak-greedy sampling over ``candidates``.

    Parameters
    ----------
    query : RomQuery
        Wraps the problem's FOM and ROM solvers. Its basis is replaced.
    candidates : array_like, shape (n_candidates, n_params)
        Pool of parameter points; only the chosen ones get a full-order solve.
    indicator : "hierarchical" or callable(mu, u_rom) -> float
        ``hierarchical`` compares the ROM on all current modes with the ROM
        on one mode fewer. A callable can wrap ``ResidualIndicator``, for
        example ``lambda mu, u: res(mu, u)["rel_residual"]``.
    tol : float
        Stop when the worst indicator over the pool is at or below this.
    start : list of int, optional
        Two or more candidate indices solved first; the first solution is the
        centering reference. Defaults to the most central point and the point
        farthest from it.
    modes_per_step : int
        ``max_modes`` passed to ``update_basis``.
    monitor : tuple (params, truths), optional
        Extra points with known full-order solutions; their true mean and max
        error are logged each iteration (for checking the indicator only).
    """
    cand = np.atleast_2d(np.asarray(candidates, dtype=float))
    start = list(start) if start is not None else _default_start(cand)
    if len(start) < 2:
        raise ValueError("start needs at least two candidate indices")

    sols = [query.fom_solve(cand[i])[0] for i in start]
    ndof = query.V.shape[0]
    ref = np.array(_as_states(np.asarray(sols[0])[None], ndof)[0][0])
    W = np.hstack([_deflate_matrix(u, ref, ndof) for u in sols[1:]])
    V, s, _ = np.linalg.svd(W, full_matrices=False)      # leading QR columns need not span a rank-deficient W
    V = V[:, : max(int((s > 1e-12 * np.linalg.norm(W)).sum()), 1)]
    picked = list(start)
    result = GreedyResult(V, ref, picked)

    for it in range(max_iter):
        query.set_basis(V, ref)
        fine, _ = query.rom_batch(cand)
        if indicator == "hierarchical":
            if V.shape[1] > 1:
                query.set_basis(V[:, :-1], ref)
                coarse, _ = query.rom_batch(cand)
            else:
                coarse = [np.broadcast_to(ref, np.shape(f)) for f in fine]
            scores = np.array([hierarchical_indicator(f, c) for f, c in zip(fine, coarse)])
        elif callable(indicator):
            scores = np.array([float(indicator(mu, u)) for mu, u in zip(cand, fine)])
        else:
            raise ValueError("indicator must be 'hierarchical' or a callable")
        scores[picked] = -np.inf
        worst = int(np.argmax(scores))
        row = {"iteration": it, "n_modes": V.shape[1], "max_indicator": float(scores[worst]),
               "picked": cand[worst].tolist()}
        if monitor is not None:
            query.set_basis(V, ref)
            mp, truth = monitor
            got, _ = query.rom_batch(mp)
            errs = [100 * np.linalg.norm(np.ravel(t) - np.ravel(g)) / np.linalg.norm(np.ravel(t)) for t, g in zip(truth, got)]
            row["monitor_mean_pct"], row["monitor_max_pct"] = float(np.mean(errs)), float(np.max(errs))
        result.history.append(row)
        if verbose:
            extra = f", true max {row['monitor_max_pct']:.3g}%" if monitor is not None else ""
            print(f"greedy {it}: {V.shape[1]} modes, worst indicator {row['max_indicator']:.3g}{extra}")
        if scores[worst] == -np.inf:  # every candidate already solved
            break
        if np.isnan(scores[worst]):
            raise FloatingPointError(f"indicator returned NaN at {cand[worst].tolist()}")
        if scores[worst] <= tol:  # +inf (bound larger than the solution) keeps going
            result.converged = True
            break
        u, _ = query.fom_solve(cand[worst])
        with contextlib.redirect_stdout(io.StringIO()):
            V = update_basis(V, _deflate_matrix(u, ref, ndof), max_modes=modes_per_step)
        picked.append(worst)

    result.V, result.picked = V, picked
    query.set_basis(V, ref)
    return result


__all__ = ["GreedyResult", "greedy_sampling"]
