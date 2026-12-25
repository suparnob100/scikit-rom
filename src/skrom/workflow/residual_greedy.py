"""Residual-based (POD-)greedy sampling, for stationary and time-dependent problems.

TL;DR
-----
Each iteration draws a pool of candidate parameters (a fresh pool every
iteration, or one fixed pool), solves the ROM at every candidate, lifts the
reduced solution back to the full space and evaluates the full-order residual
of that state. The candidate with the largest residual-based error estimate
gets one full-order solve, and the basis is enriched with it. Nothing is
compared against full-order solutions while points are selected.

The estimate for a candidate is

    est(mu) = sqrt(sum_n ||r_n||^2_{X'}) / sqrt(sum_n ||u_n||^2_X)

over the stored states n (one for a stationary problem, every time step for a
time-dependent one), with X = c * H1 (or L2, H1-seminorm) on the free dofs and
c chosen so that X has the size of the problem's own operator (``c = mean
diag(A) / mean diag(H)``). It reads as an estimated relative error in an energy
norm; for a coercive problem with X close to the operator it is a bound up to
the ratio of coercivity constants.

Enrichment is POD-greedy (Haasdonk and Ohlberger, 2008): the new full-order
solution (one state, or a whole trajectory) minus the reference, with its part
in the current basis removed; the leading ``modes_per_step`` POD modes of what
is left are added. For a stationary problem this is the new snapshot itself,
orthonormalised.

The problem supplies two methods beside ``fom_solver`` and ``rom_solver``:

``greedy_residual(cls, param, U)``
    Full-order residual rows (n_rows, n_free) of the full-space state ``U``
    ((N,) stationary or (n_t, N) history), with the problem's own time scheme,
    so a full-order solution has zero residual.
``greedy_operator(cls, param, U)``
    The matrix the full-order solver inverts (stiffness, the theta-method or
    Newmark step matrix, or the Jacobian), evaluated at the full-order solution
    ``U`` of the first greedy parameter (for a nonlinear problem, the tangent
    there). It sets the norm of the error estimate (see ``greedy_norm``).
"""

from __future__ import annotations

import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import nullcontext
from dataclasses import dataclass, field
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from ._progress import progress_line, sample_detail
from scipy.sparse.linalg import splu

from ..rom.rom_utils import reconstruct_solver_output


@dataclass
class ResidualGreedyResult:
    V: np.ndarray
    ref: np.ndarray
    params: list                       # parameter points that got a full-order solve, in order
    solutions: list                    # their full-order solutions
    seconds: list                      # their full-order solve times (stored ones: the original time)
    loaded: list = field(default_factory=list)   # True where the solve came from the stored-run store
    history: list = field(default_factory=list)
    converged: bool = False
    estimator: object = None           # callable(mu, U=None) -> estimate with the final basis, or of the state U
    x_norm: object = None              # callable(U) -> norm of a state in the estimate's own norm
    floor: float = 0.0                 # estimate of the full model's own solution: the resolution limit
    stop_reason: str = "limit"         # "target", "floor", "captured" (basis already exact) or "limit"
    norm: str = "action"               # norm X the estimate used: "stiffness", "action" or "diagonal"

    @property
    def n_fom_solves(self):
        return len(self.params)


class _RomState:
    """What a generated ``rom_solver`` reads from its ``cls`` argument."""

    def __init__(self, V, ref, params, sols):
        self.V_sel = np.asarray(V)
        self.n_sel = self.V_sel.shape[1]
        self.train_ref = self.test_ref = np.asarray(ref)
        self.param_list = np.asarray(params, float)
        self.fos_solutions = np.asarray(sols)
        self.train_mask = np.ones(len(params), bool)
        self.cur_itr = 0


def _states(u, ndof):
    """A solution as rows of states, (n_states, ndof)."""
    a = np.asarray(u, float)
    if a.ndim == 1:
        return a[None, :]
    return a if a.shape[-1] == ndof else a.T


def _enrich(V, W, n_add, rel_tol=1e-10):
    """POD-greedy update: add the leading modes of the columns of W not already in span(V)."""
    E = W - V @ (V.T @ W) if V.shape[1] else W.copy()
    if not np.any(E):
        return V
    U, s, _ = np.linalg.svd(E, full_matrices=False)
    scale = max(np.linalg.norm(W, 2), 1e-300)            # round-off in E is relative to W, not to E itself
    keep = U[:, : int(np.sum(s[: max(1, n_add)] > rel_tol * scale))]
    if not keep.shape[1]:                                # nothing above round-off: W is already in span(V)
        return V
    for _ in range(2):                                   # re-orthogonalise against V (twice is enough)
        if V.shape[1]:
            keep = keep - V @ (V.T @ keep)
    Q, R = np.linalg.qr(keep)
    Q = Q[:, np.abs(np.diag(R)) > rel_tol * max(np.abs(R).max(), 1e-300)]
    return np.hstack([V, Q]) if Q.shape[1] else V


def _score(prob, cls, mu, V, ref, ctx):
    """Residual estimate of the ROM solution at mu (full-size residual), as in ``residual_greedy``'s estimate."""
    free, lu, H, c, kind = ctx["free"], ctx["lu"], ctx["H"], ctx["c"], ctx["kind"]
    if V.shape[1] == 0:
        U = np.tile(ref, (ctx["nt"], 1)) if ctx["timed"] else ref.copy()
    else:
        solver = getattr(prob, "greedy_rom_solver", prob.rom_solver)
        red = solver(cls=cls, param=np.asarray(mu, float))
        cls.cur_itr += 1
        U = np.asarray(reconstruct_solver_output(red, V, ref, solver), float)
    R = np.atleast_2d(np.asarray(prob.greedy_residual(cls, np.asarray(mu, float), U), float))
    num = sum(float(r @ lu.solve(r)) for r in R) / c
    den = c * sum(float(u @ (H @ u)) for u in _states(U, ctx["ndof"])[:, free])
    out = float(np.sqrt(max(num, 0.0) / max(den, 1e-300)))
    if kind == "stiffness" and hasattr(prob, "greedy_alpha"):   # ||e|| <= ||r|| / alpha(mu), alpha relative to K(mu0)
        a = prob.greedy_alpha(np.asarray(mu, float), ctx["mu0"])
        if a is not None and a > 0:
            out /= a
    return out


# ---- candidate scoring in worker processes: each holds its own problem object (built once, like the parallel
# full-order runs of skrom.studio.parallel) and the factorized norm matrix of the current greedy context
_W = {}


def _w_init(folder, ctx):
    import contextlib
    import io
    import os
    import sys
    from threadpoolctl import threadpool_limits

    _W["thread_limit"] = threadpool_limits(limits=1)
    os.chdir(folder)
    if folder not in sys.path:
        sys.path.insert(0, folder)
    from ..problem_classes import masterclass as master
    with contextlib.redirect_stdout(io.StringIO()):
        prob = master.get_problem(master.PROBLEM)
        if hasattr(prob, "_setup"):                      # generated problems: mesh, dofs, forms
            prob._setup()
        elif not hasattr(prob, "free_dofs"):
            from ..fom.fem_utils import load_domain
            load_domain(prob)
    ctx = dict(ctx, lu=splu(ctx["H"].tocsc()))
    _W.update(prob=prob, ctx=ctx)


def _w_score(batch, V, ref, params, sols):
    """Reuse the basis and its projected operators while scoring a batch of candidates."""
    prob, ctx = _W["prob"], _W["ctx"]
    cls = _RomState(V, ref, params, sols)
    results = []
    for i, mu in batch:
        error = None
        try:
            score = _score(prob, cls, mu, V, ref, ctx)
        except Exception as exc:                         # the ROM failed here (e.g. Newton): the worst candidate
            score, error = np.inf, f"{type(exc).__name__}: {exc}"
        results.append((i, score, error))
    return results


def _central(points):
    z = np.asarray(points, float)
    span = np.ptp(z, 0)
    z = (z - z.min(0)) / np.where(span > 0, span, 1.0)
    return int(np.argmin(np.linalg.norm(z - 0.5, axis=1)))


def residual_greedy(prob, fom_cls, pool, *, tol=1e-3, max_iter=20, modes_per_step=1, inner="h1",
                    start=None, verbose=True, on_iteration=None, affine=True, workers=1, folder=None):
    """Build a reduced basis by residual-based (POD-)greedy sampling.

    Parameters
    ----------
    prob : Problem
        The registered problem (``masterclass.get_problem``): ``fom_solver``, ``rom_solver``,
        ``greedy_residual``, ``greedy_operator``; ``basis`` and ``free_dofs`` after its first solve.
    fom_cls : object
        The ``cls`` passed to ``fom_solver`` (a ``fom_simulation``); ``cur_itr`` and ``train_mask`` are set per solve.
    pool : callable(iteration) -> array (n, d), or array (n, d)
        Candidate parameters. A callable gives a fresh pool every iteration (randomised greedy).
    tol : float
        Stop when the largest estimate over the pool is at or below ``tol``.
    max_iter : int
        Maximum number of full-order solves after the first one.
    modes_per_step : int
        Modes added per full-order solve (POD-greedy; a stationary solve adds at most one).
    inner : {"h1", "l2", "h1_semi"}
        Inner product X of the dual norm (scaled to the problem's operator).
    start : array (d,), optional
        First parameter point; default the most central point of the first pool.
    on_iteration : callable(row), optional
        Called with each history row (for progress output).
    affine : bool
        Use the offline / online split when the problem offers it (``greedy_affine``): per basis, the residual
        building blocks P (free dofs x m) and G = P^T X^-1 P are assembled once; per candidate the estimate is
        sqrt(sum_n w_n^T G w_n) / ||u_r||_X, with w_n from theta(mu) and the reduced solution - independent of the
        mesh size. Without it, every candidate assembles its residual at full size.
    workers, folder : int, path
        With ``workers > 1`` and the problem ``folder``, full-size candidate scoring runs in that many processes,
        each with its own problem object (the affine path stays in this process: it is already cheap).
    """
    from ..utils.reduced_basis import fem_inner_product

    # one problem object for full-order solves, ROM solves and residuals (it holds the mesh, dofs and caches)
    owner = getattr(getattr(fom_cls, "fom_solver", None), "__self__", None)
    if owner is not None and type(owner) is type(prob):
        prob = owner

    get_pool = pool if callable(pool) else (lambda _it, P=np.atleast_2d(np.asarray(pool, float)): P)
    params, sols, secs, loaded = [], [], [], []
    budget = max(1, max_iter + 1)

    def fom(mu):
        k = len(params)
        if verbose:
            print(progress_line("Greedy solve budget", k, budget, f"starting sample {k + 1}, params={mu}"), flush=True)
        fom_cls.cur_itr = k
        fom_cls.train_mask = np.ones(k + 1, bool)          # nonlinear transient problems collect GNAT residuals of training runs
        if hasattr(fom_cls, "solve_with_checkpoint"):     # the stored-run store of run_simulation: a stored mu is loaded
            u, dt, was = fom_cls.solve_with_checkpoint(np.asarray(mu, float), index=k)
            u = np.asarray(u, float)
            loaded.append(bool(was))
        else:
            t0 = time.perf_counter()
            u = np.asarray(prob.fom_solver(cls=fom_cls, param=np.asarray(mu, float)), float)
            dt = time.perf_counter() - t0
            loaded.append(False)
        secs.append(dt)
        params.append(np.asarray(mu, float).ravel())
        sols.append(u)
        if verbose:
            detail = sample_detail(k, params[-1], loaded[-1], dt, "train")
            print(progress_line("Greedy solve budget", len(params), budget, detail), flush=True)
        return u

    P0 = np.atleast_2d(np.asarray(get_pool(0), float))
    mu0 = np.asarray(start, float) if start is not None else P0[_central(P0)]
    u0 = fom(mu0)
    ndof = int(prob.basis.N)
    S0 = _states(u0, ndof)
    timed = S0.shape[0] > 1
    nt = S0.shape[0]
    ref = S0[0].copy()                                       # first state of the first solve: carries the Dirichlet values
    V = _enrich(np.zeros((ndof, 0)), (S0 - ref).T, modes_per_step if timed else 1)

    free = np.asarray(prob.free_dofs)
    H = fem_inner_product(prob.basis, inner).tocsr()[free][:, free]
    A0 = sp.csr_matrix(prob.greedy_operator(fom_cls, mu0, u0))[free][:, free]   # at the solved state (nonlinear: tangent there)
    lu = splu(H.tocsc())
    # The norm X of the estimate, by problem type (the problem's greedy_norm attribute):
    #   "stiffness": X = sym(K(mu0)), the spatial operator. For the theta method (theta = 1) and SPD K this makes
    #                 sqrt(sum ||r_n||^2_(K^-1)) / sqrt(sum ||u_n||^2_K) an upper bound of the relative error in
    #                 L2(0, T; K): ||e_N||_M^2 + dt sum ||e_n||_K^2 <= ||e_0||_M^2 + dt sum ||r_n||_(K^-1)^2.
    #   "action":    X = c H, c = ||A u0||_H' / ||u0||_H (the operator as the solution sees it; robust where a
    #                 tangent degenerates locally, e.g. power-law materials at zero strain). Stationary problems.
    #   "diagonal":  X = c H, c = mean diag(A) / mean diag(H). Nonlinear time steps, where only the step Jacobian
    #                 (mass / dt included) is known; it errs on the cautious side (overestimates).
    #   A non-symmetric operator (advection) has an indefinite sym(K) in general, so "stiffness" falls back to
    #   "action" there (and the min-theta coercivity factor greedy_alpha, which assumes SPD terms, is not applied).
    kind = getattr(prob, "greedy_norm", "action")
    if kind == "stiffness" and abs(A0 - A0.T).max() > 1e-10 * max(abs(A0).max(), 1e-300):
        kind = "action"
        if verbose:
            print("greedy: the operator is not symmetric: the estimate uses X = c * " + inner + " (action norm) "
                  "instead of sym(K), which need not be positive definite")
    c = 1.0
    if kind == "stiffness":
        H = sp.csr_matrix(prob.greedy_operator(fom_cls, mu0, u0))[free][:, free]
        H = (0.5 * (H + H.T)).tocsr()
        lu = splu(H.tocsc())
    elif kind == "action":
        W0 = S0[:, free]
        num0 = sum(float(w @ lu.solve(w)) for w in (W0 @ A0.T))
        den0 = sum(float(w @ (H @ w)) for w in W0)
        c = float(np.sqrt(num0 / den0)) if num0 > 0 and den0 > 0 else 0.0
    if kind == "diagonal" or (kind == "action" and not c > 0):
        c = float(np.mean(np.abs(A0.diagonal())) / max(np.mean(H.diagonal()), 1e-300)) or 1.0

    def x_norm(U):
        return float(np.sqrt(c * sum(float(u @ (H @ u)) for u in _states(U, ndof)[:, free])))

    fast = bool(affine and getattr(prob, "greedy_affine", False))
    ctx = dict(free=free, lu=lu, H=H, c=c, kind=kind, mu0=mu0, nt=nt, timed=timed, ndof=ndof)
    offline = {}
    workers = max(1, min(int(workers), len(P0), 61))
    parallel = workers > 1 and folder is not None and not fast

    def affine_blocks(cls):
        """G = P^T X^-1 P and the Gram matrix of [ref, V] in X, for the current basis (cached per basis)."""
        key = (id(V), V.shape)
        if offline.get("key") != key:
            Pm = np.asarray(prob.greedy_affine_parts(cls, ref, V), float)
            G = Pm.T @ lu.solve(Pm)
            RV = np.column_stack([ref[free], V[free]])
            offline.update(key=key, G=0.5 * (G + G.T), GB=RV.T @ (H @ RV))
        return offline["G"], offline["GB"]

    def estimate_affine(mu, cls):
        G, GB = affine_blocks(cls)
        red = getattr(prob, "greedy_rom_solver", prob.rom_solver)(cls=cls, param=np.asarray(mu, float))
        cls.cur_itr += 1
        W, A = prob.greedy_affine_rows(cls, np.asarray(mu, float), red, V.shape[1])
        W = np.atleast_2d(np.asarray(W, float))
        S = np.column_stack([np.ones(len(A)), np.atleast_2d(A)])
        num = float(np.einsum("ij,jk,ik->", W, G, W)) / c
        den = c * float(np.einsum("ij,jk,ik->", S, GB, S))
        out = float(np.sqrt(max(num, 0.0) / max(den, 1e-300)))
        if kind == "stiffness" and hasattr(prob, "greedy_alpha"):
            a = prob.greedy_alpha(np.asarray(mu, float), mu0)
            if a is not None and a > 0:
                out /= a
        return out

    def estimate(mu, cls, U=None):
        if U is None and fast and V.shape[1] > 0:
            return estimate_affine(mu, cls)
        if U is None:
            return _score(prob, cls, mu, V, ref, ctx)
        U = np.asarray(U, float)                             # a given full-space state (e.g. a full-order solution)
        R = np.atleast_2d(np.asarray(prob.greedy_residual(cls, np.asarray(mu, float), U), float))
        num = sum(float(r @ lu.solve(r)) for r in R) / c
        Us = _states(U, ndof)[:, free]
        den = c * sum(float(u @ (H @ u)) for u in Us)
        out = float(np.sqrt(max(num, 0.0) / max(den, 1e-300)))
        if kind == "stiffness" and hasattr(prob, "greedy_alpha"):   # ||e|| <= ||r|| / alpha(mu), alpha relative to K(mu0)
            a = prob.greedy_alpha(np.asarray(mu, float), mu0)
            if a is not None and a > 0:
                out /= a
        return out

    floor = 0.0 if getattr(prob, "greedy_rates_from_rom", False) else estimate(mu0, _RomState(V, ref, params, sols), U=u0)
    if floor > 0.1 * tol and verbose:
        print(f"greedy: the full model's own residual estimate is {floor:.3g} (target {tol:g}): estimates below about "
              f"{3 * floor:.3g} cannot be told apart; tighten the full model's Newton tolerance to go further")

    if verbose:
        print("greedy: " + ("affine residual (offline / online): each candidate costs O(m^2) per stored state, independent of the mesh"
                            if fast else "residual assembled at full size for each candidate"))
    history, converged, stop_reason = [], False, "limit"
    executor = nullcontext()
    if parallel:
        wctx = {k: v for k, v in ctx.items() if k != "lu"}
        executor = ProcessPoolExecutor(workers, mp_context=get_context("spawn"), initializer=_w_init,
                                       initargs=(str(Path(folder).resolve()), wctx))
        if verbose:
            print(f"greedy: scoring candidates in {workers} worker processes", flush=True)
    with executor as pool_ex:
        for it in range(max_iter + 1):
            t_it = time.perf_counter()
            cand = np.atleast_2d(np.asarray(get_pool(it), float))
            cls = _RomState(V, ref, params, [(_states(s, ndof) if timed else s) for s in sols])
            est = np.empty(len(cand))
            t_off = time.perf_counter()
            if fast and V.shape[1] > 0:
                affine_blocks(cls)                               # offline, once per basis: P, X^-1 P, G (full size)
            t_off = time.perf_counter() - t_off
            t_score = time.perf_counter()
            scoring_label = f"Greedy scoring, iteration {it + 1}"
            report_every = max(1, (len(cand) + 9) // 10)
            if verbose:
                print(progress_line(scoring_label, 0, len(cand)), flush=True)
            todo, first_error = [], None
            for i, mu in enumerate(cand):
                if any(np.allclose(mu, p) for p in params):
                    est[i] = -np.inf                             # already solved
                else:
                    todo.append(i)
            completed = len(cand) - len(todo)
            if pool_ex is not None and len(todo) > 1:
                n_batches = min(len(todo), workers * 2)
                batches = [[(i, cand[i]) for i in todo[k::n_batches]] for k in range(n_batches)]
                futs = [pool_ex.submit(_w_score, batch, V, ref, cls.param_list, cls.fos_solutions) for batch in batches]
                for f in as_completed(futs):
                    scores = f.result()
                    for i, score, error in scores:
                        est[i] = score
                        first_error = first_error or error
                    completed += len(scores)
                    if verbose:
                        print(progress_line(scoring_label, completed, len(cand)), flush=True)
            else:
                for i in todo:
                    try:
                        est[i] = estimate(cand[i], cls)
                    except Exception as exc:                     # the ROM failed here (e.g. Newton): the worst candidate
                        est[i] = np.inf
                        first_error = first_error or f"{type(exc).__name__}: {exc}"
                    completed += 1
                    if verbose and (completed % report_every == 0 or completed == len(cand)):
                        print(progress_line(scoring_label, completed, len(cand)), flush=True)
            t_score = time.perf_counter() - t_score
            if todo and np.isposinf(est[todo]).all():       # not one candidate could be scored: a bug, not divergence
                raise RuntimeError(f"the residual estimate failed at all {len(todo)} candidates; first error: {first_error}")
            if first_error and verbose:
                print(f"greedy {it}: {int(np.isposinf(est[todo]).sum())} of {len(todo)} candidates failed and count as the worst "
                      f"(first error: {first_error})", flush=True)
            worst = int(np.argmax(est))
            row = {"iteration": it, "offline_seconds": t_off, "scoring_seconds": t_score, "ms_per_candidate": 1e3 * t_score / max(len(cand), 1), "n_modes": int(V.shape[1]), "n_fom_solves": len(params), "n_candidates": int(len(cand)),
                   "max_indicator": float(est[worst]), "median_indicator": float(np.median(est[np.isfinite(est)])) if np.isfinite(est).any() else None,
                   "seconds": 0.0}
            if est[worst] == -np.inf:                           # every candidate already solved: nothing was measured
                if verbose:
                    print(f"greedy {it}: {V.shape[1]} modes, every candidate is already a training run: stopped at the limit")
                break
            if est[worst] <= max(tol, 3 * floor):
                converged = est[worst] <= tol
                stop_reason = "target" if converged else "floor"
                row["seconds"] = time.perf_counter() - t_it
                history.append(row)
                if verbose:
                    print(f"greedy {it}: {V.shape[1]} modes, worst estimate {est[worst]:.3g} "
                          + (f"<= {tol:g}: converged" if converged else f"at the full model's residual floor ({floor:.3g}): stopped"))
                if on_iteration:
                    on_iteration(row)
                break
            if it == max_iter:
                row["seconds"] = time.perf_counter() - t_it
                history.append(row)
                if verbose:
                    print(f"greedy {it}: {V.shape[1]} modes, worst estimate {est[worst]:.3g}: stopped at the limit")
                if on_iteration:
                    on_iteration(row)
                break
            mu = cand[worst]
            u = fom(mu)
            n_before = V.shape[1]
            V = _enrich(V, (_states(u, ndof) - ref).T, modes_per_step)
            row["picked"] = mu.tolist()
            row["seconds"] = time.perf_counter() - t_it
            history.append(row)
            if V.shape[1] == n_before:
                # the full-model solution at the worst point is already in the basis: the ROM is exact there, so
                # the remaining estimate is round-off and more full-model solves would add nothing
                stop_reason = "captured"
                if verbose:
                    print(f"greedy {it}: the full-model solution at {np.round(mu, 6).tolist()} is already in the "
                          f"{V.shape[1]}-mode basis (worst estimate {est[worst]:.3g} is round-off): stopped")
                if on_iteration:
                    on_iteration(row)
                break
            if verbose:
                print(f"greedy {it}: worst estimate {est[worst]:.3g} at {np.round(mu, 6).tolist()}; full-order solve -> {V.shape[1]} modes")
            if on_iteration:
                on_iteration(row)

    final = _RomState(V, ref, params, [(_states(s, ndof) if timed else s) for s in sols])
    return ResidualGreedyResult(V=V, ref=ref, params=params, solutions=sols, seconds=secs, loaded=loaded, history=history,
                                converged=converged, estimator=lambda mu, U=None: estimate(mu, final, U),
                                x_norm=x_norm, floor=float(floor), stop_reason=stop_reason, norm=kind)


__all__ = ["ResidualGreedyResult", "residual_greedy"]
