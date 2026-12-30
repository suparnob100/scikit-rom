"""Online queries: timing, verification, validity and error indicators.

TL;DR
-----
``RomQuery`` solves the problem's own ROM (and, on request, its FOM) at any
parameter point, with timing, so speed-up and error are available for a new
query and not only for the stored test set. ``ParameterDomain`` warns when a
query leaves the sampled box. ``ResidualIndicator`` gives a residual norm and,
with ``stability_constant``, an estimate of an error bound for linear problems.
``hierarchical_indicator`` estimates the error from two nested bases.
"""

from __future__ import annotations

import contextlib
import io
import time
import warnings

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


@contextlib.contextmanager
def _quiet(enabled=True):
    if not enabled:
        yield
        return
    with contextlib.redirect_stdout(io.StringIO()):
        yield


class RomQuery:
    """Run the problem's ``rom_solver`` and ``fom_solver`` at arbitrary points.

    Parameters
    ----------
    master : module
        ``skrom.problem_classes.masterclass`` (the serial module: ``masterclass_parallel``
        has no ``_online_solution`` and no ``sampling=`` argument),
        imported from inside the problem folder.
    V : ndarray, shape (ndof, n)
        Reduced basis.
    train_ref : ndarray
        Centering reference used to build ``V``.
    hyper_data : HyperReductionData, optional
        Trained hyper-reduction data for this basis. Selects the problem's
        matching hyper-reduced solver.

    Notes
    -----
    The problem solvers use ``cls.cur_itr == 0`` to decide when to assemble
    operators. ``RomQuery`` keeps one counter per solver and resets it when
    the basis changes, the same way ``run_rom_simulation`` enumerates.
    """

    def __init__(self, master, V, train_ref, *, quiet=True, fom_snapshots=2, hyper_data=None, fom_sampling=None):
        self.master = master
        self.quiet = quiet
        self._fom_snapshots = fom_snapshots
        self._fom_sampling = fom_sampling
        with _quiet(quiet):
            self.rom = master.rom_simulation(V_sel=np.asarray(V), n_sel=np.shape(V)[1], train_ref=train_ref)
        self._solver = self.rom.rom_solver
        self._hyper_data = hyper_data
        if hyper_data is not None:
            method = hyper_data.method.value
            self._solver = getattr(self.rom, f"hyper_rom_solver_{method}", None)
            if not callable(self._solver):
                raise ValueError(f"This problem does not implement the {method.upper()} ROM solver.")
            hyper_data.apply_to(self.rom)
        self._rom_itr = 0
        self._fom = None
        self._fom_itr = 0

    # ----------------------------------------------------------- basis
    @property
    def V(self):
        return self.rom.V_sel

    def set_basis(self, V, train_ref=None):
        """Swap the basis (and reference); operators are rebuilt on next solve."""
        if self._hyper_data is not None:
            raise ValueError("Changing the basis requires retraining the hyper-reduced model.")
        self.rom.V_sel = np.asarray(V)
        self.rom.n_sel = self.rom.V_sel.shape[1]
        if train_ref is not None:
            self.rom.train_ref = train_ref
            self.rom.test_ref = train_ref
        self._rom_itr = 0

    # ----------------------------------------------------------- solves
    def rom_solve(self, mu, *, full_order=True):
        """Return ``(field, seconds)`` from the selected reduced solver.

        The time covers what is returned: with ``full_order=True`` it includes
        rebuilding the full field, as in ``run_rom_simulation``.
        """
        self.rom.cur_itr = self._rom_itr
        with _quiet(self.quiet):
            t0 = time.perf_counter()
            red = self._solver(cls=self.rom, param=np.asarray(mu))
            out = self.rom._online_solution(red, self._rom_itr) if full_order else np.asarray(red)
            dt = time.perf_counter() - t0
        self._rom_itr += 1
        return np.asarray(out), dt

    def rom_batch(self, params, *, full_order=True):
        """Solve many points; returns ``(fields, seconds_each)``."""
        res = [self.rom_solve(mu, full_order=full_order) for mu in params]
        return [r[0] for r in res], np.array([r[1] for r in res])

    @property
    def fom(self):
        if self._fom is None:
            with _quiet(self.quiet):
                if self._fom_sampling is None:
                    self._fom = self.master.fom_simulation(self._fom_snapshots)
                else:
                    self._fom = self.master.fom_simulation(len(self._fom_sampling[0]), sampling=self._fom_sampling)
        return self._fom

    def fom_solve(self, mu):
        """Return ``(field, seconds)`` from the problem's ``fom_solver``."""
        f = self.fom
        # Solvers may look up train_mask[cur_itr]. A query is not one of the offline samples, so the
        # index stays inside the mask and points at a sample that is not a training one.
        f.cur_itr, mask = self._fom_itr, getattr(f, "train_mask", None)
        if mask is not None:
            query_mask = np.array(mask, dtype=bool)
            if len(query_mask) < 2:
                query_mask = np.append(query_mask, False)
            f.cur_itr = min(self._fom_itr, len(query_mask) - 1)
            query_mask[f.cur_itr] = False
            f.train_mask = query_mask
        try:
            with _quiet(self.quiet):
                t0 = time.perf_counter()
                sol = f.fom_solver(cls=f, param=np.asarray(mu))
                dt = time.perf_counter() - t0
        finally:
            if mask is not None:
                f.train_mask = mask
        self._fom_itr += 1
        return np.asarray(sol), dt

    def verify(self, mu, *, rom_result=None, fom_result=None):
        """Solve FOM and ROM at ``mu``; return error (percent) and speed-up.

        The first call after a basis change assembles operators
        (``cur_itr == 0``). That one-off cost is reported as ``rom_setup_s`` /
        ``fom_setup_s`` and the timed solves are the repeat-query cost, which is
        what ``speedup`` compares.
        With a supplied ``rom_result`` (field and seconds), reuse that solve
        and time one full-model solve, including any operator setup.
        Supply ``fom_result`` to reuse an existing full-model field and timing.
        """
        setup = {}
        if rom_result is None:
            if self._rom_itr == 0:
                setup["rom_setup_s"] = self.rom_solve(mu)[1]
            if self._fom_itr == 0 and fom_result is None:
                setup["fom_setup_s"] = self.fom_solve(mu)[1]
            rom_result = self.rom_solve(mu)
        u_r, t_r = rom_result
        u_h, t_h = self.fom_solve(mu) if fom_result is None else fom_result
        if u_r.shape != u_h.shape:                       # the same field, transposed or with an axis of length 1
            if u_r.ndim == 2 and u_r.T.shape == u_h.shape:
                u_r = u_r.T
            elif np.squeeze(u_r).shape == np.squeeze(u_h).shape:
                u_r = u_r.reshape(u_h.shape)
            else:
                raise ValueError(f"the full-order field has shape {u_h.shape} but the reduced one has shape {u_r.shape}")
        absolute_error = float(np.linalg.norm(u_h - u_r))
        norm_fom = float(np.linalg.norm(u_h))
        err = 100.0 * absolute_error / norm_fom if norm_fom > 0 else np.nan
        return {"mu": np.asarray(mu), "rel_error_pct": err, "absolute_error": absolute_error, "fom_s": t_h, "rom_s": t_r, "speedup": t_h / t_r,
                **setup, "u_fom": u_h, "u_rom": u_r}


class ParameterDomain:
    """The sampled parameter box, from ``param_range`` saved in ``ROM_data``.

    ``check(mu)`` reports whether a query is inside the box, how far it is from the nearest training sample, and
    whether that is far compared with how densely the training samples cover the box (normalized units, box = [0, 1]^d).

    A parameter whose range is a single value (fixed) is inside only at that value (relative tolerance ``fixed_rtol``);
    it does not contribute to distances between points, since every sample shares it.

    A query is one value per parameter, ``(d,)``; several queries are the rows of ``(n, d)``. With one parameter a
    flat list is several queries. Any other shape raises ValueError.
    """

    def __init__(self, param_range, train_params=None, *, fixed_rtol=1e-9):
        r = np.asarray(param_range, dtype=float).reshape(-1, 2)
        self.lo, self.hi = r[:, 0], r[:, 1]
        self.fixed = ~(self.hi > self.lo)
        self.span = np.where(self.fixed, 1.0, self.hi - self.lo)
        self.fixed_rtol = float(fixed_rtol)
        self.train = None if train_params is None else self._norm(train_params)

    def _rows(self, mu):
        """``mu`` as an array with one row per query and one column per parameter."""
        m, d = np.asarray(mu, dtype=float), len(self.lo)
        if m.ndim == 0 or (m.ndim == 1 and d == 1):
            m = m.reshape(-1, 1)
        elif m.ndim == 1:
            m = m[None, :]
        if m.ndim != 2 or m.shape[1] != d:
            raise ValueError(f"expected {d} parameter value{'s' if d > 1 else ''} per query; got shape {np.shape(mu)}")
        return m

    def _norm(self, mu):
        m = self._rows(mu)
        z = (m - self.lo) / self.span
        return np.where(self.fixed, 0.0, z)                 # a fixed parameter adds nothing to distances

    def _fixed_offset(self, mu):
        """Relative distance of each fixed parameter from its value (0 within the tolerance)."""
        m = self._rows(mu)
        rel = np.abs(m - self.lo) / np.maximum(np.abs(self.lo), 1.0)
        return np.where(self.fixed & (rel > self.fixed_rtol), rel, 0.0)

    def outside_by(self, mu):
        """Normalized distance outside the box (0 inside), per query; a fixed parameter off its value counts."""
        z = self._norm(mu)
        d = np.maximum(0, -z) + np.maximum(0, z - 1)
        return np.linalg.norm(d + self._fixed_offset(mu), axis=1)

    def contains(self, mu, tol=1e-12):
        return self.outside_by(mu) <= tol

    def nearest_training(self, mu):
        if self.train is None:
            raise ValueError("pass train_params to use nearest_training")
        z = self._norm(mu)
        return np.min(np.linalg.norm(z[:, None, :] - self.train[None, :, :], axis=2), axis=1)

    def typical_spacing(self):
        """Median distance from a training sample to its nearest other training sample (normalized)."""
        if self.train is None or len(self.train) < 2:
            return None
        D = np.linalg.norm(self.train[:, None, :] - self.train[None, :, :], axis=2)
        np.fill_diagonal(D, np.inf)
        return float(np.median(D.min(axis=1)))

    def check(self, mu, *, warn=True, sparse_factor=2.0):
        mu = np.asarray(mu, dtype=float)
        if len(self._rows(mu)) != 1:
            raise ValueError("check() takes one query; use outside_by() or contains() for several")
        out = float(self.outside_by(mu)[0])
        info = {"inside": out == 0.0, "outside_by": out}
        if self.train is not None:
            near = float(self.nearest_training(mu)[0])
            spacing = self.typical_spacing()
            info["nearest_training"] = near
            info["typical_spacing"] = spacing
            # inside the box but far from every training sample: the ROM has seen nothing like this point
            info["sparse"] = bool(spacing is not None and near > sparse_factor * spacing)
        if warn and out > 0:
            warnings.warn(
                f"query {mu.tolist()} is outside the sampled range by {out:.3g} (normalized); "
                "the ROM is extrapolating",
                stacklevel=2,
            )
        elif warn and info.get("sparse"):
            warnings.warn(
                f"query {mu.tolist()} is inside the range but {info['nearest_training']:.3g} from the nearest training "
                f"sample (typical spacing {info['typical_spacing']:.3g}); the ROM is less reliable there",
                stacklevel=2,
            )
        return info


def stability_constant(K, free_dofs=None, *, symmetric=None):
    """Smallest singular value of ``K`` (restricted to ``free_dofs``).

    For a symmetric positive-definite ``K`` this is the smallest eigenvalue,
    found by shift-invert Lanczos. Otherwise it is the square root of the
    smallest eigenvalue of ``K^T K``, using one sparse LU of ``K``.
    This is a numerical estimate at one parameter value, not a verified lower bound: a bound built on it is
    an estimate, not a certificate. A verified lower bound (for example the successive constraint method, SCM)
    is needed before calling a residual bound certified. Its cost (a sparse factorization or eigen-solve per
    query) can exceed that of the full-order solve; measure it before relying on it online.
    """
    A = sp.csr_matrix(K)
    if free_dofs is not None:
        idx = np.asarray(free_dofs)
        A = A[idx][:, idx]
    n = A.shape[0]
    if n == 0:
        raise ValueError("no free degrees of freedom: the stability constant is undefined")
    if n <= 64:                                      # small systems: the exact smallest singular value (ARPACK needs n > k + 1)
        return float(np.linalg.svd(A.toarray(), compute_uv=False).min())
    if symmetric is None:
        symmetric = (A != A.T).nnz == 0              # eigsh assumes exact symmetry; nearly symmetric is not enough
    if symmetric:
        val = spla.eigsh(A.tocsc(), k=1, sigma=0, which="LM", return_eigenvectors=False)[0]
        return float(abs(val))
    lu = spla.splu(A.tocsc())
    op = spla.LinearOperator(A.shape, matvec=lambda x: lu.solve(lu.solve(x, trans="T")), dtype=float)
    lam = spla.eigsh(op, k=1, which="LM", return_eigenvectors=False)[0]
    return float(1.0 / np.sqrt(lam))


class ResidualIndicator:
    """Residual of the full-order linear system at a ROM solution.

    Parameters
    ----------
    operator : callable(mu) -> sparse matrix
        Full-order matrix ``K(mu)``.
    rhs : callable(mu) -> ndarray
        Full-order right-hand side ``f(mu)``.
    free_dofs : array_like of int, optional
        Rows and columns kept after Dirichlet condensation.
    alpha : float or callable(mu) -> float, optional
        Stability constant (smallest singular value of the condensed ``K``).
        When given, ``bound = ||r|| / alpha`` estimates an upper bound on ``||u - u_r||`` over the free dofs.
        It is rigorous only when ``alpha`` is a verified lower bound of the smallest singular value; the value
        from ``stability_constant`` is a numerical estimate, so treat the bound as an estimate.
    """

    def __init__(self, operator, rhs, free_dofs=None, alpha=None):
        self.operator, self.rhs, self.free, self.alpha = operator, rhs, free_dofs, alpha

    def __call__(self, mu, u_rom):
        K = self.operator(mu)
        f = np.asarray(self.rhs(mu), dtype=float).ravel()
        u = np.asarray(u_rom, dtype=float).ravel()
        r = f - K @ u
        if self.free is not None:
            r, f = r[self.free], f[self.free]
        res = float(np.linalg.norm(r))
        norm_f = float(np.linalg.norm(f))
        out = {"residual": res, "rel_residual": res / norm_f if norm_f > 0 else np.nan}
        if self.alpha is not None:
            try:
                a = float(self.alpha(mu) if callable(self.alpha) else self.alpha)
            except Exception as exc:                    # e.g. a singular operator fails in the sparse factorization
                out["bound_undefined"] = (f"the stability constant could not be computed ({type(exc).__name__}: {exc}); "
                                          "the condensed operator is probably singular, so no residual bound exists")
                return out
            if not (np.isfinite(a) and a > 0):          # singular or invalid: no bound, and say why (never res/0, never < 0)
                out["bound_undefined"] = (f"the stability constant is {a:g}: the condensed operator is singular or the "
                                          "value is invalid, so no residual bound exists")
                return out
            bound = res / a
            norm_u = np.linalg.norm(u if self.free is None else u[self.free])
            out["bound"] = bound
            # ||e||/||u|| <= bound / (||u_r|| - bound) since ||u|| >= ||u_r|| - ||e||
            out["rel_bound_pct"] = 100.0 * bound / (norm_u - bound) if norm_u > bound else np.inf
            if not np.isfinite(out["rel_bound_pct"]):
                out["bound_undefined"] = "The estimated bound gives no positive lower limit for the full solution norm."
        return out


def hierarchical_indicator(u_fine, u_coarse):
    """Relative difference (percent) between ROM solutions on nested bases.

    With ``u_fine`` from ``n`` modes and ``u_coarse`` from fewer, this
    estimates the error of the coarse model; it is cheap and needs no
    access to the full-order operators.
    """
    a, b = np.asarray(u_fine, float).ravel(), np.asarray(u_coarse, float).ravel()
    return 100.0 * np.linalg.norm(a - b) / max(np.linalg.norm(a), 1e-300)


__all__ = ["ParameterDomain", "ResidualIndicator", "RomQuery", "hierarchical_indicator", "stability_constant"]
