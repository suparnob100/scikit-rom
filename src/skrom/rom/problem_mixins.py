"""Reduced-order and hyper-reduced solvers for Problem classes, as mixins.

TL;DR
-----
Add a mixin to the bases of a ``Problem`` subclass and supply the hooks it lists: the class then has the Galerkin
ROM with Dirichlet lifting, or the ECSW / ECM (and DEIM) hyper-reduced ROM, that scikit-rom Studio uses. Studio's
generated ``problem_def.py`` files inherit these same classes, so a hand-written problem and a Studio study share
one implementation.

Mixins
------
``LiftedGalerkinROM``
    Stationary nonlinear Galerkin ROM, Newton on the reduced residual. The trial space keeps the Dirichlet values of
    every run (``dirichlet_split``), the test space is the basis with its Dirichlet rows set to zero.
``SampledResidualHyperROM``
    Stationary ECSW / ECM on the residual, or on its nonlinear part with the linear rest projected exactly; DEIM on
    a separate term. Use with ``LiftedGalerkinROM``.
``EnergyECMHyperROM``
    Stationary ECM on an energy (scikit-fem ``NonlinearForm``). Use with ``LiftedGalerkinROM``.
``StepResidualHyperROM``
    First-order time stepping (implicit Euler / theta): ECSW / ECM on the step residual, the linear rest and the
    mass correction projected once.
``SecondOrderHyperROM``
    Second-order dynamics (generalized-alpha): ECSW / ECM on the static residual, its linear rest projected exactly.

Hooks (supplied by the problem class)
-------------------------------------
All mixins: ``basis``, ``free_dofs``, ``dirichlet_boundary_dofs``, ``_setup()`` (assembles forms once),
``R`` / ``J`` (residual LinearForm and its Jacobian BilinearForm), ``R_nonlinear`` / ``J_nonlinear`` and
``R_rest`` / ``J_rest`` from ``skrom.rom.linear_part.split_forms`` (``None`` when the residual is not split).

``LiftedGalerkinROM``: ``dirichlet_vector(param)``, ``tangent_residual(u, param) -> (K, R)``,
``fom_residual(u, param)``, ``fom_jacobian(u, param)``, ``has_nonlinear_boundary_forms``, and the class attributes
``rom_start_mode`` ("reference" or "nearest") and ``rom_newton_options`` (keyword arguments of
``solve_rom_newton``).

``SampledResidualHyperROM``: ``assemble_kwargs(field, param)`` (form keywords of a state interpolated on a basis)
and, for DEIM, ``deim_form()`` returning the LinearForm DEIM was trained on.

``EnergyECMHyperROM``: ``E`` (the energy NonlinearForm) and ``form_kwargs(param)``.

``StepResidualHyperROM``: ``fields(basis, u, uprev, param, step)``, ``assemble_step(form, boundary_forms, u,
uprev, param, step)``, ``_boundary_sum(forms, u, uprev, param, step)``, ``boundary_residuals`` /
``boundary_jacobians``, ``mass_correction`` (sparse matrix or None), ``_rom_setup(cls)`` (sets ``Uf``, ``gram_f``,
``u_ref``), ``_start(param) -> (a0, u0)``, ``_state(a)``, and the class attributes ``n_time_states``,
``step_newton_tol``, ``step_newton_maxit``.

``SecondOrderHyperROM``: ``fields(basis, u, param, t)``, ``_rom_setup(cls)``, ``_coords(H)``,
``_start(param) -> (q0, qdot0)``, ``_state(q)``, ``_reduced_mass(param, K0) -> (M_r, C_r)``, and the class
attributes ``n_time_states``, ``time_grid``, ``gen_alpha_rho_inf``, ``rayleigh_coefficients`` (mass, stiffness),
``step_newton_rtol``, ``step_newton_maxit``.

The trained hyper-reduction comes in as ``cls.hyperreduction_data`` (a ``HyperReductionData``), the basis as
``cls.V_sel`` and its reference as ``cls.train_ref``, as the ROM drivers in ``skrom.problem_classes`` pass them.
"""

from __future__ import annotations

import numpy as np
from skfem import LinearForm, asm

from .hyperreduction import (
    create_hyperreduced_bilinear_form,
    create_hyperreduced_linear_form,
    create_hyperreduced_nonlinear_form,
)
from .linear_form_rom import LinearFormROM
from .linear_part import linear_rest_columns, linear_rest_operator
from .rom_utils import reconstruct_solution

__all__ = [
    "dirichlet_split",
    "LiftedGalerkinROM",
    "SampledResidualHyperROM",
    "EnergyECMHyperROM",
    "StepResidualHyperROM",
    "SecondOrderHyperROM",
]


def dirichlet_split(V, D, rtol=1e-6):
    """Reduced coordinates seen from the Dirichlet dofs.

    With ``C = V[D]``, return ``(Z, C^+)``: ``Z`` spans the coordinates that leave the fixed values alone
    (``C Z = 0``) and ``C^+`` maps fixed values to coordinates. ``(None, None)`` when ``C = 0``, the usual case:
    every training run has the same Dirichlet values and the centering removes them.

    The SVD leaves round-off of about ``eps * s_1 / s_r`` on rows that are zero in every centred snapshot, which
    reaches 1e-7 for a basis truncated at 1e-10; a Dirichlet value that really varies between runs gives entries of
    order 1e-3 or more. ``C`` therefore counts as zero below ``rtol`` (relative to the largest column norm of V).
    """
    V = np.asarray(V, dtype=float)
    C = V[np.asarray(D, dtype=np.intp)]
    if not C.size:
        return None, None
    P, s, Qt = np.linalg.svd(C, full_matrices=C.shape[0] < C.shape[1])
    k = int(np.sum(s > rtol * max(float(np.linalg.norm(V, axis=0).max()), 1e-300)))
    if k == 0:
        return None, None
    return Qt[k:].T, (Qt[:k].T / s[:k]) @ P[:, :k].T


class LiftedGalerkinROM:
    """Stationary nonlinear Galerkin ROM with Dirichlet lifting (see the module docstring for the hooks)."""

    rom_start_mode = "reference"         # "reference" (zero reduced coordinates) or "nearest" training snapshot
    rom_newton_options = {}

    def _rom_setup(self, cls):
        self._setup()
        self.U = np.asarray(cls.V_sel, dtype=float)
        ref = np.asarray(cls.train_ref, dtype=float)
        self.u_ref = ref.reshape(-1, ref.shape[-1])[0] if ref.ndim > 1 else ref
        self.gram = self.U.T @ self.U
        self.split = dirichlet_split(self.U, self.dirichlet_boundary_dofs)
        Z = self.split[0]
        self.UZ = self.U if Z is None else self.U @ Z          # trial directions that keep the Dirichlet values
        self.WZ = self.UZ.copy()
        self.WZ[self.dirichlet_boundary_dofs] = 0.0           # test directions: the free-dof equations
        self.train_states = np.asarray(cls.fos_solutions)[np.asarray(cls.train_mask, bool)]
        self.train_params = np.asarray(cls.param_list)[np.asarray(cls.train_mask, bool)]

    def _lift(self, param):
        """Reduced space of this mu: a = a_D + Z b, u = u_lift + UZ b, with the Dirichlet values of mu in u_lift."""
        Z, Cp = self.split
        if Z is None:
            self.aD, self.u_lift = np.zeros(self.U.shape[1]), self.u_ref
            return
        D = self.dirichlet_boundary_dofs
        self.aD = Cp @ (self.dirichlet_vector(param)[D] - self.u_ref[D])
        self.u_lift = self.u_ref + self.U @ self.aD

    def _coordinates(self, b):
        Z = self.split[0]
        return np.asarray(b) if Z is None else self.aD + Z @ np.asarray(b)

    def rom_start(self, param):
        """Start of the reduced Newton (in the b coordinates of _lift)."""
        a = np.zeros(self.U.shape[1])
        if self.rom_start_mode == "nearest":     # least-squares coordinates: exact for any full-rank basis
            i = int(np.argmin(np.linalg.norm(self.train_params - np.asarray(param, float), axis=1)))
            a = np.linalg.solve(self.gram, self.U.T @ (self.train_states[i] - self.u_ref))
        Z = self.split[0]
        return a if Z is None else Z.T @ (a - self.aD)

    def reduced_operators(self, b, param):
        u = self.u_lift + self.UZ @ b
        K, R = self.tangent_residual(u, param)
        return self.WZ.T @ (K @ self.UZ), self.WZ.T @ np.asarray(R)

    def reduced_residual(self, b, param):
        return self.WZ.T @ np.asarray(self.fom_residual(self.u_lift + self.UZ @ b, param))

    def rom_solver(self, cls, param):
        from skrom.utils import solve_rom_newton

        if cls.cur_itr == 0 or not hasattr(self, "U"):
            self._rom_setup(cls)
        self._lift(param)
        b = solve_rom_newton(self.reduced_operators, self.rom_start(param), param,
                             residual_fn=self.reduced_residual, **self.rom_newton_options)
        return self._coordinates(b)

    def _hyper_solve(self, cls, param, method):
        from skrom.utils import solve_rom_newton

        if self.has_nonlinear_boundary_forms:
            raise ValueError("Hyper-reduction currently supports nonlinear volume forms only.")
        if cls.cur_itr == 0 or getattr(self, "_hyper_ready", None) != method:
            self._hyper_setup(cls, method)
            self._hyper_ready = method
        if self.split[0] is not None:
            raise ValueError("Hyper-reduction needs Dirichlet values that are the same in every run, with the basis "
                             "centred on them (mean centering); use the Galerkin ROM for this study.")
        self._lift(param)
        return solve_rom_newton(self.hyper_operators, self.rom_start(param), param,
                                residual_fn=self.hyper_residual, **self.rom_newton_options)


class EnergyECMHyperROM:
    """Stationary ECM on an energy form (see the module docstring for the hooks)."""

    def _hyper_setup(self, cls, method):
        self._rom_setup(cls)
        self.energy_ecm = create_hyperreduced_nonlinear_form(self.E, cls.hyperreduction_data, self.basis, self.U,
                                                             free_dofs=self.free_dofs)

    def hyper_operators(self, a, param):
        kw = self.form_kwargs(param)
        return self.energy_ecm.assemble(reconstruct_solution(a, self.U, self.u_ref), **kw)

    def hyper_residual(self, a, param):
        return self.energy_ecm.residual(reconstruct_solution(a, self.U, self.u_ref), **self.form_kwargs(param))


class SampledResidualHyperROM:
    """Stationary ECSW / ECM on the (nonlinear part of the) residual, DEIM on a separate term (see the module
    docstring for the hooks)."""

    def deim_form(self):
        raise NotImplementedError("DEIM needs deim_form(): the LinearForm it was trained on.")

    def _hyper_setup(self, cls, method):
        self._rom_setup(cls)
        data = cls.hyperreduction_data
        self.hyper_method = method
        if method == "deim":
            # DEIM was trained on the DEIM term alone (fom_rhs): interpolate that term, project the rest exactly
            deim_term = self.deim_form()
            self.deim_hyper_red = create_hyperreduced_linear_form(deim_term, data, self.basis, self.U, free_dofs=self.free_dofs)
            self.R_rest = LinearForm(lambda v, w: self.R.form(v, w) - deim_term.form(v, w))
            self.W = self.U.copy()
            self.W[self.dirichlet_boundary_dofs] = 0.0
            return
        # ECSW / ECM sample the nonlinear part of R when the problem separates it, else all of R
        S, JS = (self.R, self.J) if self.R_nonlinear is None else (self.R_nonlinear, self.J_nonlinear)
        self.residual_hyper_red = create_hyperreduced_linear_form(S, data, self.basis, self.U, free_dofs=self.free_dofs)
        self.jac_hyper_red = create_hyperreduced_bilinear_form(JS, data, self.basis, self.U, free_dofs=self.free_dofs)
        self.exact_jacobian = None
        if self.R_nonlinear is not None:
            K = linear_rest_operator(self.rest_residual, self.rest_jacobian, self.u_ref,
                                     [(self.train_params[0],), (self.train_params[-1],)],
                                     full=(self.fom_residual, self.fom_jacobian))
            self.exact_jacobian = self.WZ.T @ (K @ self.UZ)

    def rest_residual(self, u, param):
        """R minus its nonlinear part, assembled on the whole mesh."""
        return asm(self.R_rest, self.basis, **self.assemble_kwargs(self.basis.interpolate(u), param))

    def rest_jacobian(self, u, param):
        return asm(self.J_rest, self.basis, **self.assemble_kwargs(self.basis.interpolate(u), param))

    def _exact_part(self, param):
        """Projected rest of R at u_ref for this mu (one assembly per mu): the rest is linear, so with the reduced
        operator it is exact for every state."""
        if self.exact_jacobian is not None and getattr(self, "_exact_key", None) != tuple(np.ravel(param)):
            self.exact_rhs = self.WZ.T @ np.asarray(self.rest_residual(self.u_ref, param))
            self._exact_key = tuple(np.ravel(param))

    def _hyper_kwargs(self, a, param):
        u = reconstruct_solution(a, self.U, self.u_ref)
        return self.assemble_kwargs(self.residual_hyper_red.ubasis_rom.interpolate(u), param)

    def _deim_residual(self, u, param):
        rest = self.W.T @ np.asarray(asm(self.R_rest, self.basis, **self.assemble_kwargs(self.basis.interpolate(u), param)))
        kw = self.assemble_kwargs(self.deim_hyper_red.ubasis_rom.interpolate(u), param)
        return rest + self.deim_hyper_red.assemble(**kw)

    def hyper_operators(self, a, param):
        if self.hyper_method == "deim":     # Newton tangent: the exact reduced Jacobian
            u = reconstruct_solution(a, self.U, self.u_ref)
            return self.W.T @ (self.fom_jacobian(u, param) @ self.U), self._deim_residual(u, param)
        kw = self._hyper_kwargs(a, param)
        K, r = self.jac_hyper_red.assemble(**kw), self.residual_hyper_red.assemble(**kw)
        if self.exact_jacobian is None:
            return K, r
        self._exact_part(param)
        return K + self.exact_jacobian, r + self.exact_rhs + self.exact_jacobian @ a

    def hyper_residual(self, a, param):
        if self.hyper_method == "deim":
            return self._deim_residual(reconstruct_solution(a, self.U, self.u_ref), param)
        r = self.residual_hyper_red.assemble(**self._hyper_kwargs(a, param))
        if self.exact_jacobian is None:
            return r
        self._exact_part(param)
        return r + self.exact_rhs + self.exact_jacobian @ a


class StepResidualHyperROM:
    """First-order time stepping: ECSW / ECM on the step residual R(u_n; u_(n-1), mu, t_n), or on its nonlinear
    part with the linear rest projected once (see the module docstring for the hooks)."""

    supports_volume_hyper = True        # ECSW / ECM on the volume step residual (hyper_training_blocks)

    def _sampled_forms(self):
        """The forms ECSW / ECM sample: the nonlinear part of R when the problem separates it, else all of R."""
        self._setup()
        return (self.R, self.J) if self.R_nonlinear is None else (self.R_nonlinear, self.J_nonlinear)

    def _coords(self, H):
        """Least-squares reduced coordinates of full states (rows), on the free dofs."""
        free = self.free_dofs
        return np.linalg.solve(self.gram_f, self.Uf.T @ (np.asarray(H)[:, free] - self.u_ref[free]).T).T

    def hyper_training_blocks(self, method, V, ref, histories, params, stride=1):
        """Training rows of ECSW (per element) or ECM (per quadrature point), one block per run: the contributions of
        the sampled form, projected on the basis, at the step states of every stride-th step. The states are the
        projections of the full-model states, as the reduced solver sees them."""
        NT = self.n_time_states

        class _Basis:
            V_sel, train_ref = V, ref
        self._rom_setup(_Basis)
        form = LinearFormROM(self._sampled_forms()[0], self.basis, self.Uf, free_dofs=self.free_dofs)
        free = self.free_dofs
        for H, param in zip(histories, params):
            H = np.asarray(H, dtype=float).reshape(NT, -1)
            P = H.copy()
            P[:, free] = self.u_ref[free] + self._coords(H) @ self.Uf.T
            rows = []
            for n in range(1, NT, max(1, int(stride))):
                kw = self.fields(self.basis, P[n], P[n - 1], param, n)
                q = form.hyperreduction_ecm(**kw) if method == "ecm" else form.hyperreduction(**kw)
                rows.append(np.asarray(q).T)
            yield np.concatenate(rows, axis=0)

    def _rest_residual(self, u, uprev, param, step):
        return asm(self.R_rest, self.basis, **self.fields(self.basis, u, uprev, param, step))

    def _volume_hyper_setup(self, cls):
        """Sampled forms on the active elements and the projected linear rest (built once per trained model)."""
        self._rom_setup(cls)
        data = cls.hyperreduction_data
        S, JS = self._sampled_forms()
        free, Uf = self.free_dofs, self.Uf
        self.hv_R = create_hyperreduced_linear_form(S, data, self.basis, Uf, free_dofs=free)
        self.hv_J = create_hyperreduced_bilinear_form(JS, data, self.basis, Uf, free_dofs=free)
        self.hv_dofs = np.unique(np.asarray(self.hv_R.ubasis_rom.element_dofs))
        Vfull = np.zeros((self.basis.N, Uf.shape[1]))
        Vfull[free] = Uf
        self.hv_V = Vfull[self.hv_dofs]
        r = Uf.shape[1]
        A, B = np.zeros((r, r)), np.zeros((r, r))
        if self.mass_correction is not None:
            Mr = Uf.T @ (self.mass_correction.tocsr()[free][:, free] @ Uf)
            A, B = A + Mr, B - Mr
        self.hv_mass = (A, B)
        self.hv_Vfull = Vfull
        self.hv_rest = self.R_rest is not None
        self.hv_rest_per_run = False
        if self.hv_rest:
            tp = np.asarray(cls.param_list)[np.asarray(cls.train_mask, bool)]
            first = self._rest_operators(tp[0])
            last = self._rest_operators(tp[-1])
            # a rest whose operators change with mu (e.g. a parameter in a linear coefficient) is rebuilt once per run
            self.hv_rest_per_run = any(np.abs(x - y).max() > 1e-8 * max(np.abs(y).max(), 1e-300)
                                       for x, y in zip(first, last))
            self._rest_cache = (tuple(np.ravel(tp[0])), first)
        self._hv_data = data

    def _rest_operators(self, mu):
        """Projected operators (A, B) of the linear rest at mu: R_rest(u, uprev) = c + A a + B a_prev. Checked to be
        linear in u and uprev and the same at the first and the last time step (one Jacobian assembly and one
        residual assembly per reduced mode)."""
        NT = self.n_time_states
        free, Uf, Vfull, u0 = self.free_dofs, self.Uf, self.hv_Vfull, self.u_ref
        cases = [(mu, 1), (mu, NT - 1)]
        K = linear_rest_operator(lambda u, p, n: self._rest_residual(u, u0, p, n),
                                 lambda u, p, n: asm(self.J_rest, self.basis, **self.fields(self.basis, u, u0, p, n)),
                                 u0, cases, full=(lambda u, p, n: self.assemble_step(self.R, (), u, u0, p, n),
                                                  lambda u, p, n: self.assemble_step(self.J, (), u, u0, p, n)))
        A = Uf.T @ (K[free][:, free] @ Uf)
        B = linear_rest_columns(lambda x, p, n: self._rest_residual(u0, x, p, n), u0, Vfull, cases,
                                project=lambda v: Uf.T @ np.asarray(v)[free],
                                full=lambda x, p, n: self.assemble_step(self.R, (), u0, x, p, n))
        c1 = Uf.T @ np.asarray(self._rest_residual(u0, u0, mu, 1))[free]
        cN = Uf.T @ np.asarray(self._rest_residual(u0, u0, mu, NT - 1))[free]
        c_full = Uf.T @ np.asarray(self.assemble_step(self.R, (), u0, u0, mu, 1))[free]
        if np.linalg.norm(c1 - cN) > max(1e-8 * np.linalg.norm(c1), 1e-10 * np.linalg.norm(c_full), 1e-300):
            raise ValueError("The rest of the residual (R minus its nonlinear part) changes with time: move the "
                             "time-dependent terms (sources, loads) into the nonlinear part.")
        return A, B

    def _step_operators(self, param):
        """(A, B) of this run: mass correction plus the linear rest (rebuilt per run when it depends on mu)."""
        A, B = self.hv_mass
        if self.hv_rest:
            key = tuple(np.ravel(param))
            if self.hv_rest_per_run and self._rest_cache[0] != key:
                self._rest_cache = (key, self._rest_operators(param))
            Ar, Br = self._rest_cache[1]
            A, B = A + Ar, B + Br
        return A, B

    def _partial(self, buf, a):
        """A full-length state with values only at the dofs of the sampled elements (all the sampled forms read)."""
        buf[self.hv_dofs] = self.hv_base + self.hv_V @ a
        return buf

    def _volume_hyper_solve(self, cls, param):
        NT, TOL, MAXIT = self.n_time_states, self.step_newton_tol, self.step_newton_maxit
        if getattr(self, "_hv_data", None) is not cls.hyperreduction_data:
            self._volume_hyper_setup(cls)
        free, Uf = self.free_dofs, self.Uf
        a, _ = self._start(param)
        base = self._state(np.zeros_like(a))
        self.hv_base = base[self.hv_dofs]
        c = np.zeros(Uf.shape[1])
        if self.hv_rest:                    # the constant of the rest at this mu: one assembly per run
            c = Uf.T @ np.asarray(self._rest_residual(base, base, param, 1))[free]
        hv_A, hv_B = self._step_operators(param)
        active = self.hv_R.ubasis_rom
        bu, bp = np.zeros(self.basis.N), np.zeros(self.basis.N)
        hist = np.zeros((NT, Uf.shape[1]))
        hist[0] = a
        for step in range(1, NT):
            a_prev = hist[step - 1]
            prev = self._partial(bp, a_prev)
            c_step = c + hv_B @ a_prev
            for it in range(MAXIT + 1):
                kw = self.fields(active, self._partial(bu, a), prev, param, step)
                rr = self.hv_R.assemble(**kw) + c_step + hv_A @ a
                if self.boundary_residuals:     # boundary terms: assembled on their facets and projected
                    u, up = self._state(a), self._state(a_prev)
                    rr = rr + Uf.T @ np.asarray(self._boundary_sum(self.boundary_residuals, u, up, param, step))[free]
                if np.linalg.norm(rr) < TOL:
                    break
                if it == MAXIT:
                    raise RuntimeError(f"hyper-reduced Newton did not converge at step {step}")
                tangent = self.hv_J.assemble(**kw) + hv_A
                if self.boundary_jacobians:
                    Jb = self._boundary_sum(self.boundary_jacobians, u, up, param, step)
                    tangent = tangent + Uf.T @ (Jb.tocsr()[free][:, free] @ Uf)
                a = a + np.linalg.solve(tangent, -rr)
            hist[step] = a
        return hist.T

    def hyper_rom_solver_ecsw(self, cls, param):
        return self._volume_hyper_solve(cls, param)

    def hyper_rom_solver_ecm(self, cls, param):
        return self._volume_hyper_solve(cls, param)


class SecondOrderHyperROM:
    """Second-order dynamics (generalized-alpha): ECSW / ECM on the static residual r, or on its nonlinear part with
    the linear rest projected exactly (see the module docstring for the hooks)."""

    supports_volume_hyper = True        # ECSW / ECM on the static residual r (hyper_training_blocks)

    def _sampled_forms(self):
        """The forms ECSW / ECM sample: the nonlinear part of r when the problem separates it, else all of r."""
        self._setup()
        return (self.R, self.J) if self.R_nonlinear is None else (self.R_nonlinear, self.J_nonlinear)

    def hyper_training_blocks(self, method, V, ref, histories, params, stride=1):
        """Training rows of ECSW (per element) or ECM (per quadrature point), one block per run: the contributions of
        the sampled form, projected on the basis, at the projected states of every stride-th time step."""
        NT, TIMES = self.n_time_states, self.time_grid

        class _Basis:
            V_sel, train_ref = V, ref
        self._rom_setup(_Basis)
        form = LinearFormROM(self._sampled_forms()[0], self.basis, self.Uf, free_dofs=self.free_dofs)
        free = self.free_dofs
        for H, param in zip(histories, params):
            H = np.asarray(H, dtype=float).reshape(NT, -1)
            P = H.copy()
            P[:, free] = self.u_ref[free] + self._coords(H) @ self.Uf.T
            rows = []
            for n in range(0, NT, max(1, int(stride))):
                kw = self.fields(self.basis, P[n], param, TIMES[n])
                q = form.hyperreduction_ecm(**kw) if method == "ecm" else form.hyperreduction(**kw)
                rows.append(np.asarray(q).T)
            yield np.concatenate(rows, axis=0)

    def _rest(self, u, param, t):
        return asm(self.R_rest, self.basis, **self.fields(self.basis, u, param, t))

    def _rest_jacobian(self, u, param, t):
        return asm(self.J_rest, self.basis, **self.fields(self.basis, u, param, t))

    def _volume_hyper_setup(self, cls):
        """Sampled forms on the active elements; checks once that the rest of r is linear and fixed in time."""
        TIMES = self.time_grid
        self._rom_setup(cls)
        data = cls.hyperreduction_data
        S, JS = self._sampled_forms()
        free, Uf = self.free_dofs, self.Uf
        self.hv_R = create_hyperreduced_linear_form(S, data, self.basis, Uf, free_dofs=free)
        self.hv_J = create_hyperreduced_bilinear_form(JS, data, self.basis, Uf, free_dofs=free)
        self.hv_dofs = np.unique(np.asarray(self.hv_R.ubasis_rom.element_dofs))
        Vfull = np.zeros((self.basis.N, Uf.shape[1]))
        Vfull[free] = Uf
        self.hv_V = Vfull[self.hv_dofs]
        if self.R_rest is not None:
            mu = np.asarray(cls.param_list)[np.asarray(cls.train_mask, bool)][0]
            full = (lambda u, t: asm(self.R, self.basis, **self.fields(self.basis, u, mu, t)),
                    lambda u, t: asm(self.J, self.basis, **self.fields(self.basis, u, mu, t)))
            linear_rest_operator(lambda u, t: self._rest(u, mu, t), lambda u, t: self._rest_jacobian(u, mu, t),
                                 self.u_ref, [(TIMES[0],), (TIMES[-1],)], full=full)
        self._hv_data = data

    def _partial(self, buf, q):
        """A full-length state with values only at the dofs of the sampled elements (all the sampled forms read)."""
        buf[self.hv_dofs] = self.hv_base + self.hv_V @ q
        return buf

    def _volume_hyper_solve(self, cls, param):
        from skrom.utils.dynamics.integrators import generalized_alpha_nonlinear

        TIMES = self.time_grid
        if getattr(self, "_hv_data", None) is not cls.hyperreduction_data:
            self._volume_hyper_setup(cls)
        free, Uf = self.free_dofs, self.Uf
        r = Uf.shape[1]
        q0, qd0 = self._start(param)
        base = self._state(np.zeros(r))
        self.hv_base = base[self.hv_dofs]
        Kr, c = np.zeros((r, r)), np.zeros(r)
        if self.R_rest is not None:     # the linear rest of r at this mu, projected exactly: two assemblies per run
            Kr = Uf.T @ (self._rest_jacobian(base, param, TIMES[0]).tocsr()[free][:, free] @ Uf)
            c = Uf.T @ np.asarray(self._rest(base, param, TIMES[0]))[free]
        active = self.hv_R.ubasis_rom
        buf = np.zeros(self.basis.N)
        kw = lambda q, t: self.fields(active, self._partial(buf, q), param, t)
        residual = lambda q, t: self.hv_R.assemble(**kw(q, t)) + c + Kr @ q
        tangent = lambda q, t: self.hv_J.assemble(**kw(q, t)) + Kr
        Mr, Cr = self._reduced_mass(param, tangent(q0, TIMES[0]) if self.rayleigh_coefficients[1] else None)
        X, _, _ = generalized_alpha_nonlinear(Mr, Cr, residual, tangent, q0, qd0, TIMES,
                                              rho_inf=self.gen_alpha_rho_inf, rtol=self.step_newton_rtol,
                                              maxit=self.step_newton_maxit)
        return X.T

    def hyper_rom_solver_ecsw(self, cls, param):
        return self._volume_hyper_solve(cls, param)

    def hyper_rom_solver_ecm(self, cls, param):
        return self._volume_hyper_solve(cls, param)

    def hyper_rom_solver_gnat(self, *args, **kwargs):
        raise NotImplementedError("GNAT is not set up for second-order dynamics; use ECSW or ECM.")
