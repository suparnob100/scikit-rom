"""Problem definition for Von Karman beam: large-amplitude vibration (written by scikit-rom studio from von_karman_beam.study.json)."""
import os

import numpy as np
from scipy.sparse.linalg import spsolve
from skfem import asm
from skrom.fom.fem_utils import load_domain, petsc_solve_csr  # noqa: F401
from skrom.problem_classes.masterclass import register_problem, Problem
from skrom.rom import create_hyperreduced_bilinear_form, create_hyperreduced_linear_form
from skrom.rom.linear_form_rom import LinearFormROM
from skrom.rom.linear_part import difference_form, linear_rest_operator, split_forms, state_kwargs
from skrom.utils.dynamics.integrators import generalized_alpha_nonlinear, generalized_alpha_parameters
from properties import *  # noqa: F401,F403

PROBLEM_NAME = os.path.basename(os.path.dirname(__file__))
PARAMETER_NAMES = ['h']
T_END = 3.0
DT = 0.02
NT = 151                       # stored states, t = 0 included
TIMES = np.arange(NT) * DT
RHO_INF = 0.8                 # generalized-alpha: 1 = trapezoidal rule, < 1 damps the highest frequencies
RTOL = 1e-09                    # Newton: step residual below RTOL x its largest part
MAXIT = 25
RAYLEIGH = (0.0, 0.0)          # C = a M + b K(u0), K the tangent at the initial state
NEWTON_LINEAR = {}
FIELDS = ['u', 'w', 'th']                       # several unknowns: one keyword per field


@register_problem(PROBLEM_NAME)
class StudioProblem(Problem):
    """Von Karman beam: large-amplitude vibration (second order in time, nonlinear: generalized-alpha with Newton per step)."""

    has_nonlinear_boundary_forms = False
    supports_gnat = False
    supports_boundary_cubature = False
    supports_volume_hyper = True        # ECSW / ECM on the static residual r (hyper_training_blocks)

    def domain(self):
        from domain import domain_
        return domain_()

    def bilinear_forms(self):
        import bilinear_forms
        return bilinear_forms.FORMS

    def linear_forms(self):
        import linear_forms
        return linear_forms.FORMS

    def properties(self):
        return []

    def parameters(self, n_samples):
        from params import parameters
        return parameters(n_samples)

    def params(self, param):
        return dict(zip(PARAMETER_NAMES, np.asarray(param, dtype=float).ravel().tolist()))

    def form_kwargs(self, param):
        kw = self.params(param)

        return kw

    def fields(self, basis, u, param, t):
        kw = self.form_kwargs(param)
        kw["t"] = float(t)
        kw.update(state_kwargs(basis, u, FIELDS))
        return kw

    def dirichlet_vector(self, param, lf=1.0):
        p = self.params(param)
        u = self.basis.zeros()
        u[self.dirichlet_sets[0]] = 0.0
        return u

    def initial_vector(self, param):
        p = self.params(param)
        u = np.zeros(self.basis.N)
        parts = self.basis.split_indices()
        x = self.basis.doflocs[:, parts[0]]
        u[parts[0]] = np.broadcast_to(np.asarray(0.0, dtype=float), (parts[0].size,))   # u
        x = self.basis.doflocs[:, parts[1]]
        u[parts[1]] = np.broadcast_to(np.asarray(0.0, dtype=float), (parts[1].size,))   # w
        x = self.basis.doflocs[:, parts[2]]
        u[parts[2]] = np.broadcast_to(np.asarray(0.0, dtype=float), (parts[2].size,))   # th
        D = self.dirichlet_boundary_dofs
        u[D] = self.dirichlet_vector(param)[D]
        return u

    def initial_velocity(self, param):
        p = self.params(param)
        u = np.zeros(self.basis.N)
        parts = self.basis.split_indices()
        x = self.basis.doflocs[:, parts[0]]
        u[parts[0]] = np.broadcast_to(np.asarray(0.0, dtype=float), (parts[0].size,))   # u
        x = self.basis.doflocs[:, parts[1]]
        u[parts[1]] = np.broadcast_to(np.asarray(2.0 * np.pi * A0 * 0.5 * (1.0 - np.cos(2.0 * np.pi * x[0] / L)), dtype=float), (parts[1].size,))   # w
        x = self.basis.doflocs[:, parts[2]]
        u[parts[2]] = np.broadcast_to(np.asarray(2.0 * np.pi * A0 * 0.5 * (2.0 * np.pi / L) * np.sin(2.0 * np.pi * x[0] / L), dtype=float), (parts[2].size,))   # th
        u[self.dirichlet_boundary_dofs] = 0.0          # Dirichlet values are fixed in time
        return u

    def _setup(self):
        if not hasattr(self, "free_dofs"):
            load_domain(self)
            import bilinear_forms, linear_forms
            self.R, self.J, self.mass_form = linear_forms.R, bilinear_forms.J, bilinear_forms.MASS
            self.R_nonlinear, self.J_nonlinear, self.R_rest, self.J_rest = split_forms(
                self.R, self.J, getattr(linear_forms, "R_nonlinear", None), getattr(bilinear_forms, "J_nonlinear", None))
            self.load_form = getattr(linear_forms, "LOAD", None)
            if self.load_form is not None:      # r(u) - f(t); the load changes with t, so it is sampled with r
                self.R = difference_form(self.R, self.load_form)
                if self.R_nonlinear is not None:
                    self.R_nonlinear = difference_form(self.R_nonlinear, self.load_form)
            self.free_dofs = np.asarray(self.free_dofs, dtype=np.intp)

    def mass_matrix(self, param):
        return asm(self.mass_form, self.basis, **self.form_kwargs(param)).tocsr()

    def _damping(self, M, K0):
        a, b = RAYLEIGH
        if not a and not b:
            return None
        return a * M + (b * K0 if b else 0.0 * M)

    def energy_terms(self, param):
        """Damping matrix and load history of a run, for skrom.workflow.energy_closure (energy dissipated by C,
        work input by f). C is None for an undamped study, the load None for a study without one."""
        self._setup()
        u0 = self.initial_vector(param)
        M = self.mass_matrix(param)
        K0 = asm(self.J, self.basis, **self.fields(self.basis, u0, param, TIMES[0])).tocsr() if RAYLEIGH[1] else None
        F = None
        if self.load_form is not None:
            F = np.stack([np.asarray(asm(self.load_form, self.basis, **self.fields(self.basis, u0, param, t)))
                          for t in TIMES])
        return self._damping(M, K0), F

    def velocity_history(self, param, U):
        """Velocities of a stored displacement history (NT, N), rebuilt exactly by the generalized-alpha relations
        from the initial velocity and acceleration: the values the integrator had, not finite differences."""
        self._setup()
        am, af, gamma, beta = generalized_alpha_parameters(RHO_INF)
        H = np.asarray(U, dtype=float).reshape(NT, -1)
        free = self.free_dofs
        M = self.mass_matrix(param)[free][:, free]
        K0 = asm(self.J, self.basis, **self.fields(self.basis, H[0], param, TIMES[0])).tocsr()[free][:, free] if RAYLEIGH[1] else None
        C = self._damping(M, K0)
        v = self.initial_velocity(param)[free]
        r0 = np.asarray(asm(self.R, self.basis, **self.fields(self.basis, H[0], param, TIMES[0])))[free]
        a = spsolve(M.tocsc(), -(r0 + (C @ v if C is not None else 0.0)))
        out = np.zeros_like(H)
        out[0, free] = v
        for k in range(1, NT):
            a1 = (H[k, free] - H[k - 1, free] - DT * v - DT * DT * (0.5 - beta) * a) / (beta * DT * DT)
            v = v + DT * ((1.0 - gamma) * a + gamma * a1)
            a = a1
            out[k, free] = v
        return out

    def _linear_solve(self, A, b):
        """Newton correction: a direct sparse solve, or a PETSc KSP when the study selects petsc."""
        o = NEWTON_LINEAR
        if o.get("linear_backend") == "petsc":
            return petsc_solve_csr(A.tocsr(), b, ksp_type=o.get("linear_method") or o.get("ksp_type") or "gmres",
                                   pc_type=o.get("petsc_pc", "ilu"), rtol=float(o.get("linear_rtol", 1e-10)))
        return spsolve(A.tocsc(), b)

    # ------------------------------------------------------------ full order: generalized-alpha, Newton per step
    def fom_solver(self, cls, param):
        """Displacement history (NT, N)."""
        self._setup()
        free = self.free_dofs
        u0, v0 = self.initial_vector(param), self.initial_velocity(param)
        full = u0.copy()

        def state(x):
            full[free] = x
            return full

        residual = lambda x, t: np.asarray(asm(self.R, self.basis, **self.fields(self.basis, state(x), param, t)))[free]
        tangent = lambda x, t: asm(self.J, self.basis, **self.fields(self.basis, state(x), param, t)).tocsr()[free][:, free]
        M = self.mass_matrix(param)[free][:, free]
        C = self._damping(M, tangent(u0[free], TIMES[0]) if RAYLEIGH[1] else None)
        X, _, _ = generalized_alpha_nonlinear(M, C, residual, tangent, u0[free], v0[free], TIMES, rho_inf=RHO_INF,
                                              rtol=RTOL, maxit=MAXIT, solve=self._linear_solve)
        hist = np.tile(u0, (NT, 1))
        hist[:, free] = X
        return hist

    # ------------------------------------------------------------ ROM: Galerkin, the same integrator on reduced coordinates
    def _rom_setup(self, cls):
        self._setup()
        V = np.asarray(cls.V_sel)
        self.Uf = V[self.free_dofs]
        self.gram_f = self.Uf.T @ self.Uf
        ref = np.asarray(cls.train_ref, dtype=float)
        self.u_ref = ref.reshape(-1, ref.shape[-1])[0] if ref.ndim > 1 else ref

    def _coords(self, H):
        """Least-squares reduced coordinates of full states (rows), on the free dofs."""
        free = self.free_dofs
        return np.linalg.solve(self.gram_f, self.Uf.T @ (np.asarray(H)[:, free] - self.u_ref[free]).T).T

    def _start(self, param):
        """Fix the Dirichlet values of mu in the reduced states (_state); reduced initial state and velocity."""
        u0, v0 = self.initial_vector(param), self.initial_velocity(param)
        D, free = self.dirichlet_boundary_dofs, self.free_dofs
        self._fixed = self.u_ref.copy()
        self._fixed[D] = u0[D]
        q0 = np.linalg.solve(self.gram_f, self.Uf.T @ (u0[free] - self.u_ref[free]))
        return q0, np.linalg.solve(self.gram_f, self.Uf.T @ v0[free])

    def _state(self, q):
        u = self._fixed.copy()
        u[self.free_dofs] = self.u_ref[self.free_dofs] + self.Uf @ q
        return u

    def _reduced_mass(self, param, K0=None):
        """Projected mass and damping of this mu: one mass assembly per run."""
        free, Uf = self.free_dofs, self.Uf
        Mr = Uf.T @ (self.mass_matrix(param)[free][:, free] @ Uf)
        return Mr, self._damping(Mr, K0)

    def rom_solver(self, cls, param):
        if cls.cur_itr == 0 or not hasattr(self, "Uf"):
            self._rom_setup(cls)
        free, Uf = self.free_dofs, self.Uf
        q0, qd0 = self._start(param)
        residual = lambda q, t: Uf.T @ np.asarray(asm(self.R, self.basis, **self.fields(self.basis, self._state(q), param, t)))[free]
        tangent = lambda q, t: Uf.T @ (asm(self.J, self.basis, **self.fields(self.basis, self._state(q), param, t)).tocsr()[free][:, free] @ Uf)
        Mr, Cr = self._reduced_mass(param, tangent(q0, TIMES[0]) if RAYLEIGH[1] else None)
        X, _, _ = generalized_alpha_nonlinear(Mr, Cr, residual, tangent, q0, qd0, TIMES, rho_inf=RHO_INF,
                                              rtol=RTOL, maxit=MAXIT)
        return X.T

    # ------------------------------------------------------------ residual greedy (skrom.workflow.residual_greedy)
    greedy_norm = "diagonal"            # only the step Jacobian is known: cautious scaling

    def greedy_operator(self, cls, param, U=None):
        """Generalized-alpha step Jacobian at the middle of the history U (a full-order solution), or at u0."""
        self._setup()
        am, af, gamma, beta = generalized_alpha_parameters(RHO_INF)
        u = self.initial_vector(param) if U is None else np.asarray(U, dtype=float).reshape(NT, -1)[NT // 2]
        t = TIMES[0] if U is None else TIMES[NT // 2]
        K = asm(self.J, self.basis, **self.fields(self.basis, u, param, t))
        return (1.0 - am) / (beta * DT * DT) * self.mass_matrix(param) + (1.0 - af) * K

    def greedy_residual(self, cls, param, U):
        """Generalized-alpha step residuals of a displacement history (free dofs); its velocities and accelerations
        are rebuilt by the scheme from the initial velocity, so a full-order solution gives zero."""
        self._setup()
        am, af, gamma, beta = generalized_alpha_parameters(RHO_INF)
        H = np.array(U, dtype=float).reshape(NT, -1)
        D, free = self.dirichlet_boundary_dofs, self.free_dofs
        H[:, D] = self.dirichlet_vector(param)[D]
        r = lambda u, t: np.asarray(asm(self.R, self.basis, **self.fields(self.basis, u, param, t)))[free]
        M = self.mass_matrix(param)[free][:, free]
        K0 = asm(self.J, self.basis, **self.fields(self.basis, H[0], param, TIMES[0])).tocsr()[free][:, free]
        C = self._damping(M, K0 if RAYLEIGH[1] else None)
        Cv = (lambda y: 0.0) if C is None else (lambda y: C @ y)
        v = self.initial_velocity(param)[free]
        r_n = r(H[0], TIMES[0])
        a = spsolve(M.tocsc(), -(Cv(v) + r_n))
        out = np.zeros((NT - 1, len(free)))
        for k in range(1, NT):
            x_n, x1 = H[k - 1, free], H[k, free]
            a1 = (x1 - x_n - DT * v - DT * DT * (0.5 - beta) * a) / (beta * DT * DT)
            v1 = v + DT * ((1.0 - gamma) * a + gamma * a1)
            r1 = r(H[k], TIMES[k])
            out[k - 1] = M @ ((1 - am) * a1 + am * a) + Cv((1 - af) * v1 + af * v) + (1 - af) * r1 + af * r_n
            v, a, r_n = v1, a1, r1
        return out

    # ------------------------------------------------------------ ECSW / ECM: sampled r (or its nonlinear part)
    def _sampled_forms(self):
        """The forms ECSW / ECM sample: the nonlinear part of r when the study separates it, else all of r."""
        self._setup()
        return (self.R, self.J) if self.R_nonlinear is None else (self.R_nonlinear, self.J_nonlinear)

    def hyper_training_blocks(self, method, V, ref, histories, params, stride=1):
        """Training rows of ECSW (per element) or ECM (per quadrature point), one block per run: the contributions of
        the sampled form, projected on the basis, at the projected states of every stride-th time step."""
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
        Mr, Cr = self._reduced_mass(param, tangent(q0, TIMES[0]) if RAYLEIGH[1] else None)
        X, _, _ = generalized_alpha_nonlinear(Mr, Cr, residual, tangent, q0, qd0, TIMES, rho_inf=RHO_INF,
                                              rtol=RTOL, maxit=MAXIT)
        return X.T

    def hyper_rom_solver_ecsw(self, cls, param):
        return self._volume_hyper_solve(cls, param)

    def hyper_rom_solver_ecm(self, cls, param):
        return self._volume_hyper_solve(cls, param)

    def hyper_rom_solver_gnat(self, *args, **kwargs):
        raise NotImplementedError("GNAT is not set up for second-order dynamics; use ECSW or ECM.")

    def hyper_rom_solver_deim(self, *args, **kwargs):
        raise NotImplementedError("DEIM is not set up for this study (Hyper-reduction node).")


# Data fingerprint of the physics (mesh, element, equation, boundaries, parameters): scikit-rom keys
# every stored full-model run by (mu, fingerprint), so a changed study never reuses old runs.
StudioProblem.checkpoint_version = "studio-802c0505a2f9"
