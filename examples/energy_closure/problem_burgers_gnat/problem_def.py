"""Problem definition for 1D viscous Burgers (implicit Euler, GNAT) (written by scikit-rom studio from burgers_gnat.study.json)."""
import os

import numpy as np
from scipy.sparse.linalg import spsolve
from skfem import asm
from skrom.fom.fem_utils import load_domain, petsc_solve_csr  # noqa: F401
from skrom.problem_classes.masterclass import register_problem, Problem
from skrom.rom import create_hyperreduced_bilinear_form, create_hyperreduced_linear_form
from skrom.rom.linear_form_rom import LinearFormROM
from skrom.rom.linear_part import linear_rest_columns, linear_rest_operator, split_forms, state_kwargs  # noqa: F401
from skrom.rom.problem_mixins import StepResidualHyperROM  # noqa: F401
from properties import *  # noqa: F401,F403

PROBLEM_NAME = os.path.basename(os.path.dirname(__file__))
PARAMETER_NAMES = ['nu']
T_END = 0.5
DT = 0.005
NT = 101                       # stored states, t = 0 included
TIMES = np.arange(NT) * DT
TOL = 1e-11                   # Newton stops when the free residual norm is below TOL
MAXIT = 20
NEWTON_LINEAR = {}   # Newton linear solver
THETA = 1.0
HAS_BOUNDARY_FORMS = False
HAS_MASS_CORRECTION = False
FIELDS = []                       # several unknowns: one keyword per field


@register_problem(PROBLEM_NAME)
class StudioProblem(StepResidualHyperROM, Problem):
    """1D viscous Burgers (implicit Euler, GNAT) (time dependent, nonlinear: Newton per step). ECSW / ECM: skrom.rom.problem_mixins."""

    n_time_states = NT
    step_newton_tol = TOL
    step_newton_maxit = MAXIT

    has_nonlinear_boundary_forms = HAS_BOUNDARY_FORMS
    supports_gnat = not (HAS_BOUNDARY_FORMS or HAS_MASS_CORRECTION)
    supports_boundary_cubature = False
    supports_volume_hyper = True        # ECSW / ECM on the volume step residual (hyper_training_blocks)
    mass_correction = None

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
        kw["dt"] = DT

        return kw

    def fields(self, basis, u, uprev, param, step):
        kw = self.form_kwargs(param)
        kw["t"] = (step - 1 + THETA) * DT
        kw.setdefault("theta", THETA)
        kw.update(state_kwargs(basis, u, FIELDS))
        kw.update(state_kwargs(basis, uprev, FIELDS, "prev"))
        return kw

    def assemble_step(self, form, boundary_forms, u, uprev, param, step):
        result = asm(form, self.basis, **self.fields(self.basis, u, uprev, param, step))
        if self.mass_correction is not None:
            if form is self.R:
                result = result + self.mass_correction @ (u - uprev)
            elif form is self.J:
                result = result + self.mass_correction
        for boundary, facet_form in boundary_forms:
            basis = self.facet_bases[boundary]
            result = result + asm(facet_form, basis, **self.fields(basis, u, uprev, param, step))
        return result

    def dirichlet_vector(self, param, lf=1.0):
        p = self.params(param)
        u = self.basis.zeros()
        u[self.dirichlet_sets[0]] = 0.0
        return u

    def initial_vector(self, param):
        p = self.params(param)
        x = self.basis.doflocs
        u = np.broadcast_to(np.asarray(np.sin(np.pi * x[0]), dtype=float), (self.basis.N,)).copy()
        D = self.dirichlet_boundary_dofs
        u[D] = self.dirichlet_vector(param)[D]
        return u

    def _setup(self):
        if not hasattr(self, "free_dofs"):
            load_domain(self)
            self.R = self.linear_forms()[0]
            self.J = self.bilinear_forms()[0]
            self.boundary_residuals = self.boundary_jacobians = ()
            if HAS_BOUNDARY_FORMS:
                from linear_forms import BOUNDARY_FORMS as boundary_residuals
                from bilinear_forms import BOUNDARY_FORMS as boundary_jacobians
                self.boundary_residuals = boundary_residuals
                self.boundary_jacobians = boundary_jacobians
            self.free_dofs = np.asarray(self.free_dofs, dtype=np.intp)
            import bilinear_forms, linear_forms
            self.R_nonlinear, self.J_nonlinear, self.R_rest, self.J_rest = split_forms(
                self.R, self.J, getattr(linear_forms, "R_nonlinear", None), getattr(bilinear_forms, "J_nonlinear", None))

    # ------------------------------------------------------------ full order: Newton at every implicit Euler step
    def fom_solver(self, cls, param):
        """History (NT, N); training runs also keep the free residual before each Newton update (GNAT)."""
        self._setup()
        if cls.cur_itr == 0 or not hasattr(cls, "gnat_residual_snapshots"):
            cls.gnat_residual_snapshots = []
        collect = self.supports_gnat and bool(np.asarray(cls.train_mask)[cls.cur_itr])
        free = self.free_dofs
        u = self.initial_vector(param)
        hist = np.zeros((NT, self.basis.N))
        hist[0] = u
        J0 = self._frozen_volume_jacobian(param, u)
        self._lin = None                                        # preconditioner, built once per run and reused
        for step in range(1, NT):
            prev = u.copy()
            if J0 is not None:          # volume part affine in u: one assembly per step, boundary terms per iteration
                r_prev = np.asarray(asm(self.R, self.basis, **self.fields(self.basis, prev, prev, param, step)))
            for it in range(MAXIT + 1):
                if J0 is None:
                    r = np.asarray(self.assemble_step(self.R, self.boundary_residuals, u, prev, param, step))
                else:
                    r = r_prev + J0 @ (u - prev) + self._boundary_sum(self.boundary_residuals, u, prev, param, step)
                r = r[free]
                if np.linalg.norm(r) < TOL:
                    break
                if collect:
                    cls.gnat_residual_snapshots.append(r.copy())
                if it == MAXIT:
                    raise RuntimeError(f"Newton did not converge at step {step} (residual {np.linalg.norm(r):.3e})")
                if J0 is None:
                    Jm = self.assemble_step(self.J, self.boundary_jacobians, u, prev, param, step)
                else:
                    Jm = J0 + self._boundary_sum(self.boundary_jacobians, u, prev, param, step)
                u[free] += self._linear_solve(Jm.tocsr()[free][:, free].tocsr(), -r)
            hist[step] = u
        return hist

    def _boundary_sum(self, boundary_forms, u, prev, param, step):
        out = 0
        for boundary, facet_form in boundary_forms:
            basis = self.facet_bases[boundary]
            out = out + asm(facet_form, basis, **self.fields(basis, u, prev, param, step))
        return out

    def _frozen_volume_jacobian(self, param, u0):
        """The volume Jacobian when it does not depend on u, uprev or t (checked numerically, with the residual
        checked to be affine in u); None otherwise. Then the volume terms are assembled once, as in a hand-written
        theta scheme, and only the boundary terms are re-assembled inside Newton."""
        if getattr(self, "_J0_key", None) == tuple(np.ravel(param)):
            return self._J0
        rng = np.random.default_rng(0)
        scale = 1.0 + np.abs(u0).max()
        ua, ub = u0 + 0.1 * scale * rng.standard_normal(u0.size), u0 + 0.1 * scale * rng.standard_normal(u0.size)
        J0 = None
        try:
            Ja = asm(self.J, self.basis, **self.fields(self.basis, ua, u0, param, 1)).tocsr()
            same = lambda A: abs(A - Ja).max() <= 1e-10 * max(abs(Ja).max(), 1e-300)
            if (same(asm(self.J, self.basis, **self.fields(self.basis, ub, ua, param, 1)))
                    and same(asm(self.J, self.basis, **self.fields(self.basis, ua, u0, param, NT - 1)))):
                ra = np.asarray(asm(self.R, self.basis, **self.fields(self.basis, ua, u0, param, 1)))
                rb = np.asarray(asm(self.R, self.basis, **self.fields(self.basis, ub, u0, param, 1)))
                d = rb - ra - Ja @ (ub - ua)
                if np.linalg.norm(d) <= 1e-8 * max(np.linalg.norm(rb - ra), 1e-300):
                    J0 = Ja if self.mass_correction is None else Ja + self.mass_correction
        except Exception:
            J0 = None
        self._J0_key, self._J0 = tuple(np.ravel(param)), J0
        return J0

    def _linear_solve(self, A, b):
        """Newton correction. Settings from the study (NEWTON_LINEAR); 'petsc' uses a PETSc KSP; 'auto' and 'scipy'
        use the Krylov method (CG / GMRES / BiCGStab; default CG for a symmetric Jacobian, else GMRES) with a pyamg
        smoothed-aggregation preconditioner built once per run (the Jacobian changes only on the boundary),
        and a direct solve for 'preonly', small systems (< 5000 dofs) or when pyamg is missing."""
        o = NEWTON_LINEAR
        backend = o.get("linear_backend", "auto")
        rtol = float(o.get("linear_rtol", 1e-8))
        method = o.get("linear_method") or o.get("ksp_type")
        if backend == "petsc":
            return petsc_solve_csr(A, b, ksp_type=method or "gmres", pc_type=o.get("petsc_pc", "ilu"), rtol=rtol)
        if method == "preonly" or A.shape[0] < 5000:
            return spsolve(A.tocsc(), b)
        try:
            import pyamg
        except ImportError:
            return spsolve(A.tocsc(), b)
        from scipy.sparse.linalg import bicgstab, cg, gmres
        if self._lin is None:
            sym = abs(A - A.T).max() <= 1e-12 * abs(A).max()
            self._lin = (pyamg.smoothed_aggregation_solver(A).aspreconditioner(cycle="V"),
                         method or ("cg" if sym else "gmres"))
        M, meth = self._lin
        x, info = {"cg": cg, "bicgstab": bicgstab}.get(meth, gmres)(A, b, M=M, rtol=rtol, atol=0.0, maxiter=500)
        if info != 0:                   # the reused preconditioner no longer fits: rebuild it, then fall back
            self._lin = None
            return spsolve(A.tocsc(), b)
        return x

    # ------------------------------------------------------------ ROM: Galerkin, Newton on the reduced residual
    def _rom_setup(self, cls):
        self._setup()
        V = np.asarray(cls.V_sel)
        self.Uf = V[self.free_dofs]
        self.gram_f = self.Uf.T @ self.Uf
        ref = np.asarray(cls.train_ref, dtype=float)
        self.u_ref = ref.reshape(-1, ref.shape[-1])[0] if ref.ndim > 1 else ref

    def _start(self, param):
        """Fix the Dirichlet values of mu in the reduced states (_state) and return the least-squares coordinates of
        the initial state on the free dofs (exact for any full-rank basis, also an FE-weighted one)."""
        u0 = self.initial_vector(param)
        self._fixed = self.u_ref.copy()
        self._fixed[self.dirichlet_boundary_dofs] = u0[self.dirichlet_boundary_dofs]
        free = self.free_dofs
        return np.linalg.solve(self.gram_f, self.Uf.T @ (u0[free] - self.u_ref[free])), u0

    def _state(self, a):
        u = self._fixed.copy()
        u[self.free_dofs] = self.u_ref[self.free_dofs] + self.Uf @ a
        return u

    def rom_solver(self, cls, param):
        if cls.cur_itr == 0 or not hasattr(self, "Uf"):
            self._rom_setup(cls)
        free, Uf = self.free_dofs, self.Uf
        a, u0 = self._start(param)
        hist = np.zeros((NT, Uf.shape[1]))
        hist[0] = a
        J0 = self._frozen_volume_jacobian(param, u0)
        Jr = Uf.T @ (J0[free][:, free] @ Uf) if J0 is not None else None
        for step in range(1, NT):
            a_prev = hist[step - 1]
            prev = self._state(a_prev)
            if Jr is not None:
                r_prev = asm(self.R, self.basis, **self.fields(self.basis, prev, prev, param, step))
                r_prev = Uf.T @ np.asarray(r_prev)[free]
            for it in range(MAXIT + 1):
                u = self._state(a)
                if Jr is None:
                    rr = Uf.T @ np.asarray(self.assemble_step(self.R, self.boundary_residuals, u, prev, param, step))[free]
                else:
                    rr = r_prev + Jr @ (a - a_prev)
                    if self.boundary_residuals:
                        boundary = self._boundary_sum(self.boundary_residuals, u, prev, param, step)
                        rr += Uf.T @ np.asarray(boundary)[free]
                if np.linalg.norm(rr) < TOL:
                    break
                if it == MAXIT:
                    raise RuntimeError(f"reduced Newton did not converge at step {step}")
                tangent = Jr
                if Jr is None:
                    Jm = self.assemble_step(self.J, self.boundary_jacobians, u, prev, param, step)
                    tangent = Uf.T @ (Jm[free][:, free] @ Uf)
                elif self.boundary_jacobians:
                    Jb = self._boundary_sum(self.boundary_jacobians, u, prev, param, step)
                    tangent = Jr + Uf.T @ (Jb[free][:, free] @ Uf)
                a = a + np.linalg.solve(tangent, -rr)
            hist[step] = a
        return hist.T

    # ------------------------------------------------------------ residual greedy (skrom.workflow.residual_greedy)
    greedy_norm = "diagonal"            # only the step Jacobian (mass / dt included) is known: cautious scaling

    def greedy_operator(self, cls, param, U=None):
        """Step Jacobian at the middle of the history U (a full-order solution), or at the initial state."""
        self._setup()
        if U is None:
            u0 = self.initial_vector(param)
            return self.assemble_step(self.J, self.boundary_jacobians, u0, u0, param, 1)
        H = np.asarray(U, dtype=float).reshape(NT, -1)
        n = max(1, NT // 2)
        return self.assemble_step(self.J, self.boundary_jacobians, H[n], H[n - 1], param, n)

    def greedy_residual(self, cls, param, U):
        """Implicit-Euler step residuals R(u_n; u_(n-1)) of a full-space history, free dofs."""
        self._setup()
        H = np.array(U, dtype=float).reshape(NT, -1)
        D, free = self.dirichlet_boundary_dofs, self.free_dofs
        H[:, D] = self.dirichlet_vector(param)[D]
        if self.supports_boundary_cubature:
            adapter = self._greedy_boundary_adapter()
            if getattr(adapter, "full_loads", None) is not None:
                return adapter.full_residual(H, param)[:, free]
        out = np.zeros((NT - 1, len(free)))
        for n in range(1, NT):
            out[n - 1] = np.asarray(self.assemble_step(self.R, self.boundary_residuals, H[n], H[n - 1], param, n))[free]
        return out

    # ------------------------------------------------------------ GNAT: sampled residual / Jacobian, Gauss-Newton
    def hyper_rom_solver_gnat(self, cls, param):
        if not self.supports_gnat:
            raise ValueError("GNAT sampling requires volume forms without a separate mass correction.")
        if cls.cur_itr == 0 or not hasattr(self, "gnat_R"):
            self._rom_setup(cls)
            data = cls.hyperreduction_data
            self.gnat_R = create_hyperreduced_linear_form(self.R, data, self.basis, self.Uf, free_dofs=self.free_dofs)
            self.gnat_J = create_hyperreduced_bilinear_form(self.J, data, self.basis, self.Uf, free_dofs=self.free_dofs)
        data = cls.hyperreduction_data
        active = self.gnat_R.ubasis_rom
        Uf = self.Uf
        a, _ = self._start(param)
        hist = np.zeros((NT, Uf.shape[1]))
        hist[0] = a
        for step in range(1, NT):
            prev = self._state(hist[step - 1])
            for it in range(MAXIT + 1):
                kw = self.fields(active, self._state(a), prev, param, step)
                rs = self.gnat_R.sampled_assembly(**kw)
                if np.linalg.norm(data.interpolation_matrix @ rs) < TOL:
                    break
                Js = self.gnat_J.sampled_projected_assembly(**kw)
                if np.linalg.norm((data.interpolation_matrix @ Js).T @ (data.interpolation_matrix @ rs)) < TOL:
                    break
                if it == MAXIT:
                    raise RuntimeError(f"GNAT Gauss-Newton did not converge at step {step}")
                a = a + data.gnat_step(rs, Js)
            hist[step] = a
        return hist.T

    def hyper_rom_solver_deim(self, *args, **kwargs):
        raise NotImplementedError("DEIM is not set up for this study (Hyper-reduction node).")


# Data fingerprint of the physics (mesh, element, equation, boundaries, parameters): scikit-rom keys
# every stored full-model run by (mu, fingerprint), so a changed study never reuses old runs.
StudioProblem.checkpoint_version = "studio-4c3d96dce22b"
