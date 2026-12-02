"""Problem definition for Thermal device with a stretched cooling channel (written by scikit-rom studio from affine_device.study.json)."""
import os

import numpy as np
from scipy.sparse.linalg import gmres  # noqa: F401
from skfem import asm, build_pc_diag, build_pc_ilu, condense, solve, solver_iter_krylov, solver_iter_pcg  # noqa: F401
from skrom.fom.fem_utils import build_pc_amgsa, load_domain, petsc_solve_csr  # noqa: F401
from skrom.rom.rom_utils import _ensure_csr, solve_linear  # noqa: F401
from skrom.problem_classes.masterclass import register_problem, Problem
from properties import *  # noqa: F401,F403

PROBLEM_NAME = os.path.basename(os.path.dirname(__file__))
PARAMETER_NAMES = ['d', 'Pe', 'k3']

# (form, bilinear | linear, basis, assembled once?, role, uses t?)
TERMS = [
    ('fluid_xx', 'bilinear', "domain_bases['fluid']", True, 'stiffness', False),
    ('fluid_yy', 'bilinear', "domain_bases['fluid']", True, 'stiffness', False),
    ('fluid_transport', 'bilinear', "domain_bases['fluid']", True, 'stiffness', False),
    ('source_diffusion', 'bilinear', "domain_bases['source']", True, 'stiffness', False),
    ('strip_diffusion', 'bilinear', "domain_bases['strip']", True, 'stiffness', False),
    ('solid_diffusion', 'bilinear', "domain_bases['solid']", True, 'stiffness', False),
    ('heat_source', 'linear', "domain_bases['source']", True, 'load', False)
]

from skrom.rom.problem_mixins import dirichlet_split as _dirichlet_split  # noqa: F401


@register_problem(PROBLEM_NAME)
class StudioProblem(Problem):
    """Thermal device with a stretched cooling channel (stationary, linear: sum_i theta_i(mu) a_i(u, v) = sum_j phi_j(mu, t) l_j(v))."""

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

    def assemble_kwargs(self, param):
        return dict(zip(PARAMETER_NAMES, np.asarray(param, dtype=float).ravel().tolist()))

    def coefficients(self, p, t=0.0):
        """theta_i(mu, t) for every term, from the study's coefficient expressions."""
        d = p['d']
        Pe = p['Pe']
        k3 = p['k3']
        return {
            'fluid_xx': 1.0 / (1.0 + 3.0 * d),
            'fluid_yy': 1.0 + 3.0 * d,
            'fluid_transport': Pe * 162.0 / (1.0 + 3.0 * d) ** 3 * (1.0 + 3.0 * d) ** 3,
            'source_diffusion': 100.0,
            'strip_diffusion': k3,
            'solid_diffusion': 1.0,
            'heat_source': 10.0,
        }

    def dirichlet_vector(self, param):
        p = self.assemble_kwargs(param)
        u = self.basis.zeros()
        u[self.dirichlet_sets[0]] = 0.0
        return u

    def initial_vector(self, param):
        p = self.assemble_kwargs(param)
        u = np.full(self.basis.N, float(0.0))
        return u

    # ------------------------------------------------------------ assembly (scikit-fem)
    def _form(self, name):
        import bilinear_forms
        import linear_forms
        return getattr(bilinear_forms, name, None) or getattr(linear_forms, name)

    def _basis(self, where):
        if where == "basis":
            return self.basis
        attr, key = where.split("[", 1)
        return getattr(self, attr)[key.rstrip("]").strip("'")]

    def fom_operators(self, cls):
        """Assemble every term without parameters once per run (kept on cls, so sample 0 fills the cache)."""
        if not hasattr(cls, "_terms") or not hasattr(self, "free_dofs"):
            load_domain(self)
            cls._terms = {name: asm(self._form(name), self._basis(where))
                          for name, kind, where, once, role, tdep in TERMS if once}
        return cls._terms

    def matrices(self, cls, p):
        """Bilinear terms summed by role: {"stiffness": K, "mass": M, "damping": C}."""
        terms = self.fom_operators(cls)
        theta = self.coefficients(p)
        out = {}
        for name, kind, where, once, role, tdep in TERMS:
            if kind == "bilinear":
                block = terms[name] if once else asm(self._form(name), self._basis(where), **p)
                out[role] = out[role] + theta[name] * block if role in out else theta[name] * block
        return out

    def load(self, cls, p, t=0.0):
        """Sum of the linear terms at time t."""
        terms = self.fom_operators(cls)
        theta = self.coefficients(p, t)
        f = np.zeros(self.basis.N)
        for name, kind, where, once, role, tdep in TERMS:
            if kind == "linear":
                if once:
                    block = terms[name]
                else:
                    block = asm(self._form(name), self._basis(where), **dict(p, t=t) if tdep else p)
                f = f + theta[name] * np.asarray(block).ravel()
        return f

    def greedy_alpha(self, param, param0):
        """Min-theta lower bound of the coercivity of K(mu) relative to K(mu0): min over the stiffness terms of
        theta_q(mu) / theta_q(mu0). Valid when every stiffness term is affine with a positive coefficient; None otherwise."""
        th, th0 = self.coefficients(self.assemble_kwargs(param)), self.coefficients(self.assemble_kwargs(param0))
        ratios = []
        for name, kind, where, once, role, tdep in TERMS:
            if kind != "bilinear" or role != "stiffness":
                continue
            a, b = np.asarray(th[name], dtype=float), np.asarray(th0[name], dtype=float)
            if not once or a.size != 1 or b.size != 1 or float(a) <= 0 or float(b) <= 0:
                return None
            ratios.append(float(a) / float(b))
        return min(ratios) if ratios else None

    # ------------------------------------------------------------ projection onto the reduced basis
    def reduced_operators(self, cls):
        """Project the parameter-free terms once: W^T A U, W^T A u_ref, W^T f. W is U with the Dirichlet rows set to
        zero, so the reduced equations are those of the free dofs (the Dirichlet rows of A hold reactions)."""
        self.fom_operators(cls)
        U = np.asarray(cls.V_sel, dtype=float)
        ref = np.asarray(cls.train_ref, dtype=float)
        ref = ref.reshape(-1, ref.shape[-1])[0] if ref.ndim > 1 else ref
        cls._rom_ref = ref
        W = U.copy()
        W[self.dirichlet_boundary_dofs] = 0.0
        cls._rom_W = W
        cls._rom_split = _dirichlet_split(U, self.dirichlet_boundary_dofs)
        cls._rom_gram = U.T @ U
        cls._rom_terms = {}
        for name, kind, where, once, role, tdep in TERMS:
            if not once:
                continue
            block = cls._terms[name]
            if kind == "bilinear":
                A = _ensure_csr(block)
                cls._rom_terms[name] = (W.T @ (A @ U), W.T @ (A @ ref))
            else:
                cls._rom_terms[name] = W.T @ np.asarray(block).ravel()

    def coordinates(self, cls, u):
        """Least-squares reduced coordinates of a full state: exact for any full-rank basis (also an FE-weighted one)."""
        return np.linalg.solve(cls._rom_gram, np.asarray(cls.V_sel).T @ (np.asarray(u, dtype=float) - cls._rom_ref))

    def dirichlet_coordinates(self, cls, param, u_dir=None):
        """(a_D, Z) with reduced coordinates a = a_D + Z b: U a_D + u_ref carries the Dirichlet values of mu
        (U[D] a_D = u_D(mu) - u_ref[D]) and Z spans the coordinates that leave them unchanged (U[D] Z = 0).
        (0, None) when U is zero on the Dirichlet dofs (same values in every training run): plain Galerkin."""
        Z, Cp = cls._rom_split
        if Z is None:
            return np.zeros(np.shape(cls.V_sel)[1]), None
        D = self.dirichlet_boundary_dofs
        u_dir = self.dirichlet_vector(param) if u_dir is None else u_dir
        return Cp @ (np.asarray(u_dir, dtype=float)[D] - cls._rom_ref[D]), Z

    def reduced_matrices(self, cls, p):
        """{role: (sum theta W^T A U, sum theta W^T A u_ref)}."""
        key = (id(cls.V_sel), np.shape(cls.V_sel), id(cls.train_ref))
        if getattr(cls, "_rom_key", None) != key:      # new basis (e.g. greedy / RomQuery.set_basis): project again
            self.reduced_operators(cls)
            cls._rom_key = key
        U = np.asarray(cls.V_sel)
        theta = self.coefficients(p)
        out = {}
        for name, kind, where, once, role, tdep in TERMS:
            if kind != "bilinear":
                continue
            if once:
                Ar, Aref = cls._rom_terms[name]
            else:
                A = _ensure_csr(asm(self._form(name), self._basis(where), **p))
                Ar, Aref = cls._rom_W.T @ (A @ U), cls._rom_W.T @ (A @ cls._rom_ref)
            prev = out.get(role, (0.0, 0.0))
            out[role] = (prev[0] + theta[name] * Ar, prev[1] + theta[name] * Aref)
        return out

    def reduced_load(self, cls, p, t=0.0):
        W = cls._rom_W
        theta = self.coefficients(p, t)
        g = np.zeros(W.shape[1])
        for name, kind, where, once, role, tdep in TERMS:
            if kind != "linear":
                continue
            if once:
                g = g + theta[name] * cls._rom_terms[name]
            else:
                block = asm(self._form(name), self._basis(where), **dict(p, t=t) if tdep else p)
                g = g + theta[name] * (W.T @ np.asarray(block).ravel())
        return g

    # ------------------------------------------------------------ full-order solver
    def fom_solver(self, cls, param):
        p = self.assemble_kwargs(param)
        K = self.matrices(cls, p)["stiffness"]
        f = self.load(cls, p)
        A, b, x, I = condense(K, f, x=self.dirichlet_vector(param), I=self.free_dofs)
        x[I] = solve(A, b)
        return x

    # ------------------------------------------------------------ ROM: Galerkin with affine pre-projection
    def rom_solver(self, cls, param):
        """Galerkin on the free dofs; the Dirichlet values of mu are imposed through a = a_D + Z b."""
        p = self.assemble_kwargs(param)
        red = self.reduced_matrices(cls, p)
        Kr, Kref = red["stiffness"]
        g = self.reduced_load(cls, p) - Kref
        aD, Z = self.dirichlet_coordinates(cls, param)
        if Z is None:
            return np.linalg.solve(Kr, g)
        return aD + Z @ np.linalg.solve(Z.T @ Kr @ Z, Z.T @ (g - Kr @ aD))

    # ------------------------------------------------------------ residual greedy (skrom.workflow.residual_greedy)
    greedy_norm = "stiffness"           # X = K(mu0); with the min-theta alpha(mu): ||e||_K0 <= ||r||_(K0^-1) / alpha(mu)

    def greedy_operator(self, cls, param, U=None):
        return self.matrices(cls, self.assemble_kwargs(param))["stiffness"]

    def greedy_residual(self, cls, param, U):
        """f - K u on the free dofs, for a full-space state u (zero for the full-order solution)."""
        p = self.assemble_kwargs(param)
        u = np.array(U, dtype=float).reshape(-1)
        D = self.dirichlet_boundary_dofs
        u[D] = self.dirichlet_vector(param)[D]
        r = self.load(cls, p) - self.matrices(cls, p)["stiffness"] @ u
        return np.asarray(r)[self.free_dofs][None, :]

    # ------------------------------------------------------------ residual greedy, affine fast path
    greedy_affine = True                # every term assembled once: residual norms independent of the mesh size

    def _greedy_u0(self):
        u0 = self.initial_vector(np.zeros(len(PARAMETER_NAMES)))
        D = self.dirichlet_boundary_dofs
        u0[D] = self.dirichlet_vector(np.zeros(len(PARAMETER_NAMES)))[D]
        return u0

    def greedy_affine_parts(self, cls, ref, V):
        """Columns of P, term by term (same order as greedy_affine_rows), on the free dofs."""
        T = self.fom_operators(cls)
        free = self.free_dofs
        ref = np.asarray(ref, dtype=float).reshape(-1)
        V = np.asarray(V, dtype=float)
        cols = []
        for name, kind, where, once, role, tdep in TERMS:
            if kind == "linear":
                cols.append(np.asarray(T[name], dtype=float).ravel()[free][:, None])
                continue
            A = _ensure_csr(T[name])
            if role == "stiffness":
                cols += [(A @ ref)[free][:, None], (A @ V)[free]]
            elif role == "mass":
                cols.append((A @ V)[free])
            else:
                cols.append((A @ V)[free])
        return np.hstack(cols)

    def greedy_affine_rows(self, cls, param, red, r):
        """Coefficients w of each residual row (1 x m), and the reduced states (1 x r)."""
        p = self.assemble_kwargs(param)
        th = self.coefficients(p)
        a = np.asarray(red, dtype=float).reshape(-1)
        w = []
        for name, kind, where, once, role, tdep in TERMS:
            c = float(th[name])
            if kind == "linear":
                w.append([c])
            elif role == "stiffness":
                w += [[-c], -c * a]
            else:
                w.append(np.zeros(r))
        return np.concatenate(w)[None, :], a[None, :]

    def hyper_rom_solver_deim(self, *args, **kwargs):
        raise NotImplementedError("DEIM is not set up for this study (Hyper-reduction node).")

    def hyper_rom_solver_ecsw(self, *args, **kwargs):
        raise NotImplementedError("ECSW is not set up for this study (Hyper-reduction node).")

    def hyper_rom_solver_ecm(self, *args, **kwargs):
        raise NotImplementedError("ECM is not set up for this study (Hyper-reduction node).")


# Data fingerprint of the physics (mesh, element, equation, boundaries, parameters): scikit-rom keys
# every stored full-model run by (mu, fingerprint), so a changed study never reuses old runs.
StudioProblem.checkpoint_version = "studio-06ec32435ad0"
