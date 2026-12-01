"""Three-dimensional twisting-beam hyperelasticity with hyper-reduction."""
import numpy as np
import os
from skfem import asm, condense
from skrom.fom.fem_utils import load_domain
from skrom.problem_classes.masterclass import register_problem, Problem
from skrom.rom.linear_form_rom import LinearFormROM
from skrom.rom.rom_utils import reconstruct_solution
from skrom.rom import (
    create_hyperreduced_bilinear_form,
    create_hyperreduced_linear_form,
)
from skrom.utils import (
    NewtonLinearSystem,
    solve_newton_continuation,
    solve_rom_newton,
)


PROBLEM_NAME = os.path.basename(os.path.dirname(__file__))
FOM_NEWTON_OPTIONS = {
    "nsteps": 7,
    "tol": 1e-3,
    "maxit": 50,
    "linear_backend": "auto",
    "linear_method": "preonly",
    "petsc_pc": "lu",
    "verbose": True,
}
ROM_NEWTON_OPTIONS = {
    "tol": 1e-3,
    "maxit": 70,
    "linear_backend": "auto",
    "linear_method": "preonly",
    "petsc_pc": "lu",
    "verbose": False,
}

@register_problem(PROBLEM_NAME)
class ProblemNonLinear(Problem):
    """Nonlinear ROM for a three-dimensional twisting beam."""

    checkpoint_version = "full_twist_v3_petsc_lu"

    def domain(self):
        """
        Load mesh, basis, DOFs, and region partitioning.

        Returns
        -------
        dict
            Domain data for FOM assembly.
        """
        from domain import domain_
        return domain_()

    def bilinear_forms(self):
        """
        Return affine stiffness form(s).

        Returns
        -------
        list of callables
            [J_form] for local stiffness assembly.
        """
        from bilinear_forms import J_form
        return [J_form]

    def linear_forms(self):
        """
        Return affine load form(s).

        Returns
        -------
        list of callables
            [R] for local load assembly.
        """
        from linear_forms import R
        return [R]

    def properties(self):
        """
        Return coefficient functions for each region.

        Returns
        -------
        list of callables
            [k, q] mapping parameters to conductivity/source.
        """
        from properties import deformation_gradient
        return [deformation_gradient]

    def parameters(self, n_samples):
        """
        Generate samples of physical parameters.

        Parameters
        ----------
        n_samples : int
            Number of (k_param, q_param) samples.

        Returns
        -------
        ndarray, shape (n_samples, 2)
            Sampled parameter tuples.
        """
        from params import parameters
        return parameters(n_samples)

    def assemble_kwargs(self, uv, param):
        """
        Pack kwargs for assembler.

        Parameters
        ----------
        global_mask : dict
            Region masks.
        u : ndarray
            Current temperature field.
        param : tuple
            (k_param, q_param).

        Returns
        -------
        dict
            {'global_mask', 'u_prev', 'k_param', 'q_param'}.
        """
        return dict(
                    displacement = uv,
                    mu = param[0],
                    lmbda = param[1])

    def fom_operators(self, uv, param):
        """
        Assemble FOM Jacobian and residual.

        Parameters
        ----------
        u : ndarray
            Temperature at DOFs.
        param : tuple
            (k_param, q_param).

        Returns
        -------
        J_mat : csr_matrix
            Full-order Jacobian.
        R_vec : ndarray
            Full-order residual vector.
        """
        displacement = uv
        kw = self.assemble_kwargs(displacement, param)
        J_mat = asm(self.a, self.basis, **kw)
        
        return J_mat
    
    def fom_rhs(self, uv, param):
        """
        Assemble FOM right-hand side.

        Parameters
        ----------
        uv : ndarray
            Temperature at DOFs.
        param : tuple
            (k_param, q_param).

        Returns
        -------
        R_vec : ndarray
            Full-order residual vector.
        """
        displacement = uv
        kw = self.assemble_kwargs(displacement, param)
        R_vec = asm(self.l, self.basis, **kw)

        return R_vec

    def residual_snapshot(self, u, param):
        """Assemble a full residual snapshot for residual-DEIM training."""
        uv = self.basis.interpolate(u)
        return asm(
            self.linear_forms()[0],
            self.basis,
            **self.assemble_kwargs(uv, param),
        )

    def f_nl(self, u, param):
        """Compatibility alias for the residual-DEIM snapshot operator."""
        return self.residual_snapshot(u, param)

    def fom_solver(self, cls, param):
        """
        Solve FOM via Newton’s method.

        Parameters
        ----------
        cls : class
            Provides mesh/boundary data on first iteration.
        param : tuple
            (k_param, q_param).

        Returns
        -------
        u_sol : ndarray
            Converged temperature field.
        """
        if cls.cur_itr == 0:
            load_domain(self)
            self.u0 = self.basis.zeros()
            self.right = -0.1
            self.a, self.l = self.bilinear_forms()[0], self.linear_forms()[0]

        return solve_newton_continuation(
            self._fom_newton_system,
            self.u0,
            param,
            prepare_step_fn=self._prepare_load_step,
            merit_fn=self._fom_residual_norm,
            **FOM_NEWTON_OPTIONS,
        )

    def _dirichlet_values(self, load_factor):
        """Return the prescribed displacement field for one load step."""
        values = self.basis.zeros()
        _, y, z = self.basis.doflocs[
            :, self.right_dofs.nodal["u^1"]
        ]
        values[self.right_dofs.nodal["u^1"]] = load_factor * self.right
        values[self.right_dofs.nodal["u^2"]] = (
            y * np.cos(load_factor * np.pi)
            - z * np.sin(load_factor * np.pi)
            - y
        )
        values[self.right_dofs.nodal["u^3"]] = (
            y * np.sin(load_factor * np.pi)
            + z * np.cos(load_factor * np.pi)
            - z
        )
        return values

    def _prepare_load_step(self, u, load_factor, _param):
        """Impose the current load-step boundary values exactly."""
        dofs = self.dirichlet_dofs.flatten()
        u[dofs] = self._dirichlet_values(load_factor)[dofs]

    def _fom_newton_system(self, u, _load_factor, param):
        """Assemble one condensed full-order Newton correction system."""
        uv = self.basis.interpolate(u)
        jacobian = self.fom_operators(uv, param)
        residual = self.fom_rhs(uv, param)
        jacobian_free, rhs_free, _, free_dofs = condense(
            jacobian,
            -residual,
            I=self.free_dofs,
        )
        return NewtonLinearSystem(
            jacobian_free,
            rhs_free,
            solution_indices=free_dofs,
        )

    def _fom_residual_norm(self, u, _load_factor, param):
        """Return the free-DOF residual norm used by the line search."""
        with np.errstate(invalid="ignore", divide="ignore"):
            residual = self.fom_rhs(self.basis.interpolate(u), param)
        if not np.all(np.isfinite(residual)):
            return np.inf
        return np.linalg.norm(residual[self.free_dofs])

    def reduced_operators(self, u_rom, param):
        """
        Project FOM operators onto reduced basis.

        Parameters
        ----------
        u : ndarray
            Reduced coefficients or previous solution.
        param : tuple
            (k_param, q_param).

        Returns
        -------
        J_red : ndarray
            Reduced Jacobian.
        R_red : ndarray
            Reduced residual.
        """
        u_full = reconstruct_solution(u_rom, self.U, self.T_k)
        uv = self.basis.interpolate(u_full)
        J_mat = self.fom_operators(uv, param)
        R_vec = self.fom_rhs(uv, param)
        reduced_basis = self.U[self.free_dofs]
        J_free = J_mat[self.free_dofs][:, self.free_dofs]
        J_red = reduced_basis.T @ (J_free @ reduced_basis)
        R_red = reduced_basis.T @ R_vec[self.free_dofs]
        return J_red, R_red

    def reduced_residual(self, u_rom, param):
        """Project only the full-order residual for ROM line-search trials."""
        u_full = reconstruct_solution(u_rom, self.U, self.T_k)
        residual = self.fom_rhs(self.basis.interpolate(u_full), param)
        return self.U[self.free_dofs].T @ residual[self.free_dofs]

    def rom_solver(self, cls, param):
        """
        Solve ROM via Newton’s method and reconstruct solution.

        Parameters
        ----------
        cls : class
            Provides reduced basis and mean on first iteration.
        param : tuple
            (k_param, q_param).

        Returns
        -------
        u_full : ndarray
            Reconstructed full-order solution.
        T_mean : ndarray
            Mean term added to reduced solution.
        """
        if cls.cur_itr == 0:
            self.U, self.T_k, self.n_sel = cls.V_sel, cls.train_ref, cls.n_sel
            load_domain(self)
            self.u0_rom = np.zeros(self.n_sel)
            self.a, self.l = self.bilinear_forms()[0], self.linear_forms()[0]

        return solve_rom_newton(
            self.reduced_operators,
            self.u0_rom,
            param,
            residual_fn=self.reduced_residual,
            **ROM_NEWTON_OPTIONS,
        )

    def hyper_rom_operators(self, u_rom, param):
        """
        Compute hyper-reduced Jacobian and residual for given ROM state.

        Parameters
        ----------
        u : ndarray
            Reduced coefficients.
        param : tuple
            (k_param, q_param) physical parameters.

        Returns
        -------
        jac_hyper : sparse matrix
            Hyper-reduced Jacobian.
        residual_hyper : ndarray
            Hyper-reduced residual.
        """
        kw = self.hyper_assembly_kwargs(u_rom, param)

        # assemble weighted hyper-reduced residual & Jacobian
        residual_hyper = self.residual_hyper_red.assemble(**kw)
        jac_hyper = self.jac_hyper_red.assemble(**kw)

        return jac_hyper, residual_hyper

    def hyper_assembly_kwargs(self, u_rom, param):
        """Interpolate a reconstructed state only on active elements."""
        u_full = reconstruct_solution(u_rom, self.U, self.T_k)
        uv_active = self.residual_hyper_red.ubasis_rom.interpolate(u_full)
        return self.assemble_kwargs(uv_active, param)

    def hyper_rom_residual(self, u_rom, param):
        """Assemble only the hyper-reduced residual for line-search trials."""
        return self.residual_hyper_red.assemble(
            **self.hyper_assembly_kwargs(u_rom, param)
        )

    def _initialize_hyper_rom(self, cls):
        """Build method-specific hyper-reduced forms from common ROM data."""
        self.U, self.T_k, self.n_sel = cls.V_sel, cls.train_ref, cls.n_sel
        self.hyperreduction_data = cls.hyperreduction_data

        load_domain(self)
        self.R = self.linear_forms()[0]
        self.J_form = self.bilinear_forms()[0]
        self.residual_hyper_red = create_hyperreduced_linear_form(
            self.R,
            self.hyperreduction_data,
            self.basis,
            self.U,
            free_dofs=self.free_dofs,
        )
        self.jac_hyper_red = create_hyperreduced_bilinear_form(
            self.J_form,
            self.hyperreduction_data,
            self.basis,
            self.U,
            free_dofs=self.free_dofs,
        )
        self.elem_indices = self.hyperreduction_data.active_elements
        self.u0 = np.zeros(self.n_sel)


    def _solve_hyper_rom(self, cls, param):
        """
        Assemble hyper-reduced operators (first call) and run Newton solver.

        Parameters
        ----------
        cls : object
            ROM controller carrying basis, mean, and weights.
        param : tuple
            Physical parameters passed to `hyper_rom_operators`.

        Returns
        -------
        ndarray
            Converged reduced coefficients.
        """
        if cls.cur_itr == 0:                                   # first snapshot → build once
            self._initialize_hyper_rom(cls)

        return solve_rom_newton(
            self.hyper_rom_operators,
            self.u0,
            param,
            residual_fn=self.hyper_rom_residual,
            **ROM_NEWTON_OPTIONS,
        )
    


    def hyper_rom_solver_ecsw(self, cls, param):
        """Solve the ECSW hyper-reduced ROM."""
        return self._solve_hyper_rom(cls, param)

    def hyper_rom_solver_ecm(self, cls, param):
        """Solve the ECM hyper-reduced ROM."""
        return self._solve_hyper_rom(cls, param)

    def hyper_rom_solver_deim(self, cls, param):
        """Solve the DEIM hyper-reduced ROM."""
        return self._solve_hyper_rom(cls, param)
