"""One-dimensional nonlinear axial-bar elasticity."""
import numpy as np
from skfem import asm
import os
from skrom.fom.fem_utils import load_domain
from skrom.problem_classes.masterclass import Problem, register_problem
from skrom.rom.linear_form_rom import LinearFormROM
from skrom.rom.rom_utils import reconstruct_solution
from skrom.rom import (
    create_hyperreduced_bilinear_form,
    create_hyperreduced_linear_form,
)
from skrom.utils import solve_fom_newton, solve_rom_newton


PROBLEM_NAME = os.path.basename(os.path.dirname(__file__))
FOM_NEWTON_OPTIONS = {
    "tol": 1e-2,
    "maxit": 500,
    "alpha": 0.5,
    "verbose": True,
}
ROM_NEWTON_OPTIONS = {
    "tol": 1e-2,
    "maxit": 500,
    "alpha": 1.0,
    "line_search": True,
    "max_backtracks": 24,
    "verbose": True,
}
# global_mask = None

@register_problem(PROBLEM_NAME)
class ProblemNonLinear(Problem):
    """Nonlinear ROM for a one-dimensional axial bar."""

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
        from properties import E, rho
        return [E, rho]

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

    def assemble_kwargs(self, u, param):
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
        return dict(u_prev=u,
                    mu = param[0],
                    rho_param = param[1])

    def fom_operators(self, u, param):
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
        u_prev = self.basis.interpolate(u)
        kw = self.assemble_kwargs(u_prev, param)
        J_mat = asm(self.a, self.basis, **kw)
        
        return J_mat
    
    def fom_rhs(self, u, param):
        u_prev = self.basis.interpolate(u)
        kw = self.assemble_kwargs(u_prev, param)
        R_vec =  asm(self.l, self.basis, **kw)

        return R_vec

    def residual_snapshot(self, u, param):
        """Assemble a full residual snapshot for residual-DEIM training."""
        u_prev = self.basis.interpolate(u)
        return asm(
            self.linear_forms()[0],
            self.basis,
            **self.assemble_kwargs(u_prev, param),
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
            self.u0 = np.linspace(0.0, 30.06, self.basis.N)
            self.u0[0] = 0.0
            self.u0[-1] = 30.06
            self.D = self.dirichlet_boundary_dofs.nodal_ix
            self.a, self.l = self.bilinear_forms()[0], self.linear_forms()[0]

        return solve_fom_newton(
            self.fom_operators,
            self.fom_rhs,
            self.u0,
            self.D,
            self.dirichlet_boundary_value,
            param,
            rhs_args=(param,),
            ksp_type="cg",
            **FOM_NEWTON_OPTIONS,
        )



    def reduced_operators(self, u, param):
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
        u_full = reconstruct_solution(u, self.U, self.T_k)
        J_mat, R_vec = self.fom_operators(u_full, param), self.fom_rhs(u_full, param)
        J_red = self.U.T @ (J_mat @ self.U)
        R_red = self.U.T @ R_vec
        return J_red, R_red

    def reduced_residual(self, u, param):
        """Project only the full-order residual for ROM line-search trials."""
        u_full = reconstruct_solution(u, self.U, self.T_k)
        return self.U.T @ self.fom_rhs(u_full, param)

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
            # initialize ROM state
            self.T_k, self.U, self.n_sel = cls.train_ref, cls.V_sel, cls.n_sel
            load_domain(self)
            self.D = self.dirichlet_boundary_dofs.nodal_ix
            self.a, self.l = self.bilinear_forms()[0], self.linear_forms()[0]
        closest_train_param = np.argmin(
            np.linalg.norm(cls.param_list[cls.train_mask] - param, axis=1)
        )
        self.u0_rom = self.U.T @ (
            cls.fos_solutions[cls.train_mask][closest_train_param] - self.T_k
        )

        u_rom = solve_rom_newton(
                    self.reduced_operators,
                    self.u0_rom,
                    param,
                    residual_fn=self.reduced_residual,
                    **ROM_NEWTON_OPTIONS,
                )

        return u_rom
    

    def hyper_rom_operators(self, u, param):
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
        kw = self.hyper_assembly_kwargs(u, param)

        # assemble weighted hyper-reduced residual & Jacobian
        residual_hyper = self.residual_hyper_red.assemble(**kw)
        jac_hyper = self.jac_hyper_red.assemble(**kw)

        return jac_hyper, residual_hyper

    def hyper_assembly_kwargs(self, u, param):
        """Interpolate a reconstructed state only on active elements."""
        u_full = reconstruct_solution(u, self.U, self.T_k)
        u_active = self.residual_hyper_red.ubasis_rom.interpolate(u_full)
        return self.assemble_kwargs(u_active, param)

    def hyper_rom_residual(self, u, param):
        """Assemble only the hyper-reduced residual for line-search trials."""
        return self.residual_hyper_red.assemble(
            **self.hyper_assembly_kwargs(u, param)
        )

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
            # ROM data & weights
            self.U, self.T_k, self.n_sel = cls.V_sel, cls.train_ref, cls.n_sel
            self.hyperreduction_data = cls.hyperreduction_data

            load_domain(self)                                  # mesh, basis, DOFs
            self.R, self.J_form = self.linear_forms()[0], self.bilinear_forms()[0]

            # Hyper-reduced residual and Jacobian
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

            # Elements kept by cubature
            self.elem_indices = self.hyperreduction_data.active_elements

        closest_train_param = np.argmin(
            np.linalg.norm(cls.param_list[cls.train_mask] - param, axis=1)
        )
        self.u0 = self.U.T @ (
            cls.fos_solutions[cls.train_mask][closest_train_param] - self.T_k
        )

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
        """Solve the ECM hyper-reduced ROM with the shared online workflow."""
        return self._solve_hyper_rom(cls, param)
    
    def hyper_rom_solver_deim(self, cls, param):
        """Solve the DEIM hyper-reduced ROM with the shared online workflow."""
        return self._solve_hyper_rom(cls, param)
    
