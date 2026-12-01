"""One-dimensional nonlinear heat conduction with hyper-reduction."""

import os

import numpy as np
from skfem import asm

from skrom.fom.fem_utils import load_domain
from skrom.problem_classes.masterclass import Problem, register_problem
from skrom.rom import (
    create_hyperreduced_bilinear_form,
    create_hyperreduced_linear_form,
)
from skrom.rom.rom_utils import reconstruct_solution
from skrom.utils import solve_fom_newton, solve_rom_newton


PROBLEM_NAME = os.path.basename(os.path.dirname(__file__))
NEWTON_OPTIONS = {
    "tol": 1e-2,
    "maxit": 50,
    "alpha": 1.0,
    "verbose": True,
}
ROM_NEWTON_OPTIONS = {
    **NEWTON_OPTIONS,
    "line_search": False,
}


@register_problem(PROBLEM_NAME)
class ProblemNonLinear(Problem):
    """Nonlinear ROM for two-region one-dimensional heat conduction."""

    def domain(self):
        from domain import domain_

        return domain_()

    def bilinear_forms(self):
        from bilinear_forms import J_form

        return [J_form]

    def linear_forms(self):
        from linear_forms import R

        return [R]

    def properties(self):
        from properties import k, q

        return [k, q]

    def parameters(self, n_samples):
        from params import parameters

        return parameters(n_samples)

    @staticmethod
    def assemble_kwargs(u, param):
        return {
            "u_prev": u,
            "k_param": param[0],
            "q_param": param[1],
        }

    def _assembly_kwargs(self, u, param):
        kwargs = self.assemble_kwargs(u, param)
        kwargs["global_mask"] = self.global_mask
        return kwargs

    def fom_operators(self, u, param):
        """Assemble the Jacobian of ``K(T, mu) T - f(T, mu)``."""
        return asm(
            self.a,
            self.basis,
            **self._assembly_kwargs(self.basis.interpolate(u), param),
        )

    def fom_rhs(self, u, param):
        """Assemble the nonlinear forcing vector ``f(T, mu)``."""
        from linear_forms import forcing

        return asm(
            forcing,
            self.basis,
            **self._assembly_kwargs(self.basis.interpolate(u), param),
        )

    def fom_residual(self, u, param):
        """Assemble ``K(T, mu) T - f(T, mu)``."""
        return asm(
            self.l,
            self.basis,
            **self._assembly_kwargs(self.basis.interpolate(u), param),
        )

    def fom_solver(self, cls, param):
        if cls.cur_itr == 0:
            load_domain(self)
            self.u0 = self.basis.zeros() + 273.0
            self.D = self.dirichlet_boundary_dofs.nodal_ix
            self.a = self.bilinear_forms()[0]
            self.l = self.linear_forms()[0]

        return solve_fom_newton(
            self.fom_operators,
            self.fom_residual,
            self.u0,
            self.D,
            self.dirichlet_boundary_value,
            param,
            rhs_args=(param,),
            **NEWTON_OPTIONS,
        )

    def reduced_operators(self, u_rom, param):
        u_full = reconstruct_solution(u_rom, self.U, self.u_ref)
        jacobian = self.fom_operators(u_full, param)
        residual = self.fom_residual(u_full, param)
        return self.U.T @ (jacobian @ self.U), self.U.T @ residual

    def reduced_residual(self, u_rom, param):
        u_full = reconstruct_solution(u_rom, self.U, self.u_ref)
        return self.U.T @ self.fom_residual(u_full, param)

    def rom_solver(self, cls, param):
        if cls.cur_itr == 0:
            self.u_ref = cls.train_ref
            self.U = cls.V_sel
            self.n_sel = cls.n_sel
            load_domain(self)
            self.u0_rom = np.zeros(self.n_sel)
            self.a = self.bilinear_forms()[0]
            self.l = self.linear_forms()[0]

        return solve_rom_newton(
            self.reduced_operators,
            self.u0_rom,
            param,
            residual_fn=self.reduced_residual,
            **ROM_NEWTON_OPTIONS,
        )

    def hyper_assembly_kwargs(self, u_rom, param):
        u_full = reconstruct_solution(u_rom, self.U, self.u_ref)
        u_active = self.residual_hyper_red.ubasis_rom.interpolate(u_full)
        return self._assembly_kwargs(u_active, param)

    def _hyper_rom_operators(self, u_rom, param):
        kwargs = self.hyper_assembly_kwargs(u_rom, param)
        return (
            self.jac_hyper_red.assemble(**kwargs),
            self.residual_hyper_red.assemble(**kwargs),
        )

    def hyper_rom_operators_ecsw(self, u_rom, param):
        """Assemble the ECSW reduced Jacobian and residual."""
        return self._hyper_rom_operators(u_rom, param)

    def hyper_rom_operators_deim(self, u_rom, param):
        """Assemble the DEIM reduced Jacobian and residual."""
        return self._hyper_rom_operators(u_rom, param)

    def hyper_rom_operators_ecm(self, u_rom, param):
        """Assemble the ECM reduced Jacobian and residual."""
        return self._hyper_rom_operators(u_rom, param)

    def hyper_rom_residual(self, u_rom, param):
        return self.residual_hyper_red.assemble(
            **self.hyper_assembly_kwargs(u_rom, param)
        )

    def _initialize_hyper_rom(self, cls):
        self.u_ref = cls.train_ref
        self.U = cls.V_sel
        self.n_sel = cls.n_sel
        load_domain(self)

        data = cls.hyperreduction_data
        self.residual_hyper_red = create_hyperreduced_linear_form(
            self.linear_forms()[0],
            data,
            self.basis,
            self.U,
            free_dofs=self.free_dofs,
        )
        self.jac_hyper_red = create_hyperreduced_bilinear_form(
            self.bilinear_forms()[0],
            data,
            self.basis,
            self.U,
            free_dofs=self.free_dofs,
        )
        self.u0_hyper = np.zeros(self.n_sel)

    def _solve_hyper_rom(self, cls, param, operators):
        if cls.cur_itr == 0:
            self._initialize_hyper_rom(cls)

        return solve_rom_newton(
            operators,
            self.u0_hyper,
            param,
            residual_fn=self.hyper_rom_residual,
            **ROM_NEWTON_OPTIONS,
        )

    def hyper_rom_solver_ecsw(self, cls, param):
        return self._solve_hyper_rom(
            cls,
            param,
            self.hyper_rom_operators_ecsw,
        )

    def hyper_rom_solver_ecm(self, cls, param):
        return self._solve_hyper_rom(
            cls,
            param,
            self.hyper_rom_operators_ecm,
        )

    def hyper_rom_solver_deim(self, cls, param):
        return self._solve_hyper_rom(
            cls,
            param,
            self.hyper_rom_operators_deim,
        )
