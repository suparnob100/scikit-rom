"""Two-dimensional geometrically nonlinear beam buckling.

TL;DR
-----
Compress a slender column beyond its critical load while varying Poisson's
ratio.  A fixed tiny transverse load selects one buckling branch, and
scikit-fem ``NonlinearForm`` provides the residual and consistent Newton
tangent from one energy functional.
"""

import os

import numpy as np
from skfem import condense

from skrom.fom.fem_utils import load_domain
from skrom.problem_classes.masterclass import Problem, register_problem
from skrom.rom import create_hyperreduced_nonlinear_form
from skrom.rom.rom_utils import reconstruct_solution
from skrom.utils import (
    NewtonLinearSystem,
    solve_newton_continuation,
    solve_rom_newton,
)


PROBLEM_NAME = os.path.basename(os.path.dirname(__file__))
FOM_NEWTON_OPTIONS = {
    "nsteps": 16,
    "tol": 1e-8,
    "maxit": 30,
    "linear_backend": "petsc",
    "linear_method": "preonly",
    "petsc_pc": "lu",
    "verbose": False,
}
ROM_NEWTON_OPTIONS = {
    "tol": 1e-8,
    "maxit": 40,
    "linear_backend": "auto",
    "line_search": True,
    "verbose": False,
}


@register_problem(PROBLEM_NAME)
class ProblemBeamBuckling(Problem):
    """Projection-based ROM for the buckled equilibrium branch."""

    checkpoint_version = "beam_buckling_poisson_ratio_v2"

    def domain(self):
        """Return the slender column discretization and constraints."""
        from domain import domain_

        return domain_()

    def bilinear_forms(self):
        """Return the nonlinear total-potential energy."""
        from nonlinear_forms import buckling_energy

        return [buckling_energy]

    def linear_forms(self):
        """Return the same energy-backed nonlinear form for residual workflows."""
        from nonlinear_forms import buckling_energy

        return [buckling_energy]

    def properties(self):
        """Return the material-parameter helper."""
        from properties import lame_parameters

        return [lame_parameters]

    def parameters(self, n_samples):
        """Return training and test Poisson ratios."""
        from params import parameters

        return parameters(n_samples)

    def material_coefficients(self, param):
        """Return Lame parameters for the sampled Poisson ratio."""
        return self.properties()[0](poissons_ratio=float(param[0]))

    @staticmethod
    def lateral_load():
        """Return the fixed load selecting the positive buckling branch."""
        from properties import LATERAL_IMPERFECTION_LOAD

        return LATERAL_IMPERFECTION_LOAD

    def _assemble(self, u, param, load_factor: float = 1.0):
        """Assemble the tangent and residual in one autodiff operation."""
        mu, lmbda = self.material_coefficients(param)
        tangent, correction_rhs = self.energy.assemble(
            self.basis,
            x=np.asarray(u),
            mu=mu,
            lmbda=lmbda,
            lateral_load=load_factor * self.lateral_load(),
        )
        return tangent, -np.asarray(correction_rhs)

    def assemble_kwargs(self, u, param):
        """Return arguments shared by ECM residual snapshot extraction."""
        mu, lmbda = self.material_coefficients(param)
        return {
            "x": np.asarray(u),
            "mu": mu,
            "lmbda": lmbda,
            "lateral_load": self.lateral_load(),
        }

    def fom_operators(self, u, param):
        """Assemble the full-order Newton tangent."""
        return self._assemble(u, param)[0]

    def fom_rhs(self, u, param):
        """Assemble the full-order nonlinear residual."""
        return self._assemble(u, param)[1]

    def _prepare_load_step(self, u, load_factor, _param):
        """Apply displacement-controlled compression at the current load step."""
        u[self.left_dofs.all()] = 0.0
        u[self.right_dofs.nodal["u^1"]] = (
            -load_factor * self.axial_shortening
        )
        u[self.right_dofs.nodal["u^2"]] = 0.0

    def _fom_newton_system(self, u, load_factor, param):
        """Return the condensed correction system for one Newton iteration."""
        tangent, residual = self._assemble(u, param, load_factor)
        tangent_free, rhs_free, _, free_dofs = condense(
            tangent,
            -residual,
            I=self.free_dofs,
        )
        return NewtonLinearSystem(
            tangent_free,
            rhs_free,
            solution_indices=free_dofs,
        )

    def fom_solver(self, cls, param):
        """Solve one buckled full-order equilibrium state."""
        if cls.cur_itr == 0:
            load_domain(self)
            self.energy = self.bilinear_forms()[0]
            self.u0 = self.basis.zeros()

        return solve_newton_continuation(
            self._fom_newton_system,
            self.u0,
            param,
            prepare_step_fn=self._prepare_load_step,
            **FOM_NEWTON_OPTIONS,
        )

    def reduced_operators(self, u_rom, param):
        """Project the consistent tangent and residual onto the POD basis."""
        u_full = reconstruct_solution(u_rom, self.U, self.reference)
        tangent, residual = self._assemble(u_full, param)
        U_free = self.U[self.free_dofs]
        tangent_free = tangent[self.free_dofs][:, self.free_dofs]
        return (
            U_free.T @ (tangent_free @ U_free),
            U_free.T @ residual[self.free_dofs],
        )

    def reduced_residual(self, u_rom, param):
        """Project only the residual for ROM line-search trials."""
        u_full = reconstruct_solution(u_rom, self.U, self.reference)
        residual = self._assemble(u_full, param)[1]
        return self.U[self.free_dofs].T @ residual[self.free_dofs]

    def rom_solver(self, cls, param):
        """Solve the reduced buckling equilibrium problem."""
        if cls.cur_itr == 0:
            load_domain(self)
            self.energy = self.bilinear_forms()[0]
            self.U = cls.V_sel
            self.reference = cls.train_ref

        nearest = np.argmin(
            np.linalg.norm(cls.param_list[cls.train_mask] - param, axis=1)
        )
        u0_rom = self.U.T @ (
            cls.fos_solutions[cls.train_mask][nearest] - self.reference
        )
        return solve_rom_newton(
            self.reduced_operators,
            u0_rom,
            param,
            residual_fn=self.reduced_residual,
            **ROM_NEWTON_OPTIONS,
        )

    def hyper_rom_solver_deim(self, cls, param):
        """DEIM is outside the scope of this focused autodiff example."""
        raise NotImplementedError("This example demonstrates ROM and ECM.")

    def hyper_rom_solver_ecsw(self, cls, param):
        """ECSW is outside the scope of this focused autodiff example."""
        raise NotImplementedError("This example demonstrates ROM and ECM.")

    def hyper_rom_solver_ecm(self, cls, param):
        """Solve the ECM hyper-reduced buckling equilibrium problem."""
        if cls.cur_itr == 0:
            load_domain(self)
            self.U = cls.V_sel
            self.reference = cls.train_ref
            self.hyperreduction_data = cls.hyperreduction_data
            self.energy_ecm = create_hyperreduced_nonlinear_form(
                self.bilinear_forms()[0],
                self.hyperreduction_data,
                self.basis,
                self.U,
                free_dofs=self.free_dofs,
            )

        nearest = np.argmin(
            np.linalg.norm(cls.param_list[cls.train_mask] - param, axis=1)
        )
        u0_rom = self.U.T @ (
            cls.fos_solutions[cls.train_mask][nearest] - self.reference
        )
        return solve_rom_newton(
            self._ecm_reduced_operators,
            u0_rom,
            param,
            residual_fn=self._ecm_reduced_residual,
            **ROM_NEWTON_OPTIONS,
        )

    def _assemble_ecm(self, u_rom, param):
        """Assemble the ECM-weighted tangent and residual."""
        u_full = reconstruct_solution(u_rom, self.U, self.reference)
        mu, lmbda = self.material_coefficients(param)
        return self.energy_ecm.assemble(
            u_full,
            mu=mu,
            lmbda=lmbda,
            lateral_load=self.lateral_load(),
        )

    def _ecm_reduced_operators(self, u_rom, param):
        """Project the ECM tangent and residual."""
        return self._assemble_ecm(u_rom, param)

    def _ecm_reduced_residual(self, u_rom, param):
        """Project only the ECM residual for line-search trials."""
        u_full = reconstruct_solution(u_rom, self.U, self.reference)
        mu, lmbda = self.material_coefficients(param)
        return self.energy_ecm.residual(
            u_full,
            mu=mu,
            lmbda=lmbda,
            lateral_load=self.lateral_load(),
        )
