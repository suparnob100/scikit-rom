"""Heated bar with conductivity 1 + mu u: the matrix depends on the solution. Steady and nonlinear."""

import os

import numpy as np
from skfem import asm, condense, solve

from skrom.rom.hyperreduction import create_hyperreduced_bilinear_form, create_hyperreduced_linear_form

from skrom.problem_classes.masterclass import Problem, register_problem

PROBLEM_NAME = os.path.basename(os.path.dirname(__file__))

TOLERANCE = 1e-10         # stop Newton when the update is this small compared with the solution
MAX_ITERATIONS = 25


def newton(system, start):
    """Repeat: solve J d = -r and add d, until d is negligible."""
    x = start
    for _ in range(MAX_ITERATIONS):
        step = system(x)
        x = x + step
        if np.linalg.norm(step) <= TOLERANCE * np.linalg.norm(x):
            return x
    raise RuntimeError(f"Newton did not converge in {MAX_ITERATIONS} iterations.")


@register_problem(PROBLEM_NAME)
class HeatedBarNonlinear(Problem):
    problem_type = "steady"

    def domain(self):
        from domain import domain_

        return domain_()

    def parameters(self, n_samples):
        from params import parameters

        return parameters(n_samples)

    def properties(self):
        return []

    def bilinear_forms(self):
        from bilinear_forms import tangent

        return [tangent]

    def linear_forms(self):
        from linear_forms import residual

        return [residual]

    def assemble_kwargs(self, u, param):
        """The fields both forms read."""
        return {"u": u, "mu": param[0]}

    def system(self, u, param):
        """Newton matrix J(u) and residual r(u)."""
        if not hasattr(self, "bar"):
            self.bar = self.domain()
        basis = self.bar["basis"]
        fields = self.assemble_kwargs(basis.interpolate(u), param)
        return asm(self.bilinear_forms()[0], basis, **fields), asm(self.linear_forms()[0], basis, **fields)

    def fom_solver(self, cls, param):
        def step(u):
            J, r = self.system(u, param)
            return solve(*condense(J, -r, D=self.bar["dirichlet_boundary_dofs"]))

        return newton(step, np.zeros(self.domain()["basis"].N))

    def rom_solver(self, cls, param):
        """The same Newton loop for the few numbers q, with u = u_ref + V q."""
        V, u_ref = cls.V_sel, cls.train_ref

        def step(q):
            J, r = self.system(u_ref + V @ q, param)
            return np.linalg.solve(V.T @ J @ V, -V.T @ r)

        return newton(step, np.zeros(V.shape[1]))

    def hyper_rom_solver_ecsw(self, cls, param):
        """Newton again, but J and r are added up over a few weighted elements only."""
        V, u_ref = cls.V_sel, cls.train_ref
        if cls.cur_itr == 0:
            bar = self.domain()
            shared = cls.hyperreduction_data, bar["basis"], V
            self.J_few = create_hyperreduced_bilinear_form(self.bilinear_forms()[0], *shared, free_dofs=bar["free_dofs"])
            self.r_few = create_hyperreduced_linear_form(self.linear_forms()[0], *shared, free_dofs=bar["free_dofs"])

        def step(q):
            u_few = self.r_few.ubasis_rom.interpolate(u_ref + V @ q)       # u on the selected elements
            fields = self.assemble_kwargs(u_few, param)
            return np.linalg.solve(self.J_few.assemble(**fields), -self.r_few.assemble(**fields))

        return newton(step, np.zeros(V.shape[1]))
