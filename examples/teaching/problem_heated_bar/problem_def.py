"""Heated bar: -((1 + mu x) u')' = 1 on [0, 1], u = 0 at both ends. Steady and linear."""

import os

import numpy as np
from skfem import asm, condense, solve

from skrom.problem_classes.masterclass import Problem, register_problem

PROBLEM_NAME = os.path.basename(os.path.dirname(__file__))


@register_problem(PROBLEM_NAME)
class HeatedBar(Problem):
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
        from bilinear_forms import diffusion

        return [diffusion]

    def linear_forms(self):
        from linear_forms import source

        return [source]

    def system(self, mu):
        """Full matrix A(mu) and load vector b."""
        if not hasattr(self, "bar"):
            self.bar = self.domain()
        basis = self.bar["basis"]
        return asm(self.bilinear_forms()[0], basis, mu=mu), asm(self.linear_forms()[0], basis)

    def fom_solver(self, cls, param):
        """Solve A u = b with both ends held at zero."""
        A, b = self.system(param[0])
        return solve(*condense(A, b, D=self.bar["dirichlet_boundary_dofs"]))

    def rom_solver(self, cls, param):
        """Put u = u_ref + V q into A u = b and multiply by V^T: a small system for q."""
        A, b = self.system(param[0])
        V, u_ref = cls.V_sel, cls.train_ref
        return np.linalg.solve(V.T @ A @ V, V.T @ (b - A @ u_ref))
