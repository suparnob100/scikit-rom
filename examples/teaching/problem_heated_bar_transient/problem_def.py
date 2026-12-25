"""Transient heated bar: u_t - ((1 + mu x) u')' = 1, u = 0 at the start and at both ends. Time dependent."""

import os

import numpy as np
from scipy.sparse.linalg import splu
from skfem import asm

from skrom.problem_classes.masterclass import Problem, register_problem

PROBLEM_NAME = os.path.basename(os.path.dirname(__file__))

DT = 0.005                # time step
N_STEPS = 60              # the bar is close to its steady state at t = 0.3


@register_problem(PROBLEM_NAME)
class HeatedBarTransient(Problem):
    problem_type = "time_dependent"
    rom_time_axis = 0                    # rom_solver returns one row of q per time

    def domain(self):
        from domain import domain_

        return domain_()

    def parameters(self, n_samples):
        from params import parameters

        return parameters(n_samples)

    def properties(self):
        return []

    def bilinear_forms(self):
        from bilinear_forms import diffusion, mass

        return [diffusion, mass]

    def linear_forms(self):
        from linear_forms import source

        return [source]

    def system(self, mu):
        """Mass matrix M, diffusion matrix A(mu) and load vector b."""
        if not hasattr(self, "bar"):
            self.bar = self.domain()
        basis = self.bar["basis"]
        diffusion, mass = self.bilinear_forms()
        return asm(mass, basis), asm(diffusion, basis, mu=mu), asm(self.linear_forms()[0], basis)

    def fom_solver(self, cls, param):
        """Implicit Euler: (M / DT + A) u_new = M / DT u_old + b. Returns one row per time."""
        M, A, b = self.system(param[0])
        free = self.bar["free_dofs"]
        lu = splu((M / DT + A)[free][:, free].tocsc())
        history = np.zeros((N_STEPS + 1, len(b)))
        for n in range(N_STEPS):
            history[n + 1, free] = lu.solve((M @ history[n] / DT + b)[free])
        return history

    def rom_solver(self, cls, param):
        """The same time steps for the few numbers q, with u = u_ref + V q and u_ref the initial state."""
        M, A, b = self.system(param[0])
        V, u_ref = cls.V_sel, cls.train_ref
        Mr = V.T @ M @ V / DT
        step = np.linalg.inv(Mr + V.T @ A @ V)
        load = V.T @ (b - A @ u_ref)
        q = np.zeros((N_STEPS + 1, V.shape[1]))
        for n in range(N_STEPS):
            q[n + 1] = step @ (Mr @ q[n] + load)
        return q
