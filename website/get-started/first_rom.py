import numpy as np
from skfem import Basis, BilinearForm, ElementLineP1, LinearForm, MeshLine
from skfem import asm, condense, solve
from skfem.helpers import dot, grad

from skrom.rom.rom_utils import reconstruct_solution
from skrom.utils.reduced_basis import svd_mode_selector

# Full-order model: -(kappa u')' = 1 on [0, 1], u(0) = u(1) = 0, kappa(x) = 1 + mu x.
mesh = MeshLine(np.linspace(0.0, 1.0, 201))
basis = Basis(mesh, ElementLineP1())
boundary_dofs = basis.get_dofs()
free_dofs = basis.complement_dofs(boundary_dofs)


@BilinearForm
def diffusion(u, v, w):
    conductivity = 1.0 + w["mu"] * w.x[0]
    return conductivity * dot(grad(u), grad(v))


@LinearForm
def source(v, _):
    return v


def assemble_system(mu):
    return asm(diffusion, basis, mu=mu), asm(source, basis)


def solve_fom(mu):
    matrix, vector = assemble_system(mu)
    return solve(*condense(matrix, vector, D=boundary_dofs))


# Offline: snapshots at 10 training values, centred, compressed by SVD.
training_parameters = np.linspace(0.0, 10.0, 10)
snapshots = np.asarray([solve_fom(mu) for mu in training_parameters])
reference = snapshots[:, free_dofs].mean(axis=0)
n_modes, modes = svd_mode_selector(
    snapshots[:, free_dofs] - reference,
    tolerance=1.0e-6,
)
V = modes[:, :n_modes]


# Online: Galerkin projection onto V, an n_modes x n_modes solve.
def solve_rom(mu):
    matrix, vector = assemble_system(mu)
    A = matrix[free_dofs][:, free_dofs]
    b = vector[free_dofs]
    coordinates = np.linalg.solve(V.T @ A @ V, V.T @ (b - A @ reference))
    u = basis.zeros()
    u[free_dofs] = reconstruct_solution(coordinates, V, reference)
    return u


u_fom, u_rom = solve_fom(4.0), solve_rom(4.0)
error = np.linalg.norm(u_fom - u_rom) / np.linalg.norm(u_fom)
print(f"Selected modes: {n_modes}")
print(f"Relative error at mu = 4.0: {error:.1e}")

from skrom.rom.rom_error_est import (
    compute_rom_error_metrics_flat,
    generate_rom_error_report,
)

test_parameters = np.random.default_rng(0).uniform(0.0, 10.0, 20)
fom_solutions = np.asarray([solve_fom(mu) for mu in test_parameters])
rom_solutions = np.asarray([solve_rom(mu) for mu in test_parameters])

metrics = compute_rom_error_metrics_flat(fom_solutions, rom_solutions)
generate_rom_error_report(metrics, name="ROM accuracy report: 1D diffusion")
