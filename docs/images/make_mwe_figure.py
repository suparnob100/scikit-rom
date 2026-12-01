"""Draw docs/images/mwe_diffusion.png, the README figure for the 1D diffusion example.

Run from the repository root:  python docs/images/make_mwe_figure.py
The model is the README's minimal working example, unchanged.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from skfem import Basis, BilinearForm, ElementLineP1, LinearForm, MeshLine
from skfem import asm, condense, solve
from skfem.helpers import dot, grad

import skrom
from skrom.rom.rom_utils import reconstruct_solution
from skrom.utils.reduced_basis import svd_mode_selector

FULL, ROM, MUTED = "#5e3c99", "#e66101", "#8a8a8a"
plt.style.use(Path(skrom.__file__).parent / "utils" / "visualization" / "publication.mplstyle")

mesh = MeshLine(np.linspace(0.0, 1.0, 201))
basis = Basis(mesh, ElementLineP1())
boundary_dofs = basis.get_dofs()
free_dofs = basis.complement_dofs(boundary_dofs)


@BilinearForm
def diffusion(u, v, w):
    conductivity = 1.0 + w["mu"] * w.x[0]          # kappa(x) = 1 + mu x
    return conductivity * dot(grad(u), grad(v))


@LinearForm
def source(v, _):
    return v


def assemble_system(mu):
    return asm(diffusion, basis, mu=mu), asm(source, basis)


def solve_fom(mu):
    matrix, vector = assemble_system(mu)
    return solve(*condense(matrix, vector, D=boundary_dofs))


training_parameters = np.linspace(0.0, 10.0, 10)
training_solutions = np.asarray([solve_fom(k) for k in training_parameters])
reference = training_solutions[:, free_dofs].mean(axis=0)
centered = training_solutions[:, free_dofs] - reference
tolerance = 1.0e-6
n_modes, modes = svd_mode_selector(centered, tolerance=tolerance)
reduced_basis = modes[:, :n_modes]
singular_values = np.linalg.svd(centered, compute_uv=False)


def solve_rom(mu):
    matrix, vector = assemble_system(mu)
    A = matrix[free_dofs][:, free_dofs]
    b = vector[free_dofs]
    q = np.linalg.solve(reduced_basis.T @ (A @ reduced_basis), reduced_basis.T @ (b - A @ reference))
    u = basis.zeros()
    u[free_dofs] = reconstruct_solution(q, reduced_basis, reference)
    return u


x = mesh.p[0]
fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 4.4), constrained_layout=True)

# (a) full model and ROM at three values of mu that were not in the training set
for mu in (1.0, 4.0, 9.0):
    u_fom, u_rom = solve_fom(mu), solve_rom(mu)
    ax1.plot(x, u_fom, color=FULL, lw=2)
    ax1.plot(x[::10], u_rom[::10], "o", color=ROM, ms=7, mec="white", mew=1.2)
    i = int(np.argmax(u_fom))
    ax1.annotate(rf"$\mu = {mu:g}$", (x[i], u_fom[i]), xytext=(0, 5), textcoords="offset points",
                 ha="center", va="bottom", fontsize=13)
ax1.plot([], [], color=FULL, lw=2, label="full model")
ax1.plot([], [], "o", color=ROM, ms=7, mec="white", mew=1.2, label=f"ROM, {n_modes} modes")
ax1.set(xlabel="$x$", ylabel="$u(x)$", title=r"(a) Solutions at unseen $\mu$")
ax1.set_ylim(top=ax1.get_ylim()[1] * 1.25)
ax1.legend(loc="upper right", fontsize=12)

# (b) how fast the snapshot singular values fall; the first n_modes are kept
idx = np.arange(1, singular_values.size + 1)
rel = np.maximum(singular_values / singular_values[0], 1e-17)
ax2.semilogy(idx, rel, "-", color=MUTED, lw=1)
ax2.semilogy(idx[:n_modes], rel[:n_modes], "o", color=ROM, ms=9, mec="white", mew=1.2, label="kept")
ax2.semilogy(idx[n_modes:], rel[n_modes:], "o", color=FULL, ms=8, mec="white", mew=1.2, label="dropped")
ax2.set(xlabel="mode $i$", ylabel=r"$\sigma_i / \sigma_1$", title="(b) Snapshot singular values")
ax2.set_xticks(idx)
ax2.minorticks_off()
ax2.legend(loc="upper right", fontsize=12)

# (c) ROM error over the whole parameter range
sweep = np.linspace(0.0, 10.0, 81)
errors = [np.linalg.norm(solve_fom(m) - solve_rom(m)) / np.linalg.norm(solve_fom(m)) for m in sweep]
for m in training_parameters:
    ax3.axvline(m, color=MUTED, lw=0.8, ls=":")
ax3.semilogy(sweep, errors, "-", color=FULL, lw=2)
ax3.text(0.5, 0.96, "dotted: training runs", transform=ax3.transAxes,
         ha="center", va="top", fontsize=12, color="#52514e")
ax3.set(xlabel=r"$\mu$", ylabel="relative error", title="(c) ROM error vs. full model")
ax3.set_ylim(1e-10, 1e-4)

out = Path(__file__).with_name("mwe_diffusion.png")
fig.savefig(out, dpi=150)
u4 = solve_fom(4.0)
print("test mu=4 error:", f"{np.linalg.norm(u4 - solve_rom(4.0)) / np.linalg.norm(u4):.1e}")
print("wrote", out, "| modes:", n_modes, "| max error:", f"{max(errors):.1e}")
