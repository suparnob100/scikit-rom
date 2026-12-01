"""FOM, POD-ROM, and GNAT solvers for transient 1-D viscous Burgers flow."""

from __future__ import annotations

import os

import numpy as np
from scipy.sparse.linalg import spsolve
from skfem import asm

from skrom.problem_classes.masterclass import Problem, register_problem
from skrom.rom import (
    collect_hyperreduction_snapshots,
    create_hyperreduced_bilinear_form,
    create_hyperreduced_linear_form,
    train_hyperreduction,
)
from skrom.rom.rom_utils import reconstruct_solution
from skrom.utils.reduced_basis.svd import svd_mode_selector


PROBLEM_NAME = os.path.basename(os.path.dirname(__file__))
_MAX_NONLINEAR_UPDATES = 20
_NONLINEAR_TOLERANCE = 1.0e-11


def _assembly_fields(basis, state, previous, viscosity, dt):
    return {
        "state": basis.interpolate(state),
        "previous": basis.interpolate(previous),
        "viscosity": float(viscosity),
        "dt": float(dt),
    }


def _reference_history(data, reference):
    basis = data["basis"]
    if reference is None:
        return np.zeros((data["nt"], basis.N), dtype=float)
    reference = np.asarray(reference, dtype=float)
    if reference.ndim == 1:
        if reference.size != basis.N:
            raise ValueError("reference vector must contain one value per DOF.")
        return np.broadcast_to(reference, (data["nt"], basis.N)).copy()
    if reference.shape != (data["nt"], basis.N):
        raise ValueError(
            "reference history must have shape "
            f"({data['nt']}, {basis.N}), got {reference.shape}."
        )
    return reference


def _compact_trial_basis(data, trial_basis):
    basis = data["basis"]
    free = data["free_dofs"]
    trial_basis = np.asarray(trial_basis, dtype=float)
    if trial_basis.ndim != 2:
        raise ValueError("trial_basis must be a two-dimensional array.")
    if trial_basis.shape[0] == basis.N:
        return trial_basis[free]
    if trial_basis.shape[0] != free.size:
        raise ValueError(
            "trial_basis must be stored either on all DOFs or on free DOFs."
        )
    return trial_basis


def _state_from_coordinates(data, coordinates, trial_basis, reference, step):
    free = data["free_dofs"]
    state = reference[step].copy()
    state[free] = reference[step, free] + trial_basis @ coordinates
    return state


def _publish_domain_data(cls, data):
    cls.free_dofs = np.asarray(data["free_dofs"], dtype=np.intp)
    cls.dt = float(data["dt"])
    cls.nt = int(data["nt"])
    cls.t = np.asarray(data["t"])
    cls.Nh = int(data["basis"].N)


def _current_reference(cls):
    reference = np.asarray(cls.test_ref, dtype=float)
    if reference.ndim == 3:
        return reference[cls.cur_itr]
    return reference


def solve_fom(data, viscosity, *, collect_residuals=False):
    """Integrate the FOM and optionally collect Newton residual snapshots."""
    from bilinear_forms import jacobian
    from linear_forms import residual
    from properties import initial_condition

    basis = data["basis"]
    free = data["free_dofs"]
    state = initial_condition(basis.doflocs[0])
    state[np.setdiff1d(np.arange(basis.N), free)] = 0.0
    history = np.zeros((data["nt"], basis.N))
    history[0] = state
    snapshots = []

    for step in range(1, data["nt"]):
        previous = state.copy()
        for iteration in range(_MAX_NONLINEAR_UPDATES + 1):
            fields = _assembly_fields(
                basis, state, previous, viscosity, data["dt"]
            )
            vector = asm(residual, basis, **fields)
            free_vector = vector[free]
            residual_norm = np.linalg.norm(free_vector)
            if residual_norm < _NONLINEAR_TOLERANCE:
                break
            if collect_residuals:
                snapshots.append(free_vector.copy())
            if iteration == _MAX_NONLINEAR_UPDATES:
                raise RuntimeError(
                    "FOM Newton solve failed to converge at "
                    f"step {step} for viscosity={float(viscosity):.6g} "
                    f"after {_MAX_NONLINEAR_UPDATES} updates "
                    f"(residual norm={residual_norm:.3e})."
                )
            matrix = asm(jacobian, basis, **fields)
            update = spsolve(matrix[free][:, free], -free_vector)
            if not np.all(np.isfinite(update)):
                raise RuntimeError(
                    "FOM Newton solve produced a non-finite update at "
                    f"step {step} for viscosity={float(viscosity):.6g}."
                )
            state[free] += update
        history[step] = state
    return history, snapshots


def solve_pod_rom(data, viscosity, trial_basis, *, reference=None):
    """Integrate the Galerkin POD-ROM and return reduced coordinates."""
    from bilinear_forms import jacobian
    from linear_forms import residual
    from properties import initial_condition

    basis = data["basis"]
    free = data["free_dofs"]
    trial_basis = _compact_trial_basis(data, trial_basis)
    reference = _reference_history(data, reference)
    initial = initial_condition(basis.doflocs[0])[free]
    coordinates = trial_basis.T @ (initial - reference[0, free])
    coordinate_history = np.zeros((data["nt"], trial_basis.shape[1]))
    coordinate_history[0] = coordinates

    for step in range(1, data["nt"]):
        previous = _state_from_coordinates(
            data, coordinate_history[step - 1], trial_basis, reference, step - 1
        )
        for iteration in range(_MAX_NONLINEAR_UPDATES + 1):
            state = _state_from_coordinates(
                data, coordinates, trial_basis, reference, step
            )
            fields = _assembly_fields(
                basis, state, previous, viscosity, data["dt"]
            )
            vector = asm(residual, basis, **fields)[free]
            reduced_residual = trial_basis.T @ vector
            residual_norm = np.linalg.norm(reduced_residual)
            if residual_norm < _NONLINEAR_TOLERANCE:
                break
            if iteration == _MAX_NONLINEAR_UPDATES:
                raise RuntimeError(
                    "POD-ROM Newton solve failed to converge at "
                    f"step {step} for viscosity={float(viscosity):.6g} "
                    f"after {_MAX_NONLINEAR_UPDATES} updates "
                    f"(residual norm={residual_norm:.3e})."
                )
            matrix = asm(jacobian, basis, **fields)[free][:, free]
            reduced_jacobian = trial_basis.T @ (matrix @ trial_basis)
            update = np.linalg.solve(reduced_jacobian, -reduced_residual)
            if not np.all(np.isfinite(update)):
                raise RuntimeError(
                    "POD-ROM Newton solve produced a non-finite update at "
                    f"step {step} for viscosity={float(viscosity):.6g}."
                )
            coordinates += update
        coordinate_history[step] = coordinates
    return coordinate_history


def train_gnat(data, residual_snapshots, n_modes=10, n_samples=20):
    training_matrix = collect_hyperreduction_snapshots(
        "gnat", residual_snapshots
    )
    return train_hyperreduction(
        "gnat",
        training_matrix,
        basis=data["basis"],
        free_dofs=data["free_dofs"],
        n_modes=n_modes,
        n_samples=n_samples,
        normalize_snapshots=True,
    )


def solve_gnat(data, viscosity, trial_basis, gnat_data, *, reference=None):
    """Integrate using sampled residual/Jacobian rows and GNAT updates."""
    from bilinear_forms import jacobian
    from linear_forms import residual
    from properties import initial_condition

    basis = data["basis"]
    free = data["free_dofs"]
    trial_basis = _compact_trial_basis(data, trial_basis)
    if gnat_data.interpolation_matrix.shape[0] < trial_basis.shape[1]:
        raise ValueError("GNAT needs at least one residual mode per trial coordinate.")
    reference = _reference_history(data, reference)
    residual_form = create_hyperreduced_linear_form(
        residual, gnat_data, basis, trial_basis, free_dofs=free
    )
    jacobian_form = create_hyperreduced_bilinear_form(
        jacobian, gnat_data, basis, trial_basis, free_dofs=free
    )
    active_basis = residual_form.ubasis_rom
    initial = initial_condition(basis.doflocs[0])[free]
    coordinates = trial_basis.T @ (initial - reference[0, free])
    coordinate_history = np.zeros((data["nt"], trial_basis.shape[1]))
    coordinate_history[0] = coordinates

    for step in range(1, data["nt"]):
        previous = _state_from_coordinates(
            data, coordinate_history[step - 1], trial_basis, reference, step - 1
        )
        last_update_norm = np.nan
        last_gradient_norm = np.nan
        for iteration in range(_MAX_NONLINEAR_UPDATES + 1):
            state = _state_from_coordinates(
                data, coordinates, trial_basis, reference, step
            )
            fields = {
                "state": active_basis.interpolate(state),
                "previous": active_basis.interpolate(previous),
                "viscosity": float(viscosity),
                "dt": data["dt"],
            }
            sampled_residual = residual_form.sampled_assembly(**fields)
            approximated_residual = (
                gnat_data.interpolation_matrix @ sampled_residual
            )
            residual_norm = np.linalg.norm(approximated_residual)
            if residual_norm < _NONLINEAR_TOLERANCE:
                break
            sampled_jacobian = jacobian_form.sampled_projected_assembly(
                **fields
            )
            approximated_jacobian = (
                gnat_data.interpolation_matrix @ sampled_jacobian
            )
            last_gradient_norm = np.linalg.norm(
                approximated_jacobian.T @ approximated_residual
            )
            if last_gradient_norm < _NONLINEAR_TOLERANCE:
                break
            if iteration == _MAX_NONLINEAR_UPDATES:
                raise RuntimeError(
                    "GNAT Gauss-Newton solve failed to converge at "
                    f"step {step} for viscosity={float(viscosity):.6g} "
                    f"after {_MAX_NONLINEAR_UPDATES} updates "
                    f"(residual norm={residual_norm:.3e}, "
                    f"gradient norm={last_gradient_norm:.3e}, "
                    f"last update norm={last_update_norm:.3e})."
                )
            update = gnat_data.gnat_step(sampled_residual, sampled_jacobian)
            if not np.all(np.isfinite(update)):
                raise RuntimeError(
                    "GNAT Gauss-Newton solve produced a non-finite update at "
                    f"step {step} for viscosity={float(viscosity):.6g}."
                )
            coordinates += update
            last_update_norm = np.linalg.norm(update)
        coordinate_history[step] = coordinates
    return coordinate_history


def run_example():
    from domain import domain_
    from params import parameters

    data = domain_()
    values, _, train_mask, test_mask = parameters()
    histories = []
    residual_snapshots = []
    for viscosity in values[train_mask, 0]:
        history, residuals = solve_fom(
            data, viscosity, collect_residuals=True
        )
        histories.append(history)
        residual_snapshots.extend(residuals)
    histories = np.asarray(histories)
    reference = histories.mean(axis=0)
    snapshot_matrix = (histories - reference).reshape(-1, histories.shape[-1])
    n_sel, basis = svd_mode_selector(
        snapshot_matrix,
        tolerance=1.0e-6,
        modes=False,
    )
    trial_basis = basis[:, :n_sel]
    n_residual_modes = n_sel + 2
    gnat_data = train_gnat(
        data,
        residual_snapshots,
        n_modes=n_residual_modes,
        n_samples=2 * n_residual_modes,
    )
    test_viscosity = float(values[test_mask, 0][0])
    fom, _ = solve_fom(data, test_viscosity)
    rom_coordinates = solve_pod_rom(
        data, test_viscosity, trial_basis, reference=reference
    )
    gnat_coordinates = solve_gnat(
        data, test_viscosity, trial_basis, gnat_data, reference=reference
    )
    rom = reconstruct_solution(rom_coordinates, trial_basis, reference)
    gnat = reconstruct_solution(gnat_coordinates, trial_basis, reference)
    return {
        "domain": data,
        "viscosity": test_viscosity,
        "fom": fom,
        "rom": rom,
        "gnat": gnat,
        "gnat_data": gnat_data,
        "rom_error": float(np.linalg.norm(fom - rom) / np.linalg.norm(fom)),
        "gnat_error": float(np.linalg.norm(fom - gnat) / np.linalg.norm(fom)),
    }


@register_problem(PROBLEM_NAME)
class ProblemBurgersGNAT(Problem):
    def domain(self):
        from domain import domain_

        return domain_()

    def bilinear_forms(self):
        from bilinear_forms import jacobian, mass

        return [mass, jacobian]

    def linear_forms(self):
        from linear_forms import residual

        return [residual]

    def properties(self):
        from properties import initial_condition, viscosity

        return [viscosity, initial_condition]

    def parameters(self, n_samples):
        from params import parameters

        return parameters(n_samples)

    def fom_solver(self, cls, param):
        if cls.cur_itr == 0:
            self.data = self.domain()
            _publish_domain_data(cls, self.data)
            cls.gnat_residual_snapshots = []
        collect = bool(np.asarray(cls.train_mask)[cls.cur_itr])
        history, residuals = solve_fom(
            self.data,
            float(param[0]),
            collect_residuals=collect,
        )
        if collect:
            cls.gnat_residual_snapshots.extend(residuals)
        return history

    def rom_solver(self, cls, param):
        if cls.cur_itr == 0:
            self.data = self.domain()
        return solve_pod_rom(
            self.data,
            float(param[0]),
            cls.V_sel,
            reference=_current_reference(cls),
        )

    def hyper_rom_solver_gnat(self, cls, param):
        if cls.cur_itr == 0:
            self.data = self.domain()
        return solve_gnat(
            self.data,
            float(param[0]),
            cls.V_sel,
            cls.hyperreduction_data,
            reference=_current_reference(cls),
        )

    def hyper_rom_solver_deim(self, cls, param):
        raise NotImplementedError("This example focuses on GNAT.")

    def hyper_rom_solver_ecsw(self, cls, param):
        raise NotImplementedError("This example focuses on GNAT.")

    def hyper_rom_solver_ecm(self, cls, param):
        raise NotImplementedError("This example focuses on GNAT.")
