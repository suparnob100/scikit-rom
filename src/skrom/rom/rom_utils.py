"""General ROM workflow utilities.

TL;DR
-----
This module provides sampling, basis updates, reconstruction, data loading, Newton solvers, and residual collection helpers.

Notes
-----
These utilities support both standard ROM solves and hyper-reduction training paths.
"""

import importlib
import warnings
from pathlib import Path

import numpy as np
from scipy.linalg import qr
from scipy.sparse import csr_matrix, issparse
from scipy.stats.qmc import LatinHypercube, Sobol
from skrom.utils.newton import (
    handle_newton_nonconvergence,
    solve_newton_linear_system,
    validate_newton_options,
)


def cache_rom_result(problem, name, solutions, errors=None, speedups=None):
    """Store one completed ROM result without retaining mutable aliases.

    TL;DR
    -----
    Preserve named ROM and hyper-ROM outputs so later runs do not overwrite
    data needed by comparison and visualization utilities.
    """
    registry = getattr(problem, "rom_results", None)
    if registry is None:
        registry = {}
        problem.rom_results = registry
    registry[str(name)] = {
        "solutions": np.asarray(solutions).copy(),
        "relative_errors": (
            None if errors is None else np.asarray(errors, dtype=float).copy()
        ),
        "speedups": (
            None
            if speedups is None
            else np.asarray(speedups, dtype=float).copy()
        ),
    }
    return registry[str(name)]


def train_test_split(N_snap, N_sel=None, train_percentage=0.8):
    """Create boolean masks that split snapshot indices into train and test sets.
    
    TL;DR
    -----
    Create boolean masks that split snapshot indices into train and test sets.
    
    Parameters
    ----------
    N_snap : int
        Count of snapshots.
    N_sel : int or None
        Count of indices to select before the split. If None, use all indices.
        The others are in neither set.
    train_percentage : float
        Fraction of the selected indices assigned to the train set.
    
    Returns
    -------
    train_mask : ndarray[bool], shape (N_snap,)
        Mask for train indices.
    test_mask : ndarray[bool], shape (N_snap,)
        Mask for test indices.
    """
    indices = np.random.permutation(N_snap)

    if N_sel is not None:
        indices = np.random.choice(indices, N_sel, replace=False)

    train_set_size = int(len(indices) * train_percentage)

    train_mask = np.zeros(N_snap, dtype=bool)
    test_mask = np.zeros(N_snap, dtype=bool)

    train_mask[indices[:train_set_size]] = True
    test_mask[indices[train_set_size:]] = True

    return train_mask, test_mask


def latin_hypercube_train_test_split(N_snap, train_percentage=0.8):
    """Create train/test masks by ordering indices from a Latin hypercube draw.
    
    TL;DR
    -----
    Create train/test masks by ordering indices from a Latin hypercube draw.
    
    Parameters
    ----------
    N_snap : int
        Count of snapshots.
    train_percentage : float
        Fraction assigned to the train set.
    
    Returns
    -------
    train_mask : ndarray[bool], shape (N_snap,)
        Mask for train indices.
    test_mask : ndarray[bool], shape (N_snap,)
        Mask for test indices.
    """
    LHS_indices = np.argsort(LatinHypercube(d=1).random(N_snap)[:, 0])

    train_set_size = int(N_snap * train_percentage)

    train_mask = np.zeros(N_snap, dtype=bool)
    test_mask = np.zeros(N_snap, dtype=bool)

    train_mask[LHS_indices[:train_set_size]] = True
    test_mask[LHS_indices[train_set_size:]] = True

    return train_mask, test_mask


def sobol_train_test_split(N_snap, train_percentage=0.8):
    """Create train/test masks by ordering indices from a Sobol draw.
    
    TL;DR
    -----
    Create train/test masks by ordering indices from a Sobol draw.
    
    Parameters
    ----------
    N_snap : int
        Count of snapshots.
    train_percentage : float
        Fraction assigned to the train set.
    
    Returns
    -------
    train_mask : ndarray[bool], shape (N_snap,)
        Mask for train indices.
    test_mask : ndarray[bool], shape (N_snap,)
        Mask for test indices.
    """
    m = int(np.ceil(np.log2(N_snap)))
    sobol_gen = Sobol(d=1)

    sobol_indices = sobol_gen.random_base2(m=m)
    sobol_indices = sobol_indices.flatten()[:N_snap]
    sobol_indices = np.argsort(sobol_indices)

    train_set_size = int(N_snap * train_percentage)

    train_mask = np.zeros(N_snap, dtype=bool)
    test_mask = np.zeros(N_snap, dtype=bool)

    train_mask[sobol_indices[:train_set_size]] = True
    test_mask[sobol_indices[train_set_size:]] = True

    return train_mask, test_mask


def generate_sobol(
    dimensions,
    num_points,
    bounds,
    *,
    seed: int | None = None,
    scramble: bool = True,
):
    """Generate Sobol samples and scale them to bounds.
    
    TL;DR
    -----
    Generate Sobol samples and scale them to bounds.
    
    Parameters
    ----------
    dimensions : int
        Count of parameters.
    num_points : int
        Count of samples. Input is used as 2**m with m = log2(num_points).
    bounds : list[tuple[float, float]]
        (lower, upper) for each parameter.
    
    Returns
    -------
    scaled_samples : ndarray, shape (num_points, dimensions)
        Samples in parameter space.
    """
    if not isinstance(dimensions, (int, np.integer)) or dimensions <= 0:
        raise ValueError("dimensions must be a positive integer.")
    if not isinstance(num_points, (int, np.integer)) or num_points <= 0:
        raise ValueError("num_points must be a positive integer.")

    limits = np.asarray(bounds, dtype=float)
    if limits.shape != (dimensions, 2):
        raise ValueError(
            f"bounds must have shape ({dimensions}, 2), got {limits.shape}."
        )
    if np.any(limits[:, 1] < limits[:, 0]):
        raise ValueError(
            "Each upper bound must be greater than or equal to its lower bound."
        )

    sobol = Sobol(d=dimensions, scramble=scramble, seed=seed)
    exponent = int(np.ceil(np.log2(num_points)))
    samples = sobol.random_base2(m=exponent)[:num_points]
    return samples * (limits[:, 1] - limits[:, 0]) + limits[:, 0]


def generate_lhs(dimensions, num_points, bounds, seed=None):
    """Generate Latin hypercube samples and scale them to bounds.
    
    TL;DR
    -----
    Generate Latin hypercube samples and scale them to bounds.
    
    Parameters
    ----------
    dimensions : int
        Count of parameters.
    num_points : int
        Count of samples.
    bounds : list[tuple[float, float]]
        (lower, upper) for each parameter.
    seed : int, optional
        Seed of the generator: the same seed gives the same samples, so stored full-model runs are found
        again. None draws fresh samples each call.
    
    Returns
    -------
    scaled_samples : ndarray, shape (num_points, dimensions)
        Samples in parameter space.
    """
    limits = np.asarray(bounds, dtype=float)
    if limits.shape != (dimensions, 2):
        raise ValueError(f"bounds must have shape ({dimensions}, 2), got {limits.shape}.")
    if np.any(limits[:, 1] < limits[:, 0]):
        raise ValueError("Each upper bound must be greater than or equal to its lower bound.")
    try:
        lhs_dist = LatinHypercube(d=dimensions, rng=seed)
    except TypeError:                       # SciPy < 1.15 names it seed
        lhs_dist = LatinHypercube(d=dimensions, seed=seed)
    samples = lhs_dist.random(n=num_points)
    return samples * (limits[:, 1] - limits[:, 0]) + limits[:, 0]


def generate_gaussian_samples(dimensions, num_points, bounds, seed=None):
    """Generate samples from normal draws based on bounds.
    
    TL;DR
    -----
    Generate samples from normal draws based on bounds.
    
    Notes
    -----
    Mean is (lower+upper)/2.
    Std is (upper-lower)/5.
    
    Parameters
    ----------
    dimensions : int
        Count of parameters.
    num_points : int
        Count of samples.
    bounds : list[tuple[float, float]]
        (lower, upper) for each parameter.
    seed : int, optional
        Seed of the generator (numpy.random.default_rng): the same seed gives the same samples. None keeps
        the previous behaviour and draws from NumPy's global random state.
    
    Returns
    -------
    samples : ndarray, shape (num_points, dimensions)
        Samples from normal draws. No clipping is applied.
    """
    samples = np.zeros((num_points, dimensions))
    means = []
    std_devs = []

    for lower, upper in bounds:
        mean = (upper + lower) / 2
        std_dev = (upper - lower) / 5
        means.append(mean)
        std_devs.append(std_dev)

    rng = np.random if seed is None else np.random.default_rng(seed)
    for i in range(dimensions):
        samples[:, i] = rng.normal(loc=means[i], scale=std_devs[i], size=num_points)

    return samples


def update_basis(V, W_mu, max_modes=5):
    """Update a basis by deflating snapshots and appending modes from an SVD.
    
    TL;DR
    -----
    Update a basis by deflating snapshots and appending modes from an SVD.
    
    Steps
    -----
    1) Deflate snapshots: W_deflated = W_mu - V(V^T W_mu)
    2) Compute SVD of W_deflated
    3) Append up to max_modes left singular vectors, leaving out directions that are
       round-off: singular values below 1e-12 times the norm of W_mu
    4) Re-orthonormalize by QR
    
    Parameters
    ----------
    V : ndarray, shape (N_h, r_old)
        Basis matrix.
    W_mu : ndarray, shape (N_h, N_t)
        Snapshot matrix for one parameter value.
    max_modes : int
        Cap on appended modes.
    
    Returns
    -------
    V_new : ndarray, shape (N_h, r_old + k)
        Updated basis matrix. ``k`` is 0 when V already contains the snapshots.
    """
    W_deflated = W_mu - V @ (V.T @ W_mu)

    U_new, s_new, _ = np.linalg.svd(W_deflated, full_matrices=False)
    norm = np.linalg.norm(W_mu)
    keep = s_new > max(1e-12, max(W_mu.shape) * np.finfo(float).eps) * norm
    U_new = U_new[:, keep][:, :max_modes]

    if U_new.shape[1] == 0:
        V_new = np.array(V)
    else:
        V_new, _ = qr(np.hstack([V, U_new]), mode="economic")

    projection_error = np.linalg.norm(W_mu - V_new @ (V_new.T @ W_mu))
    print("Projection error after update (relative):", projection_error / norm if norm > 0 else 0.0)

    return V_new


def reconstruct_solution(u_reduced, V_sel, mean, *, time_axis=None):
    """Map reduced coordinates to full coordinates and add a reference field.
    
    TL;DR
    -----
    Map reduced coordinates to full coordinates and add the reference.
    
    Parameters
    ----------
    u_reduced : ndarray
        Reduced coordinates: (r,) for one state, (n, r) or (r, n) for a history of n states.
    V_sel : ndarray, shape (N_h, r)
        Basis matrix used for reconstruction.
    mean : ndarray, shape (N_h,) or compatible
        Reference field used in centering.
    time_axis : {0, 1}, optional
        Axis of a history that counts the states: 0 for (n, r), 1 for (r, n). By default
        it is found from the shape. That is impossible when n equals r, so a
        square history without ``time_axis`` raises ValueError.
    
    Returns
    -------
    u_complete : ndarray
        Reconstructed field with the reference added: (N_h,), or (n, N_h) for a history.
    """
    u_reduced = np.asarray(u_reduced)
    r = V_sel.shape[1]
    if u_reduced.ndim == 2:
        if time_axis is None:
            if u_reduced.shape == (r, r) and r > 1:
                raise ValueError(f"The reduced history has as many states as modes ({r}), so its layout cannot be found "
                                 "from its shape. Pass time_axis=0 for (time, mode) or time_axis=1 for (mode, time).")
            time_axis = 1 if u_reduced.shape[0] == r else 0
        if time_axis not in (0, 1):
            raise ValueError(f"time_axis must be 0 or 1; got {time_axis!r}.")
        if u_reduced.shape[1 - time_axis] != r:
            raise ValueError(f"A history of shape {u_reduced.shape} with time_axis={time_axis} does not have {r} modes.")
        if time_axis == 0:
            u_reduced = u_reduced.T
    u_full = V_sel @ u_reduced

    m = mean[None, :] if u_full.ndim == 2 and mean.ndim != u_full.ndim else mean

    u_complete = u_full.T + m

    return u_complete


def reconstruct_solver_output(u_reduced, V_sel, mean, solver):
    """Reconstruct what a problem's reduced solver returned.

    TL;DR
    -----
    ``reconstruct_solution`` with the layout the problem declares: ``rom_time_axis = 0`` on the
    problem class for histories of shape (time, mode), 1 for (mode, time).

    Notes
    -----
    Without a declaration the layout is found from the shape. If there are as many times as modes,
    (mode, time) is assumed, as Studio's solvers return it, and a warning says so.
    """
    u_reduced = np.asarray(u_reduced)
    time_axis = getattr(getattr(solver, "__self__", solver), "rom_time_axis", None)
    r = V_sel.shape[1]
    if time_axis is None and r > 1 and u_reduced.shape == (r, r):
        warnings.warn(f"The reduced solver returned as many times as modes ({r}), so the layout is ambiguous; (mode, time) "
                      "is assumed. Set rom_time_axis = 0 on the problem class for (time, mode), or 1 to confirm.",
                      stacklevel=3)
        time_axis = 1
    return reconstruct_solution(u_reduced, V_sel, mean, time_axis=time_axis)


def rom_data_gen(save_kw, problem_path):
    """Save ROM outputs to a ROM_data folder.
    
    TL;DR
    -----
    Save ROM outputs to a ROM_data folder.
    
    Notes
    -----
    This function stores:
    - fos_solutions.npy
    - ROM_simulation_data.npz (all other items from save_kw)
    
    Parameters
    ----------
    save_kw : dict
        Data to save. Must contain key "fos_solutions".
    problem_path : str or Path
        Path to the problem folder.
    
    Raises
    ------
    KeyError
        If "fos_solutions" is not present in save_kw.
    """
    rom_dir = Path(problem_path) / "ROM_data"
    rom_dir.mkdir(parents=True, exist_ok=True)

    try:
        sol = save_kw.pop("fos_solutions")
    except KeyError:
        raise KeyError("rom_data_gen requires 'fos_solutions' in save_kw")

    fos_path = rom_dir / "fos_solutions.npy"
    np.save(fos_path, np.array(sol, copy=False))
    print(f"Saved full-order solution -> {fos_path.name}")

    npz_path = rom_dir / "ROM_simulation_data.npz"
    np.savez_compressed(npz_path, **save_kw)
    print(f"Saved ROM data             -> {npz_path.name}")


def load_rom_data(self, rom_data_dir: str | Path | None = None):
    """Load ROM data from a ROM_data folder.
    
    TL;DR
    -----
    Load ROM data from a ROM_data folder.
    
    Behavior
    --------
    - If self is None, return (fos_solutions, sim_data_dict).
    - If self is not None, set attributes on self and return None.
    
    Parameters
    ----------
    self : object or None
        Target instance that holds problem_name, or None for return mode.
    rom_data_dir : str | Path | None
        Path to ROM_data, or a module path string, or None for auto path.
    
    Returns
    -------
    (fos_solutions, sim_data) : tuple
        Returned only when self is None.
    """
    if self is None:
        if rom_data_dir is None:
            base = Path(__file__).resolve().parent
            rom_dir = base / self.problem_name / "ROM_data"
        else:
            rom_dir = (
                Path(rom_data_dir)
                if not isinstance(rom_data_dir, str) or Path(rom_data_dir).exists()
                else Path(importlib.import_module(str(rom_data_dir)).__file__).parent
            )

        fos_solutions = np.load(rom_dir / "fos_solutions.npy", allow_pickle=True)
        data = np.load(rom_dir / "ROM_simulation_data.npz", allow_pickle=True)
        sim_data = {name: val for name, val in data.items()}
        print(f"[load_rom_data] loaded from {_display_path(rom_dir)}")
        return fos_solutions, sim_data
    else:
        if rom_data_dir is None:
            base = Path(__file__).resolve().parent
            rom_dir = base / self.problem_name / "ROM_data"
        else:
            rom_dir = (
                Path(rom_data_dir)
                if not isinstance(rom_data_dir, str) or Path(rom_data_dir).exists()
                else Path(importlib.import_module(str(rom_data_dir)).__file__).parent
            )

        self.fos_solutions = np.load(rom_dir / "fos_solutions.npy", allow_pickle=True)
        data = np.load(rom_dir / "ROM_simulation_data.npz", allow_pickle=True)
        for name, val in data.items():
            setattr(self, name, val)
        print(f"[load_rom_data] loaded from {_display_path(rom_dir)}")


def _display_path(path: str | Path) -> Path:
    """Prefer a portable path relative to the current working directory."""
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(Path.cwd().resolve())
    except ValueError:
        return resolved


def _ensure_csr(mat):
    """Convert matrix input to CSR sparse matrix.
    
    TL;DR
    -----
    Convert matrix input to CSR sparse matrix.
    
    Parameters
    ----------
    mat : array_like or sparse matrix or 0-d object array
        Matrix input.
    
    Returns
    -------
    csr : scipy.sparse.csr_matrix
        CSR matrix view or copy.
    """
    if isinstance(mat, np.ndarray) and mat.dtype == object and mat.shape == ():
        mat = mat.item()
    return mat.tocsr() if issparse(mat) else csr_matrix(np.asarray(mat, float))


def newton_hyper_rom_solver(assemble_func, u, tol=3e-2, maxit=200, param=None):
    """Compatibility wrapper around :func:`solve_rom_newton`.

    TL;DR
    -----
    Route legacy hyper-ROM Newton calls through the shared ROM solver.
    """
    return solve_rom_newton(
        assemble_func,
        u,
        param,
        tol=tol,
        maxit=maxit,
    )


def _petsc_available() -> bool:
    """Check whether the optional PETSc solver stack is available.
    
    TL;DR
    -----
    Check whether the optional PETSc solver stack is available.
    
    
    Notes
    -----
    This helper keeps optional PETSc imports from being required at module import time.
    """
    try:
        from petsc4py import PETSc  # noqa: F401
        return True
    except Exception:
        return False


def _iter_solve_scipy(
    A: np.ndarray,
    b: np.ndarray,
    *,
    method: str = "cg",          # "cg" | "gmres" | "minres"
    rtol: float = 1e-8,
    atol: float = 0.0,
    maxit: int = 500,
    M=None,                      # optional preconditioner (scipy LinearOperator)
):
    """Solve a linear system with SciPy iterative solvers.
    
    TL;DR
    -----
    Solve a linear system with SciPy iterative solvers.
    
    Parameters
    ----------
    A : object
        Value supplied as `A` for this helper.
    b : object
        Value supplied as `b` for this helper.
    method : object
        Value supplied as `method` for this helper.
    rtol : object
        Value supplied as `rtol` for this helper.
    atol : object
        Value supplied as `atol` for this helper.
    maxit : object
        Value supplied as `maxit` for this helper.
    M : object
        Value supplied as `M` for this helper.
    
    
    """
    from scipy.sparse.linalg import cg, gmres, minres

    method = method.lower()
    if method == "cg":
        x, info = cg(A, b, rtol=rtol, atol=atol, maxiter=maxit, M=M)
    elif method == "gmres":
        x, info = gmres(A, b, rtol=rtol, atol=atol, maxiter=maxit, M=M)
    elif method == "minres":
        x, info = minres(A, b, rtol=rtol, maxiter=maxit, M=M)
    else:
        raise ValueError('method must be "cg", "gmres", or "minres"')

    if info != 0:
        raise RuntimeError(f"SciPy {method} did not converge (info={info})")
    return np.asarray(x, dtype=np.float64)


def _iter_solve_petsc(
    A: np.ndarray,
    b: np.ndarray,
    *,
    ksp_type: str = "cg",
    pc_type: str = "jacobi",
    rtol: float = 1e-8,
    atol: float = 0.0,
    maxit: int = 500,
    petsc_options: dict | None = None,
):
    """Solve a linear system with PETSc iterative solvers.
    
    TL;DR
    -----
    Solve a linear system with PETSc iterative solvers.
    
    Parameters
    ----------
    A : object
        Value supplied as `A` for this helper.
    b : object
        Value supplied as `b` for this helper.
    ksp_type : object
        Value supplied as `ksp_type` for this helper.
    pc_type : object
        Value supplied as `pc_type` for this helper.
    rtol : object
        Value supplied as `rtol` for this helper.
    atol : object
        Value supplied as `atol` for this helper.
    maxit : object
        Value supplied as `maxit` for this helper.
    petsc_options : object
        Value supplied as `petsc_options` for this helper.
    
    
    """
    if not _petsc_available():
        raise RuntimeError("PETSc not available")

    from petsc4py import PETSc
    from skrom.utils.petsc import petsc_options_scope

    A = np.asarray(A)
    b = np.asarray(b)

    n, m = A.shape
    if n != m:
        raise ValueError(f"A must be square, got {A.shape}")
    if b.shape != (n,):
        raise ValueError(f"b must have shape ({n},), got {b.shape}")

    # Dense PETSc Mat (ROM is typically dense)
    mat = PETSc.Mat().createDense([n, n], array=A, comm=PETSc.COMM_SELF)
    mat.assemble()

    rhs = PETSc.Vec().createSeq(n, comm=PETSc.COMM_SELF)
    sol = PETSc.Vec().createSeq(n, comm=PETSc.COMM_SELF)
    rhs.setArray(b)

    ksp = PETSc.KSP().create(comm=PETSc.COMM_SELF)
    ksp.setOperators(mat)
    ksp.setType(ksp_type)
    pc = ksp.getPC()
    pc.setType(pc_type)

    ksp.setTolerances(rtol=rtol, atol=atol, max_it=maxit)

    with petsc_options_scope(petsc_options):     # for this solve only
        ksp.setFromOptions()
        ksp.solve(rhs, sol)

    reason = ksp.getConvergedReason()
    if reason < 0:
        raise RuntimeError(f"PETSc KSP diverged (reason={reason}, its={ksp.getIterationNumber()})")

    return sol.getArray().copy()


def solve_linear(
    A,
    b,
    *,
    backend: str = "auto",       # "auto" | "petsc" | "scipy"
    method: str = "cg",          # for iterative backends
    rtol: float = 1e-8,
    atol: float = 0.0,
    maxit: int = 500,
    petsc_pc: str = "jacobi",
    petsc_options: dict | None = None,
):
    """Solve A x = b with a chosen backend.
    
    TL;DR
    -----
    Solve A x = b with a chosen backend.
    
    Notes
    -----
    Notes:
      - CG requires SPD.
      - MINRES requires symmetric (can be indefinite).
      - GMRES works for general matrices.
    """
    A = np.asarray(A, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)

    backend = backend.lower()
    if backend == "auto":
        if A.shape[0] <= 256:
            return np.linalg.solve(A, b)
        if _petsc_available():
            try:
                return _iter_solve_petsc(
                    A,
                    b,
                    ksp_type=method,
                    pc_type=petsc_pc,
                    rtol=rtol,
                    atol=atol,
                    maxit=maxit,
                    petsc_options=petsc_options,
                )
            except RuntimeError:
                pass
        return np.linalg.solve(A, b)

    if backend in {"numpy", "scipy"}:
        return np.linalg.solve(A, b)

    if backend == "scipy_iter":
        return _iter_solve_scipy(A, b, method=method, rtol=rtol, atol=atol, maxit=maxit)

    if backend == "petsc":
        return _iter_solve_petsc(
            A, b,
            ksp_type=method,
            pc_type=petsc_pc,
            rtol=rtol, atol=atol, maxit=maxit,
            petsc_options=petsc_options,
        )

    raise ValueError(
        'backend must be "auto", "petsc", "scipy", '
        '"numpy", or "scipy_iter"'
    )


def solve_rom_newton(
    assemble_func,
    u0,
    *args,
    tol: float = 1e-2,
    maxit: int = 100,
    alpha: float = 1.0,
    damp_freq: int = 40,
    linear_backend: str = "auto",     # "auto" | "petsc" | "scipy"
    linear_method: str = "gmres",
    linear_rtol: float = 1e-8,
    linear_atol: float = 0.0,
    linear_maxit: int = 500,
    petsc_pc: str = "jacobi",
    petsc_options: dict | None = None,
    line_search: bool = True,
    residual_fn=None,
    backtrack_factor: float = 0.5,
    max_backtracks: int = 12,
    verbose: bool = False,
    raise_on_nonconvergence: bool = True,
    **kwargs,
):
    """Solve a reduced or hyper-reduced nonlinear system with Newton's method.
    
    TL;DR
    -----
    Solve ``A delta = -r`` in reduced coordinates using the selected backend.

    ``residual_fn`` may be supplied to evaluate line-search trials without
    assembling a Jacobian.  When omitted, ``assemble_func`` is used for
    backward compatibility.
    """
    validate_newton_options(
        tol=tol,
        maxit=maxit,
        alpha=alpha,
        damp_freq=damp_freq,
    )
    if not 0.0 < backtrack_factor < 1.0:
        raise ValueError("backtrack_factor must be between zero and one.")
    if not isinstance(max_backtracks, (int, np.integer)) or max_backtracks < 0:
        raise ValueError("max_backtracks must be a non-negative integer.")

    u = np.array(u0, dtype=np.float64, copy=True)
    cur_alpha = float(alpha)
    if verbose:
        print(
            "[ROM Newton] "
            f"linear backend = {linear_backend.upper()}, "
            f"KSP = {linear_method}, PC = {petsc_pc}"
        )

    for itr in range(maxit):
        A, y = assemble_func(u, *args, **kwargs)
        A = np.asarray(A, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        if A.ndim != 2 or A.shape[0] != A.shape[1]:
            raise ValueError(f"Newton Jacobian must be square, got {A.shape}.")
        if y.shape != (A.shape[0],):
            raise ValueError(
                f"Newton residual must have shape ({A.shape[0]},), got {y.shape}."
            )
        if u.shape != y.shape:
            raise ValueError(
                f"Newton state has shape {u.shape}, but residual has shape {y.shape}."
            )
        if not np.all(np.isfinite(A)) or not np.all(np.isfinite(y)):
            raise RuntimeError(
                f"ROM Newton iteration {itr + 1} assembled non-finite values."
            )

        if itr > 0 and damp_freq and (itr % damp_freq == 0):
            cur_alpha *= 0.5
            if verbose:
                print(
                    f"[ROM Newton] iter {itr}: "
                    f"reducing alpha -> {cur_alpha:.2e}"
                )

        delta = solve_newton_linear_system(
            A, -y,
            linear_backend=linear_backend,
            linear_method=linear_method,
            linear_rtol=linear_rtol,
            linear_atol=linear_atol,
            linear_maxit=linear_maxit,
            petsc_pc=petsc_pc,
            petsc_options=petsc_options,
        )
        if not np.all(np.isfinite(delta)):
            raise RuntimeError(
                f"ROM Newton iteration {itr + 1} produced a non-finite correction."
            )

        scale = cur_alpha
        if line_search:
            merit = float(np.linalg.norm(y))
            accepted = False
            for _ in range(max_backtracks + 1):
                trial = u + scale * delta
                if residual_fn is None:
                    _, trial_residual = assemble_func(trial, *args, **kwargs)
                else:
                    trial_residual = residual_fn(trial, *args, **kwargs)
                trial_residual = np.asarray(trial_residual, dtype=np.float64)
                if trial_residual.shape != y.shape:
                    raise ValueError(
                        "Trial Newton residual has shape "
                        f"{trial_residual.shape}; expected {y.shape}."
                    )
                trial_merit = float(np.linalg.norm(trial_residual))
                if np.isfinite(trial_merit) and trial_merit < merit:
                    accepted = True
                    break
                scale *= backtrack_factor

            if not accepted:
                if np.linalg.norm(cur_alpha * delta) < tol:
                    scale = cur_alpha
                else:
                    raise RuntimeError(
                        "ROM Newton line search failed after "
                        f"{max_backtracks} backtracks."
                    )

        # Converged when the Newton correction itself is small. A step cut by the line search is
        # small even far from a solution, so its size says nothing about convergence.
        u += scale * delta
        step = cur_alpha * float(np.linalg.norm(delta))

        if verbose and (itr % 10 == 0 or step < tol):
            print(
                f"[ROM Newton] Iter {itr:2d}, correction norm = {step:.3e}, "
                f"alpha = {scale:.3e}"
            )

        if step < tol:
            return u

    return handle_newton_nonconvergence(
        u,
        solver_name="ROM Newton",
        maxit=maxit,
        raise_on_nonconvergence=raise_on_nonconvergence,
        verbose=verbose,
    )


# Compatibility alias.  New code should import solve_rom_newton from
# skrom.utils.newton.
newton_solver_rom = solve_rom_newton


################
# Hyperreduction
################

def newton_hyper_rom_solver2(
    J_rom_fn,
    rhs_rom_fn,
    u0: np.ndarray,
    *J_args,
    tol: float = 1e-2,
    maxit: int = 50,
    alpha: float = 1.0,
    damp_freq: int = 40,
    rhs_args: tuple = (),
    # Linear solve controls shared with solve_rom_newton.
    linear_backend: str = "auto",    # "auto" | "petsc" | "scipy"
    linear_method: str = "cg",       # "cg" (SPD) | "gmres" | "minres"
    linear_rtol: float = 1e-8,
    linear_atol: float = 0.0,
    linear_maxit: int = 500,
    petsc_pc: str = "jacobi",
    petsc_options: dict | None = None,
    verbose: bool = False,
    raise_on_nonconvergence: bool = True,
):
    """Hyper-ROM Newton wrapper:
      J_rom_fn(u, *J_args) -> J(u)   (dense reduced Jacobian)
      rhs_rom_fn(u, *rhs_args) -> R(u) (reduced residual)
    Solves: J(u) * delta = -R(u)
    
    TL;DR
    -----
    Hyper-ROM Newton wrapper:.
    """

    def assemble_func(u, *_, **__):
        """Assemble a reduced residual contribution for one parameter sample.
        
        TL;DR
        -----
        Assemble a reduced residual contribution for one parameter sample.
        
        Parameters
        ----------
        u : object
            Value supplied as `u` for this helper.
        *_ : object
            Value supplied as `_` for this helper.
        **__ : object
            Value supplied as `__` for this helper.
        
        
        """
        J = J_rom_fn(u, *J_args)
        R = rhs_rom_fn(u, *rhs_args)
        return J, R

    return solve_rom_newton(
        assemble_func,
        u0,
        tol=tol,
        maxit=maxit,
        alpha=alpha,
        damp_freq=damp_freq,
        linear_backend=linear_backend,
        linear_method=linear_method,
        linear_rtol=linear_rtol,
        linear_atol=linear_atol,
        linear_maxit=linear_maxit,
        petsc_pc=petsc_pc,
        petsc_options=petsc_options,
        verbose=verbose,
        raise_on_nonconvergence=raise_on_nonconvergence,
    )


def collect_residuals(
    NLS_train_ms,
    NLS_train_mean,
    V_sel,
    reconstruct_solution,
    Residual,
    training_params,
    assemble_kwargs,
    extra_kwargs=None,
    hyper_basis=None,
):
    """Evaluate and store residual samples used in hyperreduction training.
    
    TL;DR
    -----
    Evaluate and store residual samples used in hyperreduction training.
    
    Notes
    -----
    For each snapshot:
    - project snapshot to reduced coordinates
    - reconstruct a field
    - build keyword arguments by assemble_kwargs
    - call Residual.hyperreduction(**kw)
    - stack results along axis 0
    
    Parameters
    ----------
    NLS_train_ms : ndarray
        Reference-shifted snapshots.
    NLS_train_mean : ndarray
        Reference field.
    V_sel : ndarray
        Basis used for projection and reconstruction.
    reconstruct_solution : callable
        Function that maps reduced coordinates to full coordinates.
    Residual : object
        Object with method hyperreduction(**kw) that returns an array.
    training_params : sequence
        Parameter list aligned with NLS_train_ms.
    assemble_kwargs : callable
        Function that maps (u_recon, param) to a dict for Residual.hyperreduction.
    extra_kwargs : dict or None
        Dict merged into kw.
    hyper_basis : object or None
        If given, call hyper_basis.interpolate(u_recon) before assemble_kwargs.
    
    Returns
    -------
    q_mus : ndarray
        Stacked residual samples.
    """
    residual_blocks = []

    for i, u_arr_ms in enumerate(NLS_train_ms):
        u_red = V_sel.T @ u_arr_ms
        u_recon = reconstruct_solution(u_red, V_sel, NLS_train_mean)

        if hyper_basis is not None:
            u_rec = hyper_basis.interpolate(u_recon.flatten())
        else:
            u_rec = u_recon.flatten()

        kw = assemble_kwargs(u_rec, training_params[i])
        kw.update(extra_kwargs or {})

        q = Residual.hyperreduction(**kw).T.copy()

        residual_blocks.append(q)

    return np.concatenate(residual_blocks, axis=0) if residual_blocks else None



def collect_residuals_ecm(
    NLS_train_ms,
    NLS_train_mean,
    V_sel,
    reconstruct_solution,
    Residual,
    training_params,
    assemble_kwargs,
    extra_kwargs=None,
    hyper_basis=None,
):
    """Evaluate and store ECM residual samples at the element–Gauss-point level.
    
    TL;DR
    -----
    Evaluate and store ECM residual samples at the element–Gauss-point level.
    
    Notes
    -----
    For each snapshot this routine:
    - projects the mean-shifted snapshot to reduced coordinates,
    - reconstructs the full field,
    - evaluates ``Residual.hyperreduction_ecm(**kw)``, and
    - stacks the transposed result so each snapshot contributes a block of shape
      ``(r, n_elements * n_q)``.
    
    Returns
    -------
    q_mus_ecm : ndarray, shape (n_snapshots * r, n_elements * n_q)
        Snapshot matrix used by ECM training.
    """
    residual_blocks = []

    for i, u_arr_ms in enumerate(NLS_train_ms):
        u_red = V_sel.T @ u_arr_ms
        u_recon = reconstruct_solution(u_red, V_sel, NLS_train_mean)

        if hyper_basis is not None:
            u_rec = hyper_basis.interpolate(u_recon.flatten())
        else:
            u_rec = u_recon.flatten()

        kw = assemble_kwargs(u_rec, training_params[i])
        kw.update(extra_kwargs or {})

        q = Residual.hyperreduction_ecm(**kw).T.copy()

        residual_blocks.append(q)

    return np.concatenate(residual_blocks, axis=0) if residual_blocks else None


def collect_residuals_t(
    NLS_train_ms,
    NLS_train_mean,
    V_sel,
    reconstruct_solution,
    Residual,
    training_params,
    assemble_kwargs,
    snapshot_downsampling=1,
    extra_kwargs=None,
    hyper_basis=None,
):
    """Evaluate residual samples for a set of snapshot groups.
    
    TL;DR
    -----
    Evaluate residual samples for a set of snapshot groups.
    
    Notes
    -----
    This variant loops over an outer list/array of snapshot groups and
    keeps every ``snapshot_downsampling``-th state of each group, starting
    with the first. The snapshots are not modified.
    
    Parameters
    ----------
    NLS_train_ms : sequence
        Collection of snapshot groups.
    NLS_train_mean : sequence
        Collection of reference fields aligned with snapshot groups.
    V_sel : ndarray
        Basis used for projection and reconstruction.
    reconstruct_solution : callable
        Function that maps reduced coordinates to full coordinates.
    Residual : object
        Object with method hyperreduction(**kw) that returns an array.
    training_params : sequence
        Parameter list. Kept for interface consistency.
    assemble_kwargs : callable
        Function that maps a reconstructed field to a dict for Residual.hyperreduction.
    snapshot_downsampling : int
        Keep one snapshot per this interval.
    extra_kwargs : dict or None
        Dict merged into kw.
    hyper_basis : object or None
        If given, call hyper_basis.interpolate(u_recon) before assemble_kwargs.
    
    Returns
    -------
    q_mus : ndarray
        Stacked residual samples.
    """
    residual_blocks = []

    for k, NLS_train_ms_p in enumerate(NLS_train_ms):
        for i, u_arr_ms in enumerate(NLS_train_ms_p):
            if i % snapshot_downsampling == 0:
                u_red = V_sel.T @ u_arr_ms
                u_recon = reconstruct_solution(u_red, V_sel, NLS_train_mean[k])

                if hyper_basis is not None:
                    u_rec = hyper_basis.interpolate(u_recon.flatten())
                else:
                    u_rec = u_recon.flatten()

                kw = assemble_kwargs(u_rec)
                kw.update(extra_kwargs or {})

                q = Residual.hyperreduction(**kw).T.copy()

                residual_blocks.append(q)

    return np.concatenate(residual_blocks, axis=0) if residual_blocks else None


def select_elements_and_gauss_weights(n_gauss_points, element_indices, weights):
    """Build a mapping from element index to a weight list per Gauss point.
    
    TL;DR
    -----
    Build a mapping from element index to a weight list per Gauss point.
    
    Notes
    -----
    Input indices are Gauss-point indices. The mapping includes one entry per
    element that appears in element_indices. For each mapped element, the list
    length equals n_gauss_points. Unselected Gauss points keep weight 0.0.
    
    Parameters
    ----------
    n_gauss_points : int
        Gauss point count per element.
    element_indices : sequence[int]
        Gauss-point indices selected by a sampling step.
    weights : sequence[float]
        Weights aligned with element_indices.
    
    Returns
    -------
    element_to_gauss_weights : dict[int, list[float]]
        Map element_id -> list of weights with length n_gauss_points.
    """
    element_to_gauss_weights = {}

    for idx, weight in zip(element_indices, weights):
        element_idx = idx // n_gauss_points
        gauss_point_idx = idx % n_gauss_points

        if element_idx not in element_to_gauss_weights:
            element_to_gauss_weights[element_idx] = [0.0] * n_gauss_points

        element_to_gauss_weights[element_idx][gauss_point_idx] = weight

    return element_to_gauss_weights


def compute_nonlinear_snapshots(
    non_linear_func,
    fos_solutions,
    param_list,
) -> np.ndarray:
    """Evaluate a function on each (solution, parameter) pair and stack results.
    
    TL;DR
    -----
    Evaluate a function on each (solution, parameter) pair and stack results.
    
    Parameters
    ----------
    non_linear_func : callable
        Function with signature non_linear_func(u=<solution>, param=<param>).
    fos_solutions : sequence
        Sequence of full-order solutions.
    param_list : sequence
        Sequence of parameters aligned with fos_solutions.
    
    Returns
    -------
    F_nl : ndarray
        Stacked outputs of non_linear_func.
    """
    if len(fos_solutions) != len(param_list):
        raise ValueError(f"{len(fos_solutions)} solutions but {len(param_list)} parameters; they must match one to one.")
    F_nl = []
    for u, param in zip(fos_solutions, param_list):
        rhs_snapshot = non_linear_func(u=u, param=param)
        F_nl.append(np.copy(rhs_snapshot))
    return np.asarray(F_nl)
