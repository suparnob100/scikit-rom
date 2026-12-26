"""Finite element utility functions.

TL;DR
-----
This module collects mesh helpers, preconditioner setup, PETSc/SciPy linear solves, and Newton solvers for full-order models.

Notes
-----
The routines support domain loading, element-to-location mapping, regional bases, and nonlinear solve paths with or without Dirichlet boundary conditions.
"""

import numpy as np
from pyamg import smoothed_aggregation_solver
from skfem import solve, solver_iter_pcg
from skrom.utils.newton import (
    handle_newton_nonconvergence,
    validate_newton_options,
)



def build_pc_amgsa(A, **kwargs):
    """Build an algebraic multigrid smoothed aggregation preconditioner.
    
    TL;DR
    -----
    Creates an AMG preconditioner from a system matrix for efficient iterative solving of large sparse linear systems.
    
    Parameters
    ----------
    A : scipy.sparse matrix or array_like
        The system matrix for which the preconditioner is constructed
    **kwargs : dict
        Additional keyword arguments passed to pyamg.smoothed_aggregation_solver
    
    Returns
    -------
    M : scipy.sparse.linalg.LinearOperator
        The preconditioner as a linear operator suitable for use in iterative 
        solvers like conjugate gradient
    """
    return smoothed_aggregation_solver(A, **kwargs).aspreconditioner()



def element2location(mesh):
    """Map mesh elements to their spatial coordinates.
    
    TL;DR
    -----
    Extracts element-wise coordinate information from mesh connectivity, useful for element-based computations in finite element methods.
    
    Parameters
    ----------
    mesh : object
        Mesh object with attributes `p` (node coordinates) and `t` (element 
        connectivity). Expected to have `p` as shape (spatial_dim, n_nodes) 
        and `t` as shape (n_local_nodes_per_element, n_elements)
    
    Returns
    -------
    element_coords : ndarray of shape (n_elements, n_local_nodes)
        Array of element coordinates, where each row corresponds to an element 
        and each column corresponds to a local node within the element. For 1D 
        meshes, this gives coordinates of element endpoints
    """
    # Access node coordinates
    node_coords = mesh.p  # (spatial_dim, n_nodes)

    # Access element connectivity
    element_nodes = mesh.t  # (n_local_nodes_per_element, n_elements)

    # Get element-to-location mapping
    element_coords = node_coords[:, element_nodes]  # (spatial_dim, n_local_nodes, n_elements)

    # Reshape for clarity (for 1D)
    element_coords = element_coords.squeeze().T  # (n_elements, n_local_nodes)

    return element_coords



def compute_basis_regions(basis, masks):
    """Create reduced basis functions for specified mesh regions.
    
    TL;DR
    -----
    Given boolean masks defining mesh regions, returns basis functions restricted to each region for efficient regional computations.
    
    Parameters
    ----------
    basis : object
        Finite element basis object with `nelems` attribute and `with_elements` method
    masks : dict of str to ndarray of bool
        Dictionary mapping region names to boolean element masks of shape 
        (basis.nelems,). True values indicate elements belonging to the region
    
    Returns
    -------
    region_bases : dict of str to object
        Dictionary mapping region names to reduced basis objects containing only 
        elements specified by the corresponding mask
    """
    elem_indices = np.arange(basis.nelems)
    return {
        name: basis.with_elements(elem_indices[mask])
        for name, mask in masks.items()
    }



def load_domain(instance):
    """Load domain information and assign attributes to instance.
    
    TL;DR
    -----
    Calls instance.domain() and assigns all returned attributes to the instance object for convenient access.
    
    Parameters
    ----------
    instance : object
        Object with a `domain()` method that returns a dictionary of domain 
        attributes
    
    Notes
    -----
    This function modifies the instance in-place by setting attributes based 
    on the domain dictionary keys and values.
    """
    dom = instance.domain()
    for name, val in dom.items():
        setattr(instance, name, val)



def load_mesh_and_basis(instance):
    """Load only mesh and basis from domain and assign to instance.
    
    TL;DR
    -----
    Extracts just mesh and basis from instance.domain() for cases where only these two components are needed.
    
    Parameters
    ----------
    instance : object
        Object with a `domain()` method returning a dictionary containing 
        at least 'mesh' and 'basis' keys
    
    Notes
    -----
    This function modifies the instance in-place by setting only `mesh` and 
    `basis` attributes, ignoring other domain components.
    """
    # grab only the first two returned values
    dom = instance.domain()
    mesh = dom["mesh"]
    basis = dom["basis"]

    # automatically set the attributes
    for name, val in zip(("mesh", "basis"), (mesh, basis)):
        setattr(instance, name, val)



def unwrap_attr(instance, attr_name: str):
    """Unwrap 0-dimensional object arrays to their scalar values.
    
    TL;DR
    -----
    Converts 0-d numpy object arrays to their contained scalar value using .item(), useful for cleaning up attributes after certain operations.
    
    Parameters
    ----------
    instance : object
        Object containing the attribute to unwrap
    attr_name : str
        Name of the attribute to unwrap
    
    Notes
    -----
    Only applies unwrapping if the attribute is a 0-dimensional numpy array 
    with object dtype. The instance is modified in-place.
    """
    val = getattr(instance, attr_name, None)
    if isinstance(val, np.ndarray) and val.dtype == object and val.shape == ():
        setattr(instance, attr_name, val.item())



# ------------------------------------------------------------
# PETSc availability + SciPy CSR -> PETSc KSP solve (cached)
# ------------------------------------------------------------
def _petsc_is_available() -> bool:
    """Check whether the optional PETSc solver stack is available.
    
    TL;DR
    -----
    Check whether the optional PETSc solver stack is available.
    
    
    Notes
    -----
    This helper keeps optional PETSc imports from being required at module import time.
    """
    try:
        import petsc4py  # noqa: F401
        from petsc4py import PETSc  # noqa: F401
        return True
    except Exception:
        return False




def petsc_solve_csr(
    A_csr,
    b,
    *,
    ksp_type: str = "cg",
    pc_type: str = "ilu",
    rtol: float = 1e-8,
    atol: float = 0.0,
    max_it: int = 2000,
    petsc_options: dict | None = None,
    cache: dict | None = None,
    ):

    """Solve A x = b using PETSc KSP, where A_csr is SciPy CSR (CPU).
    Uses a small cache to reuse PETSc Mat/KSP objects across calls.
    
    TL;DR
    -----
    Solve A x = b using PETSc KSP, where A_csr is SciPy CSR (CPU).
    """
    from petsc4py import PETSc
    import scipy.sparse as sp
    from skrom.utils.petsc import petsc_options_scope

    if not sp.isspmatrix_csr(A_csr):
        A_csr = A_csr.tocsr()

    b = np.asarray(b, dtype=np.float64)
    n, m = A_csr.shape
    if n != m:
        raise ValueError(f"A must be square, got {A_csr.shape}.")
    if b.shape != (n,):
        raise ValueError(f"b has shape {b.shape}, expected ({n},)")

    # PETSc wants int32 indices/indptr for CSR setters on most builds
    indptr = np.asarray(A_csr.indptr, dtype=np.int32)
    indices = np.asarray(A_csr.indices, dtype=np.int32)
    data = np.asarray(A_csr.data, dtype=np.float64)

    # --- cache key: size + nnz + pointer arrays identity-ish ---
    # The sparsity pattern is expected to stay fixed for finite element assembly.
    key = (n, int(indptr[-1]))

    if cache is None:
        cache = {}

    state = cache.get("state", None)
    if state is None or state.get("key", None) != key:
        # (Re)build PETSc objects
        A = PETSc.Mat().createAIJ(size=A_csr.shape, csr=(indptr, indices, data))
        A.setUp()
        A.assemble()

        x = PETSc.Vec().createSeq(n)
        bb = PETSc.Vec().createSeq(n)

        ksp = PETSc.KSP().create()
        ksp.setOperators(A)

        # Set KSP/PC basics
        ksp.setType(ksp_type)
        pc = ksp.getPC()
        pc.setType(pc_type)

        ksp.setTolerances(rtol=rtol, atol=atol, max_it=max_it)

        # Apply options database entries (optional), for this solver only.
        # These keys match PETSc options such as -ksp_* and -pc_*; None is a toggle, like {"ksp_monitor": None}.
        with petsc_options_scope(petsc_options):
            ksp.setFromOptions()

        state = {"key": key, "A": A, "ksp": ksp, "x": x, "b": bb, "indptr": indptr, "indices": indices}
        cache["state"] = state

    else:
        # Reuse PETSc objects; only update numeric values.
        A = state["A"]
        ksp = state["ksp"]
        x = state["x"]
        bb = state["b"]

        # If pattern changed (should not in FE), rebuild to avoid PETSc "new nonzero" errors.
        if (state["indptr"].shape != indptr.shape) or (state["indices"].shape != indices.shape) \
           or (not np.array_equal(state["indptr"], indptr)) or (not np.array_equal(state["indices"], indices)):
            cache.pop("state", None)
            return petsc_solve_csr(
                A_csr, b,
                ksp_type=ksp_type, pc_type=pc_type,
                rtol=rtol, atol=atol, max_it=max_it,
                petsc_options=petsc_options, cache=cache,
            )

        A.zeroEntries()
        # This fails if a new nonzero is inserted, so the pattern is checked above.
        A.setValuesCSR(indptr, indices, data)
        A.assemble()

        # Tolerances can still be updated per call.
        ksp.setTolerances(rtol=rtol, atol=atol, max_it=max_it)

    bb.setArray(b)
    x.set(0.0)

    with petsc_options_scope(petsc_options):     # nested solvers read their options when they are set up
        ksp.solve(bb, x)
    reason = ksp.getConvergedReason()
    if reason <= 0:
        raise RuntimeError(
            "PETSc KSP did not converge "
            f"(reason={reason}, iterations={ksp.getIterationNumber()})."
        )
    return x.getArray().copy()


# ------------------------------------------------------------
# SciPy-only Newton fallback implementation
# ------------------------------------------------------------
def newton_solver_scipy_fallback(
    assemble_fn,
    rhs_fn,
    u0: np.ndarray,
    dirichlet_dofs: np.ndarray | None = None,
    dirichlet_vals: np.ndarray | None = None,
    *assemble_args,
    tol: float = 1e-2,
    maxit: int = 50,
    alpha: float = 1.0,
    damp_freq: int | None = 40,
    rhs_args: tuple = (),
    jac_conditioner: bool = False,
    verbose: bool = False,
    raise_on_nonconvergence: bool = True,
):
    """Solve a nonlinear system with the SciPy fallback Newton path.
    
    TL;DR
    -----
    Solve a nonlinear system with the SciPy fallback Newton path.
    
    Parameters
    ----------
    assemble_fn : object
        Value supplied as `assemble_fn` for this helper.
    rhs_fn : object
        Value supplied as `rhs_fn` for this helper.
    u0 : object
        Value supplied as `u0` for this helper.
    dirichlet_dofs : object
        Value supplied as `dirichlet_dofs` for this helper.
    dirichlet_vals : object
        Value supplied as `dirichlet_vals` for this helper.
    tol : object
        Value supplied as `tol` for this helper.
    maxit : object
        Value supplied as `maxit` for this helper.
    alpha : object
        Value supplied as `alpha` for this helper.
    rhs_args : object
        Value supplied as `rhs_args` for this helper.
    jac_conditioner : object
        Value supplied as `jac_conditioner` for this helper.
    *assemble_args : object
        Value supplied as `assemble_args` for this helper.
    
    
    Notes
    -----
    Use this path when the PETSc-backed nonlinear solve is not available.
    """
    validate_newton_options(
        tol=tol,
        maxit=maxit,
        alpha=alpha,
        damp_freq=damp_freq,
    )
    if dirichlet_dofs is None or len(dirichlet_dofs) == 0:
        return _newton_no_dirichlet_bc(
            assemble_fn, rhs_fn, u0,
            *assemble_args,
            rhs_args=rhs_args,
            tol=tol,
            maxit=maxit,
            alpha=alpha,
            damp_freq=damp_freq,
            jac_conditioner=jac_conditioner,
            verbose=verbose,
            raise_on_nonconvergence=raise_on_nonconvergence,
        )
    else:
        return _newton_with_dirichlet_bc(
            assemble_fn, rhs_fn, u0,
            dirichlet_dofs, dirichlet_vals,
            *assemble_args,
            rhs_args=rhs_args,
            tol=tol,
            maxit=maxit,
            alpha=alpha,
            damp_freq=damp_freq,
            jac_conditioner=jac_conditioner,
            verbose=verbose,
            raise_on_nonconvergence=raise_on_nonconvergence,
        )


def _newton_with_dirichlet_bc(
    assemble_fn, rhs_fn, u0, dofs, vals,
    *assemble_args,
    rhs_args=(),
    tol=1e-2,
    maxit=50,
    jac_conditioner=False,
    alpha=1.0,
    damp_freq=40,
    verbose=False,
    raise_on_nonconvergence=True,
):
    """Run Newton iterations while enforcing Dirichlet boundary conditions.
    
    TL;DR
    -----
    Run Newton iterations while enforcing Dirichlet boundary conditions.
    
    Parameters
    ----------
    assemble_fn : object
        Value supplied as `assemble_fn` for this helper.
    rhs_fn : object
        Value supplied as `rhs_fn` for this helper.
    u0 : object
        Value supplied as `u0` for this helper.
    dofs : object
        Value supplied as `dofs` for this helper.
    vals : object
        Value supplied as `vals` for this helper.
    rhs_args : object
        Value supplied as `rhs_args` for this helper.
    tol : object
        Value supplied as `tol` for this helper.
    maxit : object
        Value supplied as `maxit` for this helper.
    jac_conditioner : object
        Value supplied as `jac_conditioner` for this helper.
    alpha : object
        Value supplied as `alpha` for this helper.
    *assemble_args : object
        Value supplied as `assemble_args` for this helper.
    
    
    Notes
    -----
    The routine updates only free degrees of freedom and keeps constrained values fixed.
    """
    from skfem import condense, solve

    u = np.array(u0, dtype=np.float64, copy=True)
    dofs = np.asarray(
        dofs.flatten() if hasattr(dofs, "flatten") else dofs,
        dtype=np.intp,
    )
    if vals is None:
        raise ValueError("dirichlet_vals is required when dirichlet_dofs is set.")

    pc = None
    u[dofs] = vals
    free_mask = np.ones(u.size, dtype=bool)
    free_mask[dofs] = False
    free_dofs = np.flatnonzero(free_mask)
    delta = np.zeros_like(u)
    cur_alpha = float(alpha)

    for itr in range(maxit):
        delta.fill(0.0)
        J = assemble_fn(u, *assemble_args)
        residual = rhs_fn(u, *rhs_args)

        if itr > 0 and damp_freq and itr % damp_freq == 0:
            cur_alpha *= 0.5
            if verbose:
                print(
                    f"[FOM Newton] iter {itr}: "
                    f"reducing alpha -> {cur_alpha:.2e}"
                )

        if jac_conditioner:
            Jc, residual_c, _, free = condense(J, residual, D=dofs)
            if pc is None:
                pc = build_pc_amgsa(Jc)
            delta_free = solve(
                Jc,
                -residual_c,
                solver=solver_iter_pcg(
                    verbose=False,
                    M=pc,
                    rtol=1e-16,
                    atol=1e-16,
                ),
            )
            delta[free] = cur_alpha * delta_free
        else:
            Jc, rhs_c, _, _ = condense(J, -residual, I=free_dofs)
            delta_free = solve(Jc, rhs_c)
            delta[free_dofs] = cur_alpha * delta_free

        u += delta
        u[dofs] = vals
        step_norm = float(np.linalg.norm(delta)) / cur_alpha      # the full correction, not the damped step

        if verbose and (itr % 10 == 0 or step_norm < tol):
            print(f"[FOM Newton] iter {itr:2d}, correction norm = {step_norm:.3e}")

        if step_norm < tol:
            return u

    return handle_newton_nonconvergence(
        u,
        solver_name="FOM Newton",
        maxit=maxit,
        raise_on_nonconvergence=raise_on_nonconvergence,
        verbose=verbose,
    )


def _newton_no_dirichlet_bc(
    assemble_fn, rhs_fn, u0,
    *assemble_args,
    rhs_args=(),
    tol=1e-2,
    maxit=50,
    alpha=1.0,
    damp_freq=40,
    jac_conditioner=False,
    verbose=False,
    raise_on_nonconvergence=True,
):
    """Run Newton iterations without Dirichlet boundary conditions.
    
    TL;DR
    -----
    Run Newton iterations without Dirichlet boundary conditions.
    
    Parameters
    ----------
    assemble_fn : object
        Value supplied as `assemble_fn` for this helper.
    rhs_fn : object
        Value supplied as `rhs_fn` for this helper.
    u0 : object
        Value supplied as `u0` for this helper.
    rhs_args : object
        Value supplied as `rhs_args` for this helper.
    tol : object
        Value supplied as `tol` for this helper.
    maxit : object
        Value supplied as `maxit` for this helper.
    alpha : object
        Value supplied as `alpha` for this helper.
    jac_conditioner : object
        Value supplied as `jac_conditioner` for this helper.
    *assemble_args : object
        Value supplied as `assemble_args` for this helper.
    
    
    Notes
    -----
    The routine solves directly on the full system without constrained degree handling.
    """
    from skfem import solve

    u = np.array(u0, dtype=np.float64, copy=True)
    pc = None
    cur_alpha = float(alpha)

    for itr in range(maxit):
        J = assemble_fn(u, *assemble_args)
        residual = rhs_fn(u, *rhs_args)

        if itr > 0 and damp_freq and itr % damp_freq == 0:
            cur_alpha *= 0.5
            if verbose:
                print(
                    f"[FOM Newton] iter {itr}: "
                    f"reducing alpha -> {cur_alpha:.2e}"
                )

        if jac_conditioner:
            if pc is None:
                pc = build_pc_amgsa(J)
            raw_delta = solve(
                J,
                -residual,
                solver=solver_iter_pcg(
                    verbose=False,
                    M=pc,
                    rtol=1e-16,
                    atol=1e-16,
                ),
            )
        else:
            raw_delta = solve(J, -residual)

        delta = cur_alpha * raw_delta
        u += delta
        step_norm = float(np.linalg.norm(delta)) / cur_alpha      # the full correction, not the damped step

        if verbose and (itr % 10 == 0 or step_norm < tol):
            print(f"[FOM Newton] iter {itr:2d}, correction norm = {step_norm:.3e}")

        if step_norm < tol:
            return u

    return handle_newton_nonconvergence(
        u,
        solver_name="FOM Newton",
        maxit=maxit,
        raise_on_nonconvergence=raise_on_nonconvergence,
        verbose=verbose,
    )


# ------------------------------------------------------------
# AUTO Newton: PETSc for linear solves if available, else fallback
# ------------------------------------------------------------
def solve_fom_newton(
    assemble_fn,
    rhs_fn,
    u0: np.ndarray,
    dirichlet_dofs: np.ndarray | None = None,
    dirichlet_vals: np.ndarray | None = None,
    *assemble_args,
    rhs_args: tuple = (),
    tol: float = 1e-2,
    maxit: int = 50,
    alpha: float = 1.0,
    damp_freq: int | None = 40,
    jac_conditioner: bool = False,   # used only by SciPy fallback
    linear_backend: str = "auto",  # "auto" | "petsc" | "scipy"
    linear_method: str = "gmres",
    linear_rtol: float = 1e-8,
    linear_atol: float = 0.0,
    linear_maxit: int = 2000,
    petsc_pc: str = "ilu",
    petsc_options: dict | None = None,
    reuse_ksp: bool = True,
    # Legacy PETSc option names.
    ksp_type: str | None = None,
    pc_type: str | None = None,
    ksp_rtol: float | None = None,
    ksp_atol: float | None = None,
    ksp_max_it: int | None = None,
    force_backend: str | None = None,
    verbose: bool = False,
    raise_on_nonconvergence: bool = True,
):
    """Solve a full-order FE nonlinear system with Newton's method.
    
    TL;DR
    -----
    Use PETSc or SciPy for the FE linear corrections while enforcing optional
    Dirichlet constraints.
    """
    validate_newton_options(
        tol=tol,
        maxit=maxit,
        alpha=alpha,
        damp_freq=damp_freq,
    )
    if ksp_type is not None:
        linear_method = ksp_type
    if pc_type is not None:
        petsc_pc = pc_type
    if ksp_rtol is not None:
        linear_rtol = ksp_rtol
    if ksp_atol is not None:
        linear_atol = ksp_atol
    if ksp_max_it is not None:
        linear_maxit = ksp_max_it
    if force_backend is not None:
        if linear_backend != "auto" and linear_backend != force_backend:
            raise ValueError(
                "linear_backend and legacy force_backend disagree."
            )
        linear_backend = force_backend
    linear_backend = linear_backend.lower()
    if linear_backend not in {"auto", "petsc", "scipy"}:
        raise ValueError(
            'linear_backend must be "auto", "petsc", or "scipy".'
        )

    petsc_available = _petsc_is_available()
    use_petsc = petsc_available and linear_backend in ("auto", "petsc")

    if linear_backend == "scipy":
        use_petsc = False
    if linear_backend == "petsc" and not petsc_available:
        raise RuntimeError("PETSc was requested but petsc4py is not available.")

    def scipy_fallback():
        return newton_solver_scipy_fallback(
            assemble_fn, rhs_fn, u0,
            dirichlet_dofs,
            dirichlet_vals,
            *assemble_args,
            tol=tol,
            maxit=maxit,
            alpha=alpha,
            damp_freq=damp_freq,
            rhs_args=rhs_args,
            jac_conditioner=jac_conditioner,
            verbose=verbose,
            raise_on_nonconvergence=raise_on_nonconvergence,
        )

    if not use_petsc:
        return scipy_fallback()

    # --- PETSc-linear-solve path ---
    from skfem import condense
    import scipy.sparse as sp

    u = np.array(u0, dtype=np.float64, copy=True)

    dofs = None
    if dirichlet_dofs is not None and len(dirichlet_dofs) > 0:
        dofs = np.asarray(
            (
                dirichlet_dofs.flatten()
                if hasattr(dirichlet_dofs, "flatten")
                else dirichlet_dofs
            ),
            dtype=np.intp,
        )
    vals = None if dofs is None else np.asarray(dirichlet_vals)

    if dofs is not None:
        if dirichlet_vals is None:
            raise ValueError(
                "dirichlet_vals is required when dirichlet_dofs is set."
            )
        u[dofs] = vals
        free_mask = np.ones(u.size, dtype=bool)
        free_mask[dofs] = False
        free_dofs = np.flatnonzero(free_mask)
    else:
        free_dofs = None

    ksp_cache = {} if reuse_ksp else None
    cur_alpha = float(alpha)

    for itr in range(maxit):
        J = assemble_fn(u, *assemble_args)
        R = rhs_fn(u, *rhs_args)

        if itr > 0 and damp_freq and itr % damp_freq == 0:
            cur_alpha *= 0.5
            if verbose:
                print(
                    f"[FOM Newton] iter {itr}: "
                    f"reducing alpha -> {cur_alpha:.2e}"
                )

        if sp.issparse(J) and not sp.isspmatrix_csr(J):
            J = J.tocsr()

        if dofs is not None:
            # Reduced system for free dofs
            Jc, Rc, _, _ = condense(J, -R, I=free_dofs)
            if sp.issparse(Jc) and not sp.isspmatrix_csr(Jc):
                Jc = Jc.tocsr()

            try:
                delta_free = petsc_solve_csr(
                    Jc, Rc,
                    ksp_type=linear_method, pc_type=petsc_pc,
                    rtol=linear_rtol,
                    atol=linear_atol,
                    max_it=linear_maxit,
                    petsc_options=petsc_options,
                    cache=ksp_cache,
                )
            except RuntimeError:
                if linear_backend == "petsc":
                    raise
                return scipy_fallback()

            delta = np.zeros_like(u)
            delta[free_dofs] = cur_alpha * delta_free
            delta[dofs] = 0.0
        else:
            b = -R
            try:
                delta = petsc_solve_csr(
                    J, b,
                    ksp_type=linear_method, pc_type=petsc_pc,
                    rtol=linear_rtol,
                    atol=linear_atol,
                    max_it=linear_maxit,
                    petsc_options=petsc_options,
                    cache=ksp_cache,
                )
            except RuntimeError:
                if linear_backend == "petsc":
                    raise
                return scipy_fallback()
            delta = cur_alpha * delta

        u += delta

        if dofs is not None:
            u[dofs] = vals

        step_norm = float(np.linalg.norm(delta)) / cur_alpha      # the full correction, not the damped step
        if verbose and (itr % 10 == 0 or step_norm < tol):
            print(f"[FOM Newton] iter {itr:2d}, correction norm = {step_norm:.3e}")

        if step_norm < tol:
            return u

    return handle_newton_nonconvergence(
        u,
        solver_name="FOM Newton",
        maxit=maxit,
        raise_on_nonconvergence=raise_on_nonconvergence,
        verbose=verbose,
    )


# Compatibility alias.  New code should import solve_fom_newton from
# skrom.utils.newton.
newton_solver = solve_fom_newton
