"""Time integration routines for dynamics.

TL;DR
-----
This module implements Newmark and WBZ-alpha style integration for matrix-based dynamical systems.

Notes
-----
The routines work with sparse matrices, damping, external forces, and initial displacement or velocity states.
"""

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu


def _flat(vector):
    """Return vector-like input as a one-dimensional NumPy array."""
    return vector.A1 if hasattr(vector, "A1") else np.asarray(vector).ravel()


def _uniform_step(times):
    """Return the time step; both schemes factorise the matrices once, so it must be constant."""
    t = np.asarray(times, dtype=float).ravel()
    if t.size < 2:
        raise ValueError("times needs at least two values.")
    steps = np.diff(t)
    dt = steps[0]
    if not dt > 0 or np.abs(steps - dt).max() > 1e-6 * dt + 8 * np.finfo(float).eps * np.abs(t).max():
        raise ValueError("times must increase in equal steps; variable time steps are not supported.")
    return dt


def newmark_with_damping(M, C, K, force_free, times, U0=None, V0=None, beta=0.25, gamma=0.5):
    """Integrate a damped second-order system with the Newmark method.
    
    TL;DR
    -----
    Integrate a damped second-order system with the Newmark method.
    
    Parameters
    ----------
    M : object
        Value supplied as `M` for this helper.
    C : object
        Value supplied as `C` for this helper.
    K : object
        Value supplied as `K` for this helper.
    force_free : object
        Value supplied as `force_free` for this helper.
    times : object
        Value supplied as `times` for this helper.
    U0 : object
        Value supplied as `U0` for this helper.
    V0 : object
        Value supplied as `V0` for this helper.
    beta : object
        Value supplied as `beta` for this helper.
    gamma : object
        Value supplied as `gamma` for this helper.
    
    
    """
    M_mat = M.copy() if hasattr(M, "copy") else sp.csr_matrix(M)
    C_mat = C.copy() if hasattr(C, "copy") else sp.csr_matrix(C)
    K_mat = K.copy() if hasattr(K, "copy") else sp.csr_matrix(K)

    N = len(times)
    dt = _uniform_step(times)
    n = M_mat.shape[0]

    a0 = 1.0 / (beta * dt**2)
    a1 = gamma / (beta * dt)
    a2 = 1.0 / (beta * dt)
    a3 = 1.0 / (2 * beta) - 1.0
    a4 = gamma / beta - 1.0
    a5 = dt * (gamma / (2 * beta) - 1.0)
    a6 = dt * (1 - gamma)
    a7 = gamma * dt

    # Factor M (CSC)
    M_csc = M_mat.tocsc() if sp.issparse(M_mat) else sp.csc_matrix(M_mat)
    M_fac = splu(M_csc)

    # Factor K_eff (CSC)
    K_eff = (K_mat + a0 * M_mat + a1 * C_mat)
    K_csc = K_eff.tocsc() if sp.issparse(K_eff) else sp.csc_matrix(K_eff)
    K_fac = splu(K_csc)

    U = np.zeros((n, N))
    V = np.zeros_like(U)
    A = np.zeros_like(U)

    if U0 is not None:
        U[:, 0] = _flat(U0)
    if V0 is not None:
        V[:, 0] = _flat(V0)

    F0 = _flat(force_free(0, times))
    r0 = F0 - _flat(C_mat.dot(V[:, 0])) - _flat(K_mat.dot(U[:, 0]))
    A[:, 0] = M_fac.solve(_flat(r0))

    for i in range(N - 1):
        F_np1 = _flat(force_free(i + 1, times))
        R_hat = (
            F_np1
            + _flat(M_mat.dot(a0 * U[:, i] + a2 * V[:, i] + a3 * A[:, i]))
            + _flat(C_mat.dot(a1 * U[:, i] + a4 * V[:, i] + a5 * A[:, i]))
        )
        U[:, i + 1] = K_fac.solve(_flat(R_hat))

        A[:, i + 1] = a0 * (U[:, i + 1] - U[:, i]) - a2 * V[:, i] - a3 * A[:, i]
        V[:, i + 1] = V[:, i] + a6 * A[:, i] + a7 * A[:, i + 1]

    return U, V, A


def wbz_alpha(M, C, K, force_free, times,
              U0=None, V0=None,
              gamma=None, beta=None, alpha_m=0.0):
    """Integrate a damped second-order system with the Wood-Bossak-Zienkiewicz (WBZ-α) method.

    TL;DR
    -----
    Newmark's method with numerical damping of the highest frequencies, set by
    ``alpha_m``. ``alpha_m=0`` is ``newmark_with_damping``.

    Parameters
    ----------
    M, C, K : matrix, shape (n, n)
        Mass, damping and stiffness.
    force_free : callable
        ``force_free(i, times)`` returns the load at ``times[i]``.
    times : ndarray
        Uniform time grid.
    U0, V0 : array_like, optional
        Initial displacement and velocity; zero by default.
    gamma, beta : float, optional
        Newmark parameters. The defaults ``1/2 + alpha_m`` and ``(1 + alpha_m)**2 / 4``
        make the method second-order accurate and unconditionally stable. A ``gamma``
        below ``1/2 + alpha_m`` makes the solution grow.
    alpha_m : float in [0, 1]
        Numerical damping. The spectral radius at infinite frequency is
        ``(1 - alpha_m) / (1 + alpha_m)``.

    Returns
    -------
    U, V, A : ndarray, shape (n, n_times)
        Displacement, velocity and acceleration.

    Notes
    -----
    Each step solves the weighted equilibrium
    ``M ((1 + alpha_m) a_(n+1) - alpha_m a_n) + C v_(n+1) + K u_(n+1) = f_(n+1)``
    with the usual Newmark relations between ``u``, ``v`` and ``a``. In the notation of
    ``generalized_alpha_parameters`` this is ``alpha_f = 0`` with the opposite sign of ``alpha_m``.
    """
    alpha_m = float(alpha_m)
    if not 0.0 <= alpha_m <= 1.0:
        raise ValueError("alpha_m must be between 0 and 1.")
    gamma = 0.5 + alpha_m if gamma is None else gamma
    beta = 0.25 * (1.0 + alpha_m) ** 2 if beta is None else beta

    M_mat = M.copy() if hasattr(M, 'copy') else sp.csr_matrix(M)
    C_mat = C.copy() if hasattr(C, 'copy') else sp.csr_matrix(C)
    K_mat = K.copy() if hasattr(K, 'copy') else sp.csr_matrix(K)

    N, dt, n = len(times), _uniform_step(times), M_mat.shape[0]

    # Newmark coefficients
    a0 = 1.0 / (beta * dt**2)
    a1 = gamma / (beta * dt)
    a2 = 1.0 / (beta * dt)
    a3 = 1.0 / (2.0 * beta) - 1.0
    a4 = gamma / beta - 1.0
    a5 = dt * (gamma / (2.0 * beta) - 1.0)
    a6 = dt * (1.0 - gamma)
    a7 = dt * gamma

    # Factor mass matrix
    M_csc = M_mat.tocsc() if sp.issparse(M_mat) else sp.csc_matrix(M_mat)
    M_fac = splu(M_csc)

    # Effective stiffness: the new acceleration has the weight 1 + alpha_m
    K_eff = K_mat + (1.0 + alpha_m) * a0 * M_mat + a1 * C_mat
    K_csc = K_eff.tocsc() if sp.issparse(K_eff) else sp.csc_matrix(K_eff)
    K_fac = splu(K_csc)

    U = np.zeros((n, N))
    V = np.zeros_like(U)
    A = np.zeros_like(U)

    if U0 is not None:
        U[:, 0] = _flat(U0)
    if V0 is not None:
        V[:, 0] = _flat(V0)

    # Initial acceleration
    F0 = _flat(force_free(0, times))
    r0 = F0 - _flat(C_mat.dot(V[:, 0])) - _flat(K_mat.dot(U[:, 0]))
    A[:, 0] = M_fac.solve(_flat(r0))

    for i in range(N - 1):
        F_np1 = _flat(force_free(i + 1, times))

        R_hat = (
            F_np1
            + _flat(M_mat.dot((1.0 + alpha_m) * (a0 * U[:, i] + a2 * V[:, i] + a3 * A[:, i]) + alpha_m * A[:, i]))
            + _flat(C_mat.dot(a1 * U[:, i] + a4 * V[:, i] + a5 * A[:, i]))
        )

        U[:, i + 1] = K_fac.solve(_flat(R_hat))

        A[:, i + 1] = a0 * (U[:, i + 1] - U[:, i]) - a2 * V[:, i] - a3 * A[:, i]
        V[:, i + 1] = V[:, i] + a6 * A[:, i] + a7 * A[:, i + 1]

    return U, V, A



def theta_method(M, K, force, u0, dt, nt, *, theta=1.0, free_dofs=None, u_dirichlet=None):
    """Integrate a first-order system ``M du/dt + K u = f`` with the theta method.

    TL;DR
    -----
    ``theta=1`` is implicit (backward) Euler, ``theta=0.5`` is Crank-Nicolson.
    The matrix ``M/dt + theta*K`` is factorized once.

    Parameters
    ----------
    M, K : sparse matrix, shape (N, N)
    force : ndarray (N,) or callable(t) -> ndarray (N,)
        Load vector, constant or time dependent (evaluated at ``t_{n+1}``
        for the implicit part and ``t_n`` for the explicit part).
    u0 : ndarray (N,)
        Initial state (including Dirichlet values).
    dt : float
    nt : int
        Number of stored states, including the initial one.
    theta : float in [0, 1]
    free_dofs : array_like of int, optional
        Unknown dofs; the others are held at ``u_dirichlet``.
    u_dirichlet : ndarray (N,), optional
        Values on the constrained dofs (zeros elsewhere). Defaults to the
        constrained entries of ``u0``.

    Returns
    -------
    history : ndarray, shape (nt, N)
    """
    M = sp.csr_matrix(M)
    K = sp.csr_matrix(K)
    N = M.shape[0]
    free = np.arange(N) if free_dofs is None else np.asarray(free_dofs, dtype=int)
    u = _flat(u0).astype(float).copy()
    if u_dirichlet is None:
        u_dirichlet = np.zeros(N)
        fixed = np.setdiff1d(np.arange(N), free)
        u_dirichlet[fixed] = u[fixed]
    u_dir = _flat(u_dirichlet).astype(float)
    load = force if callable(force) else (lambda _t, f=_flat(force).astype(float): f)

    A = (M / dt + theta * K).tocsr()
    B = (M / dt - (1.0 - theta) * K).tocsr()
    lu = splu(A[free][:, free].tocsc())
    lift = A @ u_dir if np.any(u_dir != 0.0) else None

    hist = np.zeros((int(nt), N))
    hist[0] = u
    for n in range(int(nt) - 1):
        t0, t1 = n * dt, (n + 1) * dt
        f = theta * load(t1) + (1.0 - theta) * load(t0)
        rhs = B @ u + f
        if lift is not None:
            rhs = rhs - lift
        nxt = u_dir.copy()
        nxt[free] = lu.solve(rhs[free])
        hist[n + 1] = nxt
        u = nxt
    return hist


def generalized_alpha_parameters(rho_inf=1.0):
    """Chung-Hulbert generalized-alpha parameters for a spectral radius at infinity ``rho_inf`` in [0, 1].

    TL;DR
    -----
    Return ``(alpha_m, alpha_f, gamma, beta)``. ``rho_inf = 1`` is the trapezoidal rule (average acceleration,
    no numerical damping); smaller values damp the highest frequencies, second-order accurate throughout.
    """
    rho = float(rho_inf)
    if not 0.0 <= rho <= 1.0:
        raise ValueError("rho_inf must be between 0 and 1.")
    alpha_m = (2.0 * rho - 1.0) / (rho + 1.0)
    alpha_f = rho / (rho + 1.0)
    gamma = 0.5 - alpha_m + alpha_f
    beta = 0.25 * (1.0 - alpha_m + alpha_f) ** 2
    return alpha_m, alpha_f, gamma, beta


def _default_solve(A, b):
    if sp.issparse(A):
        from scipy.sparse.linalg import spsolve
        return spsolve(A.tocsc(), b)
    return np.linalg.solve(A, b)


def generalized_alpha_nonlinear(M, C, residual, tangent, x0, v0, times, *, rho_inf=1.0, rtol=1e-8, maxit=20,
                                solve=None):
    """Integrate ``M x'' + C x' + r(x, t) = 0`` with the generalized-alpha method and Newton at every step.

    TL;DR
    -----
    Nonlinear structural dynamics: ``r`` is the static residual (internal minus external force) and ``tangent``
    its derivative. The same routine serves a full model (unknowns: the free dofs) and a reduced one (unknowns:
    reduced coordinates, with projected or hyper-reduced ``r``).

    Parameters
    ----------
    M, C : matrix
        Mass and damping on the unknowns (sparse or dense); ``C`` may be None.
    residual, tangent : callable
        ``residual(x, t)`` returns ``r``; ``tangent(x, t)`` returns ``dr/dx``.
    x0, v0 : ndarray
        Initial state and velocity.
    times : ndarray
        Uniform time grid, ``times[0]`` the initial time.
    rho_inf : float
        Spectral radius at infinity (generalized_alpha_parameters).
    rtol : float
        Newton stops when the step residual is below ``rtol`` times the largest of its inertia, damping and force
        parts (scale-free: forces of order 1e8 and of order 1 converge alike).
    maxit : int
        Newton iterations per step.
    solve : callable, optional
        ``solve(A, b)`` for the Newton corrections; a sparse or dense direct solve by default.

    Returns
    -------
    X, V, A : ndarray, shape (n_times, n)
        States, velocities and accelerations.

    Notes
    -----
    Force averaging (Erlicher, Bonaventura and Bursi, 2002): the step residual is
    ``M a_(n+1-am) + C v_(n+1-af) + (1 - af) r(x_(n+1), t_(n+1)) + af r(x_n, t_n)``, so ``r`` is evaluated only at
    the step states and the value at ``x_n`` is reused from the previous step.
    """
    solve = solve or _default_solve
    am, af, gamma, beta = generalized_alpha_parameters(rho_inf)
    times = np.asarray(times, dtype=float)
    dt = float(_uniform_step(times))
    x, v = np.array(x0, dtype=float), np.array(v0, dtype=float)
    n = x.size
    MC = (lambda y: M @ y), (lambda y: 0.0 if C is None else C @ y)
    r_n = np.asarray(residual(x, times[0]), dtype=float)
    a = np.asarray(solve(M, -(MC[1](v) + r_n)), dtype=float)
    X, V, A = np.zeros((len(times), n)), np.zeros((len(times), n)), np.zeros((len(times), n))
    X[0], V[0], A[0] = x, v, a
    ca = 1.0 / (beta * dt * dt)
    cv = gamma / (beta * dt)
    for k in range(1, len(times)):
        t = times[k]
        x_n, v_n, a_n = x, v, a
        xp = x_n + dt * v_n + dt * dt * (0.5 - beta) * a_n
        y = xp + beta * dt * dt * a_n                       # predictor: constant acceleration
        stalled = False
        for it in range(maxit + 1):
            a1 = ca * (y - xp)
            v1 = v_n + dt * ((1.0 - gamma) * a_n + gamma * a1)
            r1 = np.asarray(residual(y, t), dtype=float)
            inertia = MC[0]((1.0 - am) * a1 + am * a_n)
            damping = MC[1]((1.0 - af) * v1 + af * v_n)
            R = inertia + damping + (1.0 - af) * r1 + af * r_n
            scale = max(np.linalg.norm(inertia), np.linalg.norm(damping), np.linalg.norm(r1), np.linalg.norm(r_n))
            if stalled or np.linalg.norm(R) <= rtol * max(scale, 1e-300):
                break
            if it == maxit:
                raise RuntimeError(f"generalized-alpha Newton did not converge at step {k} (t = {t:.6g}): "
                                   f"residual {np.linalg.norm(R):.3e}, scale {scale:.3e}")
            K = (1.0 - am) * ca * M + (1.0 - af) * tangent(y, t)
            if C is not None:
                K = K + (1.0 - af) * cv * C
            dy = np.asarray(solve(K, -R), dtype=float)
            y = y + dy
            stalled = np.linalg.norm(dy) <= 1e-14 * max(np.linalg.norm(y), 1e-300)   # round-off: accept
        x, v, a, r_n = y, v1, a1, r1
        X[k], V[k], A[k] = x, v, a
    return X, V, A
