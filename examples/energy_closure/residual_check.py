"""Projected-residual selection vs energy closure (experiment).

Run inside a studio study folder: problem_beam_vibration (M u'' + C u' + K u = f, Newmark) or
problem_transient_heat (M u' + K u = f, implicit Euler).

For each subspace dimension P, the full-order residual is evaluated at the projected trajectory
u_P = V_P V_P^T u (velocities and accelerations projected the same way):

    second order:  r_P(t) = M a_P + C v_P + K u_P - f
    first order:   r_P,k  = M (u_P,k - u_P,k-1) / dt + K u_P,k - f_k      (the solver's own discretisation)

The full-order trajectory gives r = 0, so r_P measures how badly the projected trajectory fails the
equations. Two norms on the free dofs: Euclidean and the dual norm ||r||^2_{K^-1} = r^T K^-1 r.
rho(P) = int ||r_P||^2 dt / int ||r_0||^2 dt  (r_0: the residual of the zero field, i.e. the load).
"""
import contextlib
import io
import json
import sys
import numpy as np
import scipy.sparse.linalg as spla
from skrom.problem_classes import masterclass as master
from skrom.rom.rom_utils import load_rom_data
from skrom.workflow import energy_closure
from skrom.workflow.energy_closure import EnergyClosure

fos, data = load_rom_data(None, "ROM_data")
S = np.asarray(fos, float)
params = np.asarray(data["param_list"], float).reshape(len(S), -1)
tr, te = np.asarray(data["train_mask"], bool), np.asarray(data["test_mask"], bool)
prob = master.get_problem(master.PROBLEM)
mod = sys.modules[type(prob).__module__]
TIMES = np.asarray(mod.TIMES, float)
NT = len(TIMES)
second = hasattr(prob, "damping")


class _Cls:
    cur_itr = 0


c = _Cls()
prob.fom_operators(c)
free = np.asarray(prob.free_dofs)
n = S.shape[2]
w = np.zeros(NT); d = np.diff(TIMES); w[:-1] += d / 2; w[1:] += d / 2

ref = S[np.flatnonzero(tr)[0], 0].copy()
X = (S[tr] - ref).reshape(-1, n)
U, s, _ = np.linalg.svd(X.T, full_matrices=False)
lam = s ** 2
tail2 = np.r_[np.cumsum(lam[::-1])[::-1][1:], 0.0] / lam.sum()
rank = int(np.sum(s > s[0] * max(X.shape) * np.finfo(float).eps))
Pmax = min(rank, 60 if second else 40)
U = U[:, :Pmax]
Ps = [p for p in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16, 20, 25, 30, 40, 50) if p <= Pmax]
print("study", master.PROBLEM, "| order", 2 if second else 1, "| rank", rank, "Pmax", Pmax, flush=True)


def run(i):
    """(u, v, a, M, K, C, F) on all dofs for training run i."""
    p = prob.assemble_kwargs(params[i])
    mats = prob.matrices(c, p)
    M, K = mats["mass"], mats["stiffness"]
    F = np.stack([prob.load(c, p, t) for t in TIMES])
    if not second:
        return S[i], None, None, M, K, None, F
    from skrom.utils.dynamics.integrators import newmark_with_damping
    C = prob.damping(mats)
    Uh, Vh, Ah = newmark_with_damping(M[free][:, free], C[free][:, free], K[free][:, free], lambda k, t: F[k][free], TIMES,
                                      prob.initial_vector(params[i])[free], np.zeros(len(free)), beta=0.25, gamma=0.5)
    u = np.zeros((NT, n)); v = np.zeros((NT, n)); a = np.zeros((NT, n))
    u[:, free], v[:, free], a[:, free] = np.asarray(Uh).T, np.asarray(Vh).T, np.asarray(Ah).T
    return u, v, a, M, K, C, F


def residual(u, v, a, M, K, C, F):
    """Residual history on the free dofs, (n_t, n_free)."""
    if second:
        R = (M @ a.T + C @ v.T + K @ u.T).T - F
    else:
        du = np.zeros_like(u); du[1:] = (u[1:] - u[:-1]) / np.diff(TIMES)[:, None]
        R = (M @ du.T + K @ u.T).T - F
        R[0] = 0.0                                    # the initial state is given, not solved for
    return R[:, free]


num_e, num_k, den_e, den_k = np.zeros(len(Ps)), np.zeros(len(Ps)), 0.0, 0.0
Wd, Wf, fullE, fom_res = np.zeros(Pmax), np.zeros(Pmax), np.zeros(2), []
for i in np.flatnonzero(tr):
    u, v, a, M, K, C, F = run(i)
    Kf = spla.splu(K[free][:, free].tocsc())
    dual = lambda R: np.einsum("tf,ft->t", R, Kf.solve(np.ascontiguousarray(R.T)))
    R_full = residual(u, v, a, M, K, C, F)
    R_zero = residual(0 * u, None if v is None else 0 * v, None if a is None else 0 * a, M, K, C, F)
    fom_res.append(np.sqrt(w @ (R_full ** 2).sum(1)) / np.sqrt(w @ (R_zero ** 2).sum(1)))
    den_e += w @ (R_zero ** 2).sum(1); den_k += w @ dual(R_zero)
    for j, P in enumerate(Ps):
        V = U[:, :P]
        proj = lambda x: ref + ((x - ref) @ V) @ V.T
        pv = lambda x: (x @ V) @ V.T                       # velocities/accelerations: no reference
        R = residual(proj(u), None if v is None else pv(v), None if a is None else pv(a), M, K, C, F)
        num_e[j] += w @ (R ** 2).sum(1); num_k[j] += w @ dual(R)
    # energy closure on the same data, for comparison
    if second:
        one = energy_closure(U, v, TIMES, C, F, p_max=Pmax)
    else:
        one = energy_closure(U, u, TIMES, K, F, p_max=Pmax, reference=ref)
    Wd += one.dissipated; Wf += one.work_input; fullE += [one.dissipated_full, one.work_input_full]
rho_e, rho_k = num_e / den_e, num_k / den_k
ec = EnergyClosure(np.arange(1, Pmax + 1), Wd, Wf, *fullE)
print("full-order residual relative to the load (should be ~0): max %.1e" % max(fom_res), flush=True)

rows = []
for j, P in enumerate(Ps):
    with contextlib.redirect_stdout(io.StringIO()):
        rom = master.rom_simulation(V_sel=U[:, :P], train_ref=ref, n_sel=P, train_mask=tr, test_mask=te)
        rom.run_rom_simulation()
    err = np.asarray(rom.rom_error, float)
    rows.append({"P": P, "rho_euclid": float(rho_e[j]), "rho_dual": float(rho_k[j]), "e_d": float(ec.e_d[P - 1]), "e_f": float(ec.e_f[P - 1]),
                 "var": float(tail2[P - 1]), "rom_mean_pct": float(err.mean())})
    print("P=%2d  rho_euclid=%.1e  rho_dual=%.1e  e_d=%.1e  e_f=%.1e  variance=%.1e  ROM mean %.3e %%"
          % (P, rho_e[j], rho_k[j], ec.e_d[P - 1], ec.e_f[P - 1], tail2[P - 1], err.mean()), flush=True)
pick = lambda vals, tol: next((P for P, x in zip(Ps, vals) if x < tol), None)
for tol in (1e-2, 1e-3, 1e-4, 1e-5, 1e-6):
    print("tol %.0e: energy closure P = %s | residual (Euclidean) P = %s | residual (dual) P = %s | variance P = %s"
          % (tol, ec.select(tol), pick(rho_e, tol), pick(rho_k, tol), next((p + 1 for p in range(Pmax) if tail2[p] < tol), None)), flush=True)
if len(sys.argv) > 1:
    json.dump({"rows": rows}, open(sys.argv[1], "w"))
