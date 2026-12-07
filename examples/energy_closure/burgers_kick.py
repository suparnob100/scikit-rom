"""Energy closure on a kicked, low-viscosity Burgers problem (experiment).

u_t + u u_x = nu u_xx + f(x, t),  u(0) = u(1) = 0,  u(x, 0) = 0
f: narrow Gaussian at x0 = 0.3 (sigma = 0.01), switched on for 0.01 every 0.1 time units (kicks).
Energy budget:  d/dt 1/2 int u^2 = int f u - nu int u_x^2     (work input, dissipation)
"""
import json
import sys
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from skrom.workflow import energy_closure

n = 4001; h = 1.0 / (n - 1); dt = 0.0025; nt = 401
x = np.linspace(0, 1, n); times = np.arange(nt) * dt
w = np.full(nt, dt); w[0] = w[-1] = dt / 2
e = np.ones(n)
M = sp.diags([e[:-1] * h / 6, np.r_[h / 3, e[1:-1] * 2 * h / 3, h / 3], e[:-1] * h / 6], [-1, 0, 1], format="csr")
K = sp.diags([-e[:-1] / h, np.r_[1 / h, e[1:-1] * 2 / h, 1 / h], -e[:-1] / h], [-1, 0, 1], format="csr")
free = np.arange(1, n - 1)
shape = M @ (100.0 * np.exp(-0.5 * ((x - 0.3) / 0.01) ** 2))          # load vector of the kick
shape[[0, -1]] = 0.0
gate = ((times % 0.1) < 0.01 - 1e-12).astype(float)                    # on for 4 steps out of 40
B = np.outer(gate, shape)                                              # (nt, n) load history


def conv(u):
    ua, ub = u[:-1], u[1:]; d = ub - ua
    N = np.zeros(n); N[:-1] += d * (2 * ua + ub) / 6; N[1:] += d * (ua + 2 * ub) / 6
    aa = (-(2 * ua + ub) + 2 * d) / 6; ab = ((2 * ua + ub) + d) / 6
    ba = (-(ua + 2 * ub) + d) / 6; bb = ((ua + 2 * ub) + 2 * d) / 6
    i = np.arange(n - 1)
    J = sp.coo_matrix((np.r_[aa, ab, ba, bb], (np.r_[i, i, i + 1, i + 1], np.r_[i, i + 1, i, i + 1])), shape=(n, n)).tocsr()
    return N, J


def solve(nu, V=None, tol=1e-10):
    hist = np.zeros((nt, n)); u = np.zeros(n)
    q = None if V is None else np.zeros(V.shape[1])
    for k in range(1, nt):
        prev = hist[k - 1]
        for it in range(40):
            N, J = conv(u)
            r = M @ (u - prev) + dt * nu * (K @ u) + dt * N - dt * B[k]
            Jm = M + dt * nu * K + dt * J
            if V is None:
                if np.linalg.norm(r[free]) < tol: break
                u[free] -= spla.spsolve(Jm[free][:, free].tocsc(), r[free])
            else:
                rr = V.T @ r
                if np.linalg.norm(rr) < tol: break
                q = q - np.linalg.solve(V.T @ (Jm @ V), rr)
                u = V @ q
        else:
            raise RuntimeError("Newton did not converge")
        hist[k] = u
    return hist


lo, hi = 0.002, 0.005
nu_tr = np.linspace(lo, hi, 8); nu_te = lo + (hi - lo) * (np.arange(8) + 0.5) / 8
S_tr = np.stack([solve(v) for v in nu_tr]); S_te = np.stack([solve(v) for v in nu_te])
print("FOM done; max |u| = %.3f" % np.abs(S_tr).max(), flush=True)

X = S_tr.reshape(-1, n)
U, s, _ = np.linalg.svd(X.T, full_matrices=False)
lam = s ** 2
tail2 = np.r_[np.cumsum(lam[::-1])[::-1][1:], 0.0] / lam.sum()         # variance not captured by the first P modes
rank = int(np.sum(s > s[0] * max(X.shape) * np.finfo(float).eps))
Pmax = min(rank, 150); U = U[:, :Pmax]
print("rank", rank, "Pmax", Pmax, flush=True)

# energy closure (skrom.workflow.energy_closure), summed over the training runs:
# field = u, dissipation operator = nu K (run-dependent), force = the kick load history B
ec = energy_closure(U, S_tr, times, [nu * K for nu in nu_tr], lambda i: B, p_max=Pmax)
e_d, e_f = ec.e_d, ec.e_f
dE_full = sum(0.5 * float(S_tr[i, -1] @ (M @ S_tr[i, -1])) for i in range(len(nu_tr)))
print("full order: work input %.4e, dissipated %.4e, stored %.4e, (W_f - W_d - dE) / W_f = %.3f"
      % (ec.work_input_full, ec.dissipated_full, dE_full, (ec.work_input_full - ec.dissipated_full - dE_full) / ec.work_input_full), flush=True)
print("at P_max: dissipated %.4e (%.4f of full order), work input %.4e (%.4f of full order)"
      % (ec.dissipated[-1], ec.dissipated[-1] / ec.dissipated_full, ec.work_input[-1], ec.work_input[-1] / ec.work_input_full), flush=True)

TOLS = (1e-2, 1e-3, 1e-4, 1e-5, 1e-6)
first = lambda ok: int(np.flatnonzero(ok)[0]) + 1 if ok.any() else None
picks = {tol: (ec.select(tol), first(tail2[:Pmax] < tol)) for tol in TOLS}
Ps = sorted({p for p in (2, 4, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50, 60, 80) if p <= Pmax} | {p for pair in picks.values() for p in pair if p})
rows = []
for P in Ps:
    errs = []
    for i, nu in enumerate(nu_te):
        try:
            ur = solve(nu, U[:, :P])
            errs.append(100 * np.linalg.norm(ur - S_te[i]) / np.linalg.norm(S_te[i]))
        except Exception:
            errs.append(np.nan)
    proj = [100 * np.linalg.norm(S_te[i] - (S_te[i] @ U[:, :P]) @ U[:, :P].T) / np.linalg.norm(S_te[i]) for i in range(len(nu_te))]
    rows.append({"P": P, "e_d": float(e_d[P - 1]), "e_f": float(e_f[P - 1]), "var": float(tail2[P - 1]),
                 "rom_mean_pct": float(np.nanmean(errs)) if np.isfinite(errs).any() else None, "rom_failed": int(np.isnan(errs).sum()), "proj_mean_pct": float(np.mean(proj))})
    print("P=%3d  e_d=%.2e  e_f=%.2e  variance e_P=%.2e  ROM mean %s %% (failed %d/8)  projection %.3e %%"
          % (P, e_d[P - 1], e_f[P - 1], tail2[P - 1], "%.3e" % np.nanmean(errs) if np.isfinite(errs).any() else "nan", int(np.isnan(errs).sum()), np.mean(proj)), flush=True)
rom = {r["P"]: r["rom_mean_pct"] for r in rows}
for tol in TOLS:
    pe, pv = picks[tol]
    print("tol %.0e: energy closure P = %s (ROM %s %%) [e_d alone %s, e_f alone %s] | variance P = %s (ROM %s %%)"
          % (tol, pe, "%.3e" % rom[pe], first(e_d < tol), first(e_f < tol), pv, "%.3e" % rom[pv] if pv else "-"), flush=True)
json.dump({"rows": rows, "e_d": e_d.tolist(), "e_f": e_f.tolist(), "var": tail2[:Pmax].tolist()}, open(sys.argv[1], "w"))
