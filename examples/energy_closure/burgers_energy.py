"""Energy closure experiment on the viscous Burgers study (run inside the study folder problem_burgers_gnat/).

u_t + u u_x = nu u_xx, u(0) = u(1) = 0, u(x, 0) = sin(pi x), implicit Euler, P1 on 4000 elements.
Energy budget (the convective term does no net work with u = 0 at both ends):
    E(0) - E(T) = W_d,   E = 1/2 int u^2 dx,   W_d = nu int_0^T int u_x^2 dx dt
There is no external force, so energy closure uses the dissipated energy W_d alone.
"""
import json
import sys
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from skrom.rom.rom_utils import load_rom_data
from skrom.workflow import energy_closure

fos, data = load_rom_data(None, "ROM_data")
S = np.asarray(fos, float)                                  # (runs, nt, n)
params = np.asarray(data["param_list"], float).reshape(len(S), -1)[:, 0]
tr, te = np.asarray(data["train_mask"], bool), np.asarray(data["test_mask"], bool)
n = S.shape[2]; nt = S.shape[1]; h = 1.0 / (n - 1); dt = 0.005
times = np.arange(nt) * dt
w = np.full(nt, dt); w[0] = w[-1] = dt / 2                  # trapezoid
e = np.ones(n)
M = sp.diags([e[:-1] * h / 6, np.r_[h / 3, e[1:-1] * 2 * h / 3, h / 3], e[:-1] * h / 6], [-1, 0, 1], format="csr")
K = sp.diags([-e[:-1] / h, np.r_[1 / h, e[1:-1] * 2 / h, 1 / h], -e[:-1] / h], [-1, 0, 1], format="csr")
free = np.arange(1, n - 1)


def conv(u):
    """N(u)_i = int u u_x phi_i (exact for P1) and its Jacobian."""
    ua, ub = u[:-1], u[1:]
    d = ub - ua
    N = np.zeros(n)
    N[:-1] += d * (2 * ua + ub) / 6
    N[1:] += d * (ua + 2 * ub) / 6
    # dN_a/dua, dN_a/dub, dN_b/dua, dN_b/dub
    aa = (-(2 * ua + ub) + 2 * d) / 6; ab = ((2 * ua + ub) + d) / 6
    ba = (-(ua + 2 * ub) + d) / 6; bb = ((ua + 2 * ub) + 2 * d) / 6
    i = np.arange(n - 1)
    J = sp.coo_matrix((np.r_[aa, ab, ba, bb], (np.r_[i, i, i + 1, i + 1], np.r_[i, i + 1, i, i + 1])), shape=(n, n)).tocsr()
    return N, J


def solve(nu, u0, V=None, ref=None, tol=1e-11):
    """Implicit Euler; full order (V None) or Galerkin on ref + V q."""
    hist = np.zeros((nt, n)); hist[0] = u0
    u = u0.copy()
    q = None if V is None else V.T @ (u0 - ref)
    for k in range(1, nt):
        prev = hist[k - 1]
        for it in range(30):
            N, J = conv(u)
            r = M @ (u - prev) + dt * nu * (K @ u) + dt * N
            Jm = M + dt * nu * K + dt * J
            if V is None:
                if np.linalg.norm(r[free]) < tol: break
                u[free] -= spla.spsolve(Jm[free][:, free].tocsc(), r[free])
            else:
                rr = V.T @ r
                if np.linalg.norm(rr) < tol: break
                q = q - np.linalg.solve(V.T @ (Jm @ V), rr)
                u = ref + V @ q
        hist[k] = u
    return hist


# --- check this discretization against the stored full-order solutions
i0 = int(np.flatnonzero(te)[0])
chk = solve(params[i0], S[i0, 0].copy())
print("FOM check, relative difference to the stored run: %.2e" % (np.linalg.norm(chk - S[i0]) / np.linalg.norm(S[i0])))

# --- POD of the training snapshots, centred on the initial state (as in the study)
ref = S[np.flatnonzero(tr)[0], 0].copy()
X = (S[tr] - ref).reshape(-1, n)
U, s, _ = np.linalg.svd(X.T, full_matrices=False)
rank = int(np.sum(s > s[0] * max(X.shape) * np.finfo(float).eps))
Pmax = min(rank, 60)
U = U[:, :Pmax]
lam = s ** 2
tail2 = np.r_[np.cumsum(lam[::-1])[::-1][1:], 0.0] / lam.sum()         # variance not captured by the first P modes
print("rank", rank, "Pmax", Pmax)

# --- energy closure (skrom.workflow.energy_closure), summed over the training runs.
# No external force, so the dissipation alone decides: field = u (centred POD), dissipation operator = nu K.
itr = np.flatnonzero(tr)
ec = energy_closure(U, S[itr], times, [params[i] * K for i in itr], None, p_max=Pmax, reference=ref)
e_d = ec.e_d
dE_full = sum(0.5 * float(S[i, 0] @ (M @ S[i, 0]) - S[i, -1] @ (M @ S[i, -1])) for i in itr)
print("full order: energy lost %.6e, dissipated (trapezoid) %.6e, ratio %.4f" % (dE_full, ec.dissipated_full, ec.dissipated_full / dE_full))
print("at P_max: dissipated %.6e (%.6f of full order)" % (ec.dissipated[-1], ec.dissipated[-1] / ec.dissipated_full))

TOLS = (1e-2, 1e-3, 1e-4, 1e-5, 1e-6)
first = lambda ok: int(np.flatnonzero(ok)[0]) + 1 if ok.any() else None
picks = {tol: (ec.select(tol), first(tail2[:Pmax] < tol)) for tol in TOLS}

# --- Galerkin ROM error on the test runs: a grid of sizes and every size a rule selects
Ps = sorted({p for p in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 20) if p <= Pmax} | {p for pair in picks.values() for p in pair if p})
rows = []
for P in Ps:
    errs = []
    for i in np.flatnonzero(te):
        try:
            ur = solve(params[i], S[i, 0].copy(), U[:, :P], ref)
            errs.append(100 * np.linalg.norm(ur - S[i]) / np.linalg.norm(S[i]))
        except Exception as exc:                                   # singular reduced Jacobian etc.
            errs.append(np.nan)
    rows.append({"P": P, "e_d": float(e_d[P - 1]), "var": float(tail2[P - 1]),
                 "rom_mean_pct": float(np.nanmean(errs)), "rom_max_pct": float(np.nanmax(errs))})
    print("P=%2d  e_d=%.2e  variance e_P=%.2e  ROM mean %.3e %%  max %.3e %%" % (P, e_d[P - 1], tail2[P - 1], rows[-1]["rom_mean_pct"], rows[-1]["rom_max_pct"]))
rom = {r["P"]: r["rom_mean_pct"] for r in rows}
for tol in TOLS:
    pe, pv = picks[tol]
    print("tol %.0e: energy closure P = %s (ROM %.3e %%) | variance P = %s (ROM %s %%)"
          % (tol, pe, rom[pe], pv, "%.3e" % rom[pv] if pv else "-"))
json.dump({"rows": rows, "e_d": e_d.tolist(), "var": tail2[:Pmax].tolist()}, open(sys.argv[1] if len(sys.argv) > 1 else "burgers_energy.json", "w"))
