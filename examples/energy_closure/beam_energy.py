"""Stored-energy extension of energy closure on the transient beam-vibration study (experiment).

Run inside problem_beam_vibration/.  M u'' + C u' + K u = f(t), from rest, Newmark (average acceleration).
Balance over the window:  W_f = W_d + dE,   dE = change of 1/2 u'^T M u' + 1/2 u^T K u.
Candidate criterion: the balance closes on the subspace,
    e_bal(P) = |W_f(P) - W_d(P) - dE(P)| / W_f(P_max)
next to the 2025 convergence errors e_d, e_f and a matching e_E for the stored energy.
"""
import contextlib
import io
import json
import sys
import numpy as np
from skrom.problem_classes import masterclass as master
from skrom.rom.rom_utils import load_rom_data
from skrom.workflow import energy_closure

fos, data = load_rom_data(None, "ROM_data")
S = np.asarray(fos, float)
params = np.asarray(data["param_list"], float).reshape(len(S), -1)
tr, te = np.asarray(data["train_mask"], bool), np.asarray(data["test_mask"], bool)
prob = master.get_problem(master.PROBLEM)
mod = sys.modules[type(prob).__module__]
from skrom.utils.dynamics.integrators import newmark_with_damping as INTEGRATOR
TIMES, OPTS, NT = np.asarray(mod.TIMES, float), dict(beta=0.25, gamma=0.5), mod.NT
w = np.zeros(NT); d = np.diff(TIMES); w[:-1] += d / 2; w[1:] += d / 2


class _Cls:
    cur_itr = 0


c = _Cls()
prob.fom_operators(c)
free, fixed = np.asarray(prob.free_dofs), np.asarray(prob.dirichlet_boundary_dofs)
n = S.shape[2]


def full_run(param):
    """The study's fom_solver, keeping the Newmark velocities as well."""
    p = prob.assemble_kwargs(param)
    mats = prob.matrices(c, p)
    Mm, Kk = mats["mass"], mats["stiffness"]
    Cc = prob.damping(mats)
    F = np.stack([prob.load(c, p, t) for t in TIMES])
    force = lambda i, times: F[i][free]
    u0 = prob.initial_vector(param)
    Uh, Vh, _ = INTEGRATOR(Mm[free][:, free], Cc[free][:, free], Kk[free][:, free], force, TIMES, u0[free], np.zeros(len(free)), **OPTS)
    u = np.zeros((NT, n)); v = np.zeros((NT, n))
    u[:, free] = np.asarray(Uh).T; v[:, free] = np.asarray(Vh).T
    return u, v, Mm, Kk, Cc, F


# POD of the stored training displacements, centred as in the study (reference = initial state)
ref = S[np.flatnonzero(tr)[0], 0].copy()
X = (S[tr] - ref).reshape(-1, n)
U, s, _ = np.linalg.svd(X.T, full_matrices=False)
lam = s ** 2
tail2 = np.r_[np.cumsum(lam[::-1])[::-1][1:], 0.0] / lam.sum()
rank = int(np.sum(s > s[0] * max(X.shape) * np.finfo(float).eps))
Pmax = min(rank, 60); U = U[:, :Pmax]
print("rank", rank, "Pmax", Pmax, "| reference norm", np.linalg.norm(ref), flush=True)

cum2 = lambda A: np.cumsum(np.cumsum(A, axis=0), axis=1).diagonal()
Wd = np.zeros(Pmax); Wf = np.zeros(Pmax); dE = np.zeros(Pmax); full = np.zeros(3); chk = []; lib = []
for i in np.flatnonzero(tr):
    u, v, Mm, Kk, Cc, F = full_run(params[i])
    chk.append(np.linalg.norm(u - S[i]) / np.linalg.norm(S[i]))
    a, q, g = v @ U, (u - ref) @ U, F @ U
    Cr, Mr, Kr = U.T @ (Cc @ U), U.T @ (Mm @ U), U.T @ (Kk @ U)
    Wf += np.cumsum(w @ (g * a))
    lib.append(energy_closure(U, v, TIMES, Cc, F, p_max=Pmax))      # the library rule on the same run
    Wd += cum2(((a * w[:, None]).T @ a) * Cr)
    E = lambda k: 0.5 * cum2(np.outer(a[k], a[k]) * Mr) + 0.5 * cum2(np.outer(q[k], q[k]) * Kr)     # reference is zero here
    dE += E(-1) - E(0)
    Ef = lambda k: 0.5 * v[k] @ (Mm @ v[k]) + 0.5 * u[k] @ (Kk @ u[k])
    full += [w @ np.einsum("td,td->t", F, v), w @ np.einsum("td,td->t", v, (Cc @ v.T).T), Ef(-1) - Ef(0)]
print("recomputed full-order runs vs stored: max relative difference %.2e" % max(chk))
print("full order: W_f %.5e  W_d %.5e  dE %.5e  imbalance (W_f - W_d - dE)/W_f = %.2e" % (*full, (full[0] - full[1] - full[2]) / full[0]), flush=True)
e_d, e_f, e_E = np.abs(1 - Wd / Wd[-1]), np.abs(1 - Wf / Wf[-1]), np.abs(1 - dE / dE[-1])
from skrom.workflow.energy_closure import EnergyClosure
ec = EnergyClosure(np.arange(1, Pmax + 1), sum(o.dissipated for o in lib), sum(o.work_input for o in lib), full[1], full[0])
print("library energy_closure vs the sums above: max difference e_d %.1e, e_f %.1e" % (np.abs(ec.e_d - e_d).max(), np.abs(ec.e_f - e_f).max()))
print("at P_max: dissipated %.6f of full order, work input %.6f of full order" % (Wd[-1] / full[1], Wf[-1] / full[0]), flush=True)
e_bal = np.abs(Wf - Wd - dE) / abs(Wf[-1])

TOLS = (1e-2, 1e-3, 1e-4, 1e-5)
first = lambda ok: int(np.flatnonzero(ok)[0]) + 1 if ok.any() else None
stays = lambda e, tol: next((p + 1 for p in range(len(e)) if np.all(e[p:] < tol)), None)       # below tol from P on
picks = {tol: (ec.select(tol), first(tail2[:Pmax] < tol)) for tol in TOLS}
Ps = sorted({p for p in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16, 20, 25, 30, 40, 50) if p <= Pmax} | {p for pair in picks.values() for p in pair if p})
rows = []
for P in Ps:
    with contextlib.redirect_stdout(io.StringIO()):
        rom = master.rom_simulation(V_sel=U[:, :P], train_ref=ref, n_sel=P, train_mask=tr, test_mask=te)
        rom.run_rom_simulation()
    err = np.asarray(rom.rom_error, float)
    rows.append({"P": P, "e_d": float(e_d[P - 1]), "e_f": float(e_f[P - 1]), "e_E": float(e_E[P - 1]), "e_bal": float(e_bal[P - 1]),
                 "var": float(tail2[P - 1]), "rom_mean_pct": float(err.mean()), "rom_max_pct": float(err.max())})
    print("P=%2d  e_d=%.1e  e_f=%.1e  e_E=%.1e  e_bal=%.1e  variance e_P=%.1e  ROM mean %.3e %%  max %.3e %%"
          % (P, e_d[P - 1], e_f[P - 1], e_E[P - 1], e_bal[P - 1], tail2[P - 1], err.mean(), err.max()), flush=True)
romerr = {r["P"]: r["rom_mean_pct"] for r in rows}
for tol in TOLS:
    pe, pv = picks[tol]
    print("tol %.0e: energy closure P = %s (ROM %.3e %%) | variance P = %s (ROM %s %%) | with stored energy (e_d, e_f, e_E) P = %s | balance residual first below P = %s, stays below from P = %s"
          % (tol, pe, romerr[pe], pv, "%.3e" % romerr[pv] if pv else "-", first((e_d < tol) & (e_f < tol) & (e_E < tol)), first(e_bal < tol), stays(e_bal, tol)), flush=True)
json.dump({"rows": rows, "e_d": e_d.tolist(), "e_f": e_f.tolist(), "e_E": e_E.tolist(), "e_bal": e_bal.tolist(), "var": tail2[:Pmax].tolist()}, open(sys.argv[1], "w"))
