"""Energy closure on a linear first-order study: transient heat conduction (experiment).

Run inside the studio study folder problem_transient_heat/.  M u' + K(k) u = q f, u = 0 on the boundary.
Budget:  d/dt (1/2 u^T M u) = f^T u - u^T K u.  Field: the state u; dissipation: the stiffness
(diffusion) matrix; work input: the load. Both are assembled from the study's forms.
"""
import contextlib
import io
import json
import sys
import numpy as np
from skrom.problem_classes import masterclass as master
from skrom.rom.rom_utils import load_rom_data
from skrom.workflow import energy_closure
from skrom.workflow.energy_closure import EnergyClosure

fos, data = load_rom_data(None, "ROM_data")
S = np.asarray(fos, float)
params = np.asarray(data["param_list"], float).reshape(len(S), -1)
tr, te = np.asarray(data["train_mask"], bool), np.asarray(data["test_mask"], bool)
prob = master.get_problem(master.PROBLEM)
TIMES = np.asarray(vars(sys.modules[type(prob).__module__])["TIMES"], float)


class _Cls:
    cur_itr = 0


c = _Cls()
prob.fom_operators(c)
n = S.shape[2]
ref = S[np.flatnonzero(tr)[0], 0].copy()                        # the study centres on the initial state
X = (S[tr] - ref).reshape(-1, n)
U, s, _ = np.linalg.svd(X.T, full_matrices=False)
lam = s ** 2
tail2 = np.r_[np.cumsum(lam[::-1])[::-1][1:], 0.0] / lam.sum()  # variance not captured, 1 - sum(lambda_i) / sum(lambda)
rank = int(np.sum(s > s[0] * max(X.shape) * np.finfo(float).eps))
Pmax = min(rank, 40)
print("rank", rank, "Pmax", Pmax, flush=True)

Wd = np.zeros(Pmax); Wf = np.zeros(Pmax); full = np.zeros(2)
for i in np.flatnonzero(tr):
    p = prob.assemble_kwargs(params[i])
    K = prob.matrices(c, p)["stiffness"]
    F = np.stack([prob.load(c, p, t) for t in TIMES])
    one = energy_closure(U, S[i], TIMES, K, F, p_max=Pmax, reference=ref)
    Wd += one.dissipated; Wf += one.work_input
    full += [one.dissipated_full, one.work_input_full]
ec = EnergyClosure(np.arange(1, Pmax + 1), Wd, Wf, *full)
e_d, e_f = ec.e_d, ec.e_f
print("full order: dissipated %.5e, work input %.5e; at P_max: %.5e (%.6f of full order), %.5e (%.6f of full order)" % (full[0], full[1], Wd[-1], Wd[-1] / full[0], Wf[-1], Wf[-1] / full[1]), flush=True)

TOLS = (1e-2, 1e-3, 1e-4, 1e-5, 1e-6)
first = lambda ok: int(np.flatnonzero(ok)[0]) + 1 if ok.any() else None
picks = {tol: (ec.select(tol), first(tail2[:Pmax] < tol)) for tol in TOLS}
Ps = sorted({p for p in (1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 15, 20) if p <= Pmax} | {p for pair in picks.values() for p in pair if p})
rows = []
for P in Ps:
    with contextlib.redirect_stdout(io.StringIO()):
        rom = master.rom_simulation(V_sel=U[:, :P], train_ref=ref, n_sel=P, train_mask=tr, test_mask=te)
        rom.run_rom_simulation()
    err = np.asarray(rom.rom_error, float)
    rows.append({"P": P, "e_d": float(e_d[P - 1]), "e_f": float(e_f[P - 1]), "var": float(tail2[P - 1]), "rom_mean_pct": float(err.mean()), "rom_max_pct": float(err.max())})
    print("P=%2d  e_d=%.1e  e_f=%.1e  variance e_P=%.1e  ROM mean %.3e %%  max %.3e %%" % (P, e_d[P - 1], e_f[P - 1], tail2[P - 1], err.mean(), err.max()), flush=True)
romerr = {r["P"]: r["rom_mean_pct"] for r in rows}
for tol in TOLS:
    pe, pv = picks[tol]
    print("tol %.0e: energy closure P = %s (ROM %.3e %%) [e_d alone %s, e_f alone %s] | variance P = %s (ROM %s %%)"
          % (tol, pe, romerr[pe], first(e_d < tol), first(e_f < tol), pv, "%.3e" % romerr[pv] if pv else "-"), flush=True)
if len(sys.argv) > 1:
    json.dump({"rows": rows, "e_d": e_d.tolist(), "e_f": e_f.tolist(), "var": tail2[:Pmax].tolist()}, open(sys.argv[1], "w"))
