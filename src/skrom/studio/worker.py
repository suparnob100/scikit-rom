"""Run one studio stage inside a scikit-rom problem folder.

TL;DR
-----
``python -m skrom.studio.worker <stage> <options.json>`` with the problem folder as the
working directory (masterclass detects the active problem from the folder name).
Every stage calls scikit-rom: ``get_problem().domain()``, ``fom_simulation``,
``svd_mode_selector`` / ``skrom.utils.reduced_basis.pod``, ``rom_simulation`` and
``compute_rom_error_metrics_flat``. Results go to ``studio/<stage>.json``; arrays the
graphics window needs go to ``studio/*.npy|npz``.
"""

import json
import os
import sys
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np

from skrom.studio import lineage
from skrom.workflow._progress import progress_line, sample_detail

OUT = Path("studio")


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return _jsonable(x.tolist())
    if isinstance(x, (np.floating, float)):
        v = float(x)
        return v if np.isfinite(v) else None          # undefined values are null in JSON, never the string "nan"
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return x


_VERSION = []


def _version():
    """The physics fingerprint of the generated problem (StudioProblem.checkpoint_version), or None."""
    if not _VERSION:
        try:
            import importlib
            _VERSION.append(getattr(importlib.import_module("problem_def").StudioProblem, "checkpoint_version", None))
        except Exception:
            _VERSION.append(None)
    return _VERSION[0]


def _write_json(path, payload):
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, suffix=".tmp", delete=False) as file:
        temp = Path(file.name)
        try:
            json.dump(_jsonable(payload), file, allow_nan=False)
            file.close()
            temp.replace(path)
        finally:
            file.close()
            temp.unlink(missing_ok=True)


def _write(stage, payload):
    OUT.mkdir(exist_ok=True)
    base = "hyper" if stage.startswith("hyper_") and not stage.endswith(".error") else stage
    if base in lineage.INPUTS:                    # version, inputs and identity: results never mix study versions
        payload = lineage.stamp(base, _jsonable(payload), _version())
    payload = dict(payload, stage=stage, finished=time.strftime("%Y-%m-%d %H:%M:%S"))
    _write_json(OUT / f"{stage}.json", payload)


def _problem():
    from skrom.problem_classes import masterclass as master
    return master, master.get_problem(master.PROBLEM)


def _save_display(basis):
    """Store the mesh drawing and the vertex probe matrix used to show any field."""
    import scipy.sparse as sp
    from skrom.studio.viz import FieldSampler, mesh_payload

    OUT.mkdir(exist_ok=True)
    _write_json(OUT / "mesh_view.json", mesh_payload(basis.mesh))
    fs = FieldSampler(basis)
    sp.save_npz(OUT / "probes.npz", sp.csr_matrix(fs.P))
    return fs


# ---------------------------------------------------------------- stages
def stage_mesh(opts):
    master, prob = _problem()
    from skrom.fom import mesh_repair
    mesh_repair.clear_report()
    t0 = time.perf_counter()
    data = prob.domain()
    mesh, basis = data["mesh"], data["basis"]
    _save_display(basis)
    el = basis.elem
    info = {
        "mesh_class": type(mesh).__name__,
        "element": type(el).__name__ + ("(" + type(el.elem).__name__ + ")" if hasattr(el, "elem") else ""),
        "n_vertices": int(mesh.nvertices),
        "n_elements": int(mesh.nelements),
        "n_facets": int(mesh.facets.shape[1]),
        "n_dofs": int(basis.N),
        "n_qp": int(basis.X.shape[-1]),
        "boundaries": sorted((mesh.boundaries or {}).keys()),
        "subdomains": sorted((mesh.subdomains or {}).keys()),
        "domain_keys": sorted(data.keys()),
        "n_dirichlet": int(np.size(data.get("dirichlet_boundary_dofs", []))) if "dirichlet_boundary_dofs" in data else None,
        "seconds": time.perf_counter() - t0,
    }
    try:
        from .viz import mesh_quality
        info["quality"] = mesh_quality(mesh)
    except Exception as exc:                    # a summary only: never fail the mesh stage over it
        print(f"[studio] mesh quality not computed: {exc}")
    rep = mesh_repair.last_report()             # domain.py called repair_mesh: quality before it, and its steps
    if rep:
        info["repair"] = {"before": rep["before"], "steps": rep["steps"]}
    _write("mesh", info)
    print(f"[studio] mesh: {info['mesh_class']}, {info['n_elements']} elements, {info['n_dofs']} dofs")


def stage_fom(opts):
    n = int(opts.get("n_snapshots", 32))
    force = bool(opts.get("force", False))
    workers = int(opts.get("workers") or 0)
    parallel_run = bool(opts.get("parallel")) and workers > 1
    deferred = False
    if parallel_run:
        # workers fill the checkpoint store, each sample with its complete result (solution + side results);
        # the serial run below then loads them in sample order, solves the test runs alone, and writes ROM_data
        from skrom.studio import parallel
        study = json.loads(Path("study.json").read_text(encoding="utf-8")) if Path("study.json").exists() else {}
        mode = parallel.choose_mode(opts.get("mode", "auto"), (study.get("equation") or {}).get("type", ""))
        done = parallel.prefill(os.getcwd(), n, workers, mode=mode, force=force, serial_test=True)
        deferred = any(r[1] is None for r in done)
        print("[FOM] Collecting checkpoints and rebuilding solver metadata.", flush=True)
    from skrom.problem_classes import masterclass as master
    sim = master.fom_simulation(num_snapshots=n)
    redo = _retime_test_runs(sim, force, parallel_run)
    sim.run_simulation(force=force and not parallel_run, before_save=lambda: lineage.begin_publish("fom"),
                       show_progress=not parallel_run or deferred or redo > 0)
    _save_display(sim.basis)
    sol = np.asarray(sim.fos_solutions)
    _write("fom", {
        "n_samples": len(sim.param_list),
        "params": np.asarray(sim.param_list, float),
        "param_range": np.asarray(sim.param_range, float),
        "train_mask": np.asarray(sim.train_mask, bool),
        "test_mask": np.asarray(sim.test_mask, bool),
        "fos_time": np.asarray(sim.fos_time, float),
        "snapshot_shape": list(sol.shape),
        "sampling_key": lineage.current_sampling(Path(".")),     # the planned points these runs were made at
    })
    _write_planned_split(sim.param_list, sim.param_range)
    lineage.finish_publish("fom")


def _retime_test_runs(sim, force, prefilled):
    """A ROM speed-up divides a test run's stored full-model time by the ROM's, so that time must come from a solve
    that ran alone. Stored test runs timed while parallel workers ran (studio/parallel.py lists them), and after a
    forced parallel run every test run (the workers left them to this run), are removed here: run_simulation then
    solves them again, one at a time. Returns how many."""
    from skrom.studio import parallel
    folder = os.getcwd()
    path_of = sim._checkpoint_tools()[0]
    names = [path_of(p).name for p in sim.param_list]
    if force and not prefilled:                     # run_simulation solves every run again, one at a time
        parallel.forget_shared(folder, names)
        return 0
    shared = parallel.shared_timing(folder)
    redo = [names[i] for i in np.flatnonzero(parallel.test_runs(sim, folder)) if force or names[i] in shared]
    for name in redo:
        (Path("ckpt") / name).unlink(missing_ok=True)
    parallel.forget_shared(folder, redo)
    if redo and not force:
        print(f"[studio] {len(redo)} stored test run(s) were timed while other workers ran: solving them again alone, "
              "so the ROM speed-up is measured against a serial full-model time", flush=True)
    return len(redo)


def _write_planned_split(params, param_range):
    """A study that chose its training / validation / test shares before the runs (params.py SPLIT): the runs are
    already divided, so write that division as the split (with its validation runs) - no separate Apply split step."""
    try:
        import params as pmod                     # the problem folder's params.py
    except ImportError:
        return
    if not hasattr(pmod, "split_masks"):
        # the studio's params.py: training and test drawn on their own, no validation runs; its masks are the split,
        # so a split stored by an older design (with validation runs) must not be read in their place
        (OUT / "split.json").unlink(missing_ok=True)
        return
    tr, va, te = (np.asarray(m, bool) for m in pmod.split_masks(np.asarray(params, float), np.asarray(param_range, float)))
    old = OUT / "split.json"
    if old.exists():                               # unchanged: keep the file (and its time), so later results stay valid
        try:
            o = json.loads(old.read_text(encoding="utf-8"))
            if all(np.array_equal(np.asarray(o[k], bool), m) for k, m in (("train_mask", tr), ("val_mask", va), ("test_mask", te))):
                fom_id = (lineage.load("fom") or {}).get("data_id")
                if o.get("shares") != dict(pmod.SPLIT) or (o.get("inputs") or {}).get("fom") != fom_id or o.get("version") != _version():
                    o["shares"] = dict(pmod.SPLIT)            # same masks: keep the split's identity, record its runs
                    o["inputs"], o["version"] = {"fom": fom_id}, _version()
                    o.setdefault("data_id", lineage.data_id("split", o))
                    t = old.stat().st_mtime
                    _write_json(old, o)
                    os.utime(old, (t, t))
                return
        except Exception:
            pass
    _write("split", {"method": pmod.SPLIT.get("method", "random"), "train_mask": tr, "val_mask": va, "test_mask": te,
                     "counts": [int(tr.sum()), int(va.sum()), int(te.sum())], "planned": True, "shares": dict(pmod.SPLIT)})
    print(f"[studio] split: {int(tr.sum())} training / {int(va.sum())} validation / {int(te.sum())} test runs")


def _training_matrix(fos, train_mask, centering):
    S = np.asarray(fos)[np.asarray(train_mask, bool)]
    initial = S[0, 0].copy() if S.ndim == 3 else None
    if S.ndim == 3:                       # (samples, time, dofs) -> stack time steps
        S = S.reshape(-1, S.shape[-1])
    if centering == "mean":
        ref = S.mean(axis=0)
    elif centering == "initial":          # first state of the first training run (transient examples)
        ref = initial if initial is not None else S[0].copy()
    else:
        ref = np.zeros(S.shape[1])
    return S - ref, ref


def _energy_closure_nonlinear(prob, U, s, fos, data, train_mask, opts, inner, times):
    """Energy closure of a nonlinear second-order study (M u'' + C u' + r(u) = f(t)): the energy dissipated by C and
    the work input by f, on the velocities of the training runs (rebuilt exactly by the time scheme from the stored
    displacements, problem velocity_history; finite differences otherwise).
    r is conservative here (an internal force with an energy), so it does not enter the budget."""
    from skrom.workflow import energy_closure, velocity_from_displacement
    from skrom.workflow.energy_closure import EnergyClosure

    S = np.asarray(fos)
    if S.ndim != 3:
        raise ValueError("energy closure needs time histories, and this study stores one state per run")
    prob._setup()
    s = np.asarray(s, float)
    rank = int(np.sum(s > s[0] * max(S.shape[1] * S.shape[0], S.shape[2]) * np.finfo(float).eps)) if s.size else U.shape[1]
    p_max = int(min(U.shape[1], rank, int(opts.get("energy_p_max") or 200)))
    weight = None
    if inner != "euclidean":
        from skrom.utils.reduced_basis import fem_inner_product
        weight = fem_inner_product(prob.domain()["basis"], inner)
    params = np.asarray(data["param_list"], float).reshape(S.shape[0], -1)
    Wd, Wf, Wd_full, Wf_full, forced = np.zeros(p_max), np.zeros(p_max), 0.0, 0.0, False
    for i in np.flatnonzero(np.asarray(train_mask, bool)):
        C, F = prob.energy_terms(params[i])
        if C is None:
            raise ValueError("energy closure needs damping: this study dissipates no energy (set Rayleigh damping), "
                             "so the energy budget has nothing to converge on")
        vel = prob.velocity_history(params[i], S[i]) if hasattr(prob, "velocity_history") else velocity_from_displacement(S[i], times)
        one = energy_closure(U, vel, times, C, F, weight=weight, p_max=p_max)
        Wd += one.dissipated
        Wd_full += one.dissipated_full
        if one.work_input is not None:
            forced = True
            Wf += one.work_input
            Wf_full += one.work_input_full
    ec = EnergyClosure(np.arange(1, p_max + 1), Wd, Wf if forced else None, Wd_full, Wf_full if forced else None)
    return ec, {"tol": float(opts.get("energy_tol") or 1e-4), "p_max": p_max, "order": 2, "forced": forced,
                "dissipated": float(Wd[-1]), "work_input": float(Wf[-1]) if forced else None,
                "dissipated_full": float(Wd_full), "work_input_full": float(Wf_full) if forced else None}


def _energy_closure(U, s, fos, data, train_mask, opts, inner, ref):
    """skrom.workflow.energy_closure on the training runs of a time-dependent linear study.

    The budget terms come from the problem's assembled forms:
    second order (M u'' + C u' + K u = f): velocity field, damping C, loads f;
    first order  (M u' + K u = f):         state field, stiffness K, loads f.
    Velocities are finite differences of the stored displacement histories.

    Experimental here: the criterion was validated for the steady-state vibration of structures, and the
    studio applies it to the whole transient window of each training run.
    """
    from skrom.problem_classes import masterclass as master
    from skrom.workflow import energy_closure, velocity_from_displacement
    from skrom.workflow.energy_closure import EnergyClosure

    prob = master.get_problem(master.PROBLEM)
    times = vars(sys.modules[type(prob).__module__]).get("TIMES")
    if times is not None and hasattr(prob, "energy_terms"):
        return _energy_closure_nonlinear(prob, U, s, fos, data, train_mask, opts, inner, np.asarray(times, float))
    if times is None or not all(hasattr(prob, a) for a in ("matrices", "load")):
        raise ValueError("energy closure needs a time-dependent linear study (first or second order in time), "
                         "whose damping or diffusion operator and load history are assembled from its terms")
    S = np.asarray(fos)
    if S.ndim != 3:
        raise ValueError("energy closure needs time histories, and this study stores one state per run")
    times = np.asarray(times, float)
    second_order = hasattr(prob, "damping")

    class _Cls:
        cur_itr = 0

    c = _Cls()
    prob.fom_operators(c)
    s = np.asarray(s, float)
    rank = int(np.sum(s > s[0] * max(S.shape[1] * S.shape[0], S.shape[2]) * np.finfo(float).eps)) if s.size else U.shape[1]
    p_max = int(min(U.shape[1], rank, int(opts.get("energy_p_max") or 200)))
    weight = None
    if inner != "euclidean":
        from skrom.utils.reduced_basis import fem_inner_product
        weight = fem_inner_product(prob.domain()["basis"], inner)
    params = np.asarray(data["param_list"], float).reshape(S.shape[0], -1)
    Wd, Wf, Wd_full, Wf_full, forced = np.zeros(p_max), np.zeros(p_max), 0.0, 0.0, False
    for i in np.flatnonzero(np.asarray(train_mask, bool)):
        p = prob.assemble_kwargs(params[i])
        mats = prob.matrices(c, p)
        F = np.stack([prob.load(c, p, t) for t in times])
        F = F if np.any(F) else None
        if second_order:
            one = energy_closure(U, velocity_from_displacement(S[i], times), times, prob.damping(mats), F, weight=weight, p_max=p_max)
        else:
            one = energy_closure(U, S[i], times, mats["stiffness"], F, weight=weight, p_max=p_max, reference=ref)
        Wd += one.dissipated
        Wd_full += one.dissipated_full
        if one.work_input is not None:
            forced = True
            Wf += one.work_input
            Wf_full += one.work_input_full
    ec = EnergyClosure(np.arange(1, p_max + 1), Wd, Wf if forced else None, Wd_full, Wf_full if forced else None)
    return ec, {"tol": float(opts.get("energy_tol") or 1e-4), "p_max": p_max, "order": 2 if second_order else 1, "forced": forced,
                "dissipated": float(Wd[-1]), "work_input": float(Wf[-1]) if forced else None,
                "dissipated_full": float(Wd_full), "work_input_full": float(Wf_full) if forced else None}


def stage_basis(opts):
    from skrom.rom.rom_utils import load_rom_data
    from skrom.utils.reduced_basis.svd import svd_mode_selector, svd_mode_selector_var

    fos, data = load_rom_data(None, "ROM_data")
    train_mask, _, _ = _split_masks(data)
    centering = opts.get("centering", "mean")
    X, ref = _training_matrix(fos, train_mask, centering)
    tol = float(opts.get("tolerance", 1e-7))
    algo = opts.get("algorithm", "svd")
    t0 = time.perf_counter()
    inner = opts.get("inner_product", "euclidean")
    M = None
    if inner != "euclidean":                     # POD in a finite-element inner product (fem_inner_product + weighted_pod)
        from skrom.problem_classes import masterclass as master
        from skrom.utils.reduced_basis import fem_inner_product, weighted_pod
        dom = master.get_problem(master.PROBLEM).domain()
        M = fem_inner_product(dom["basis"], inner)
        n_sel, U, s = weighted_pod(X, M, tolerance=tol, algorithm=opts.get("weighted_algorithm", "qr"))
        print(f"[studio] weighted POD ({inner} inner product): {n_sel} modes")
    elif algo == "svd":
        n_sel, U, s = svd_mode_selector(X, tolerance=tol, modes=True, return_singular_values=True)
    elif algo == "variance":
        from skrom.utils.reduced_basis.svd import _svd
        n_sel = int(svd_mode_selector_var(X, tolerance=tol, modes=True)[0])
        U, s, _ = _svd(X)
    else:
        from skrom.utils.reduced_basis import pod
        n_sel, U, s = pod(X, method=algo, tolerance=tol, **opts.get("pod_kwargs", {}))
    n_tol = int(n_sel)
    curve_rows = None
    if opts.get("selection") in ("val", "1se", "target"):   # mode_convergence on the validation set + select_modes
        from skrom.workflow import mode_convergence, select_modes
        _, va, _ = _split_masks(data)
        if not va.any():
            raise ValueError("validation-based selection needs validation runs: set a Validation share in Snapshots > 1, then run the full model (stored runs load)")
        # whole runs, (runs, time, dofs) when transient: one relative error per run, as Results reports it
        Vs = np.asarray(fos)[va]
        Ts = np.asarray(fos)[np.asarray(train_mask, bool)]
        curve = mode_convergence(np.asarray(U), Ts, Vs, ref=ref, weight=M)
        rule = {"val": "min", "1se": "1se", "target": "target"}[opts["selection"]]
        n_sel = int(select_modes(curve, rule=rule, target=opts.get("target")))
        curve_rows = curve.as_rows()
        print(f"[studio] validation selection ({rule}): {n_sel} modes")
    energy_rows, energy_info = None, None
    if opts.get("selection") == "energy":                   # energy closure (Bhattacharyya and Cusumano, 2025)
        ec, energy_info = _energy_closure(np.asarray(U), s, fos, data, train_mask, opts, inner, ref)
        n_sel = int(ec.select(tol=energy_info["tol"]))
        energy_rows = ec.as_rows()
        print("[studio] energy closure is validated for steady-state vibration; its use on a transient window is experimental")
        print(f"[studio] energy closure (tol {energy_info['tol']:g}, P_max {energy_info['p_max']}): {n_sel} modes; "
              f"variance criterion at {tol:g}: {n_tol} modes")
    if opts.get("n_modes"):                       # a dimension you choose, whatever variance it captures
        want = int(opts["n_modes"])
        n_sel = min(want, int(np.shape(U)[1]))
        if n_sel < want:
            print(f"[studio] {want} modes asked, {n_sel} exist (one per independent training snapshot): keeping {n_sel}")
        else:
            print(f"[studio] fixed number of modes: {n_sel}")
    n_sel = int(n_sel) + int(opts.get("extra_modes") or 0)
    V = np.asarray(U)[:, :n_sel]
    lineage.begin_publish("basis")
    np.save(OUT / "V_sel.npy", V)
    np.save(OUT / "train_ref.npy", ref)
    _hook("after_basis", V=V, singular_values=np.asarray(s) if s is not None else None, n_modes=int(n_sel))
    from skrom.utils.reduced_basis.svd import _relative_reconstruction_error
    s = np.asarray(s, float) if s is not None else np.array([])
    rel = _relative_reconstruction_error(s) if s.size else s
    _write("basis", {
        "n_sel": int(n_sel), "n_from_tolerance": n_tol, "tolerance": tol, "inner_product": inner,
        "selection": opts.get("selection", "tol"), "mode_curve": curve_rows, "algorithm": algo, "centering": centering,
        "algorithm_used": algo if inner == "euclidean" else "weighted_pod (" + str(opts.get("weighted_algorithm", "qr")) + ")",
        "energy_curve": energy_rows, "energy": energy_info,
        "singular_values": s[:400], "relative_error": rel[:400],
        "n_train_rows": int(X.shape[0]), "n_dofs": int(X.shape[1]),
        "seconds": time.perf_counter() - t0,
    })
    lineage.finish_publish("basis")


def _online_metrics(fos, sol, metrics_fn):
    """compute_rom_error_metrics_flat (+ H1 energy-norm error for stationary problems) + the study's own metrics."""
    from skrom.workflow import evaluate_metrics, register_metric, unregister_metric
    metrics = metrics_fn(fos, sol)
    if np.asarray(fos).ndim == 2:
        try:
            from skrom.problem_classes import masterclass as master
            from skrom.utils.reduced_basis import fem_inner_product
            import contextlib, io as _io
            with contextlib.redirect_stdout(_io.StringIO()):
                dom = master.get_problem(master.PROBLEM).domain()
            import scipy.sparse as _sp
            K = fem_inner_product(dom["basis"], "h1")
            m2 = metrics_fn(fos, sol, _sp.block_diag([K] * len(fos), format="csr"))   # H1 per test sample
            for k in ("energy_norm_error", "relative_energy_norm_error"):
                if k in m2:
                    metrics[k] = m2[k]
        except Exception as exc:
            print(f"[studio] energy norm skipped: {type(exc).__name__}: {exc}")
    study = json.loads(Path("study.json").read_text(encoding="utf-8")) if Path("study.json").exists() else {}
    code = (study.get("metrics") or "").strip()
    names = []
    if code:
        ns = {"np": np}
        exec(code, ns)
        for k, f in ns.items():
            if callable(f) and not k.startswith("_") and getattr(f, "__module__", None) is None and k != "np":
                register_metric(k, f)
                names.append(k)
        metrics = evaluate_metrics(np.asarray(fos), np.asarray(sol), base=metrics)
        for k in names:
            unregister_metric(k)
    return metrics


def _log_run(name, metrics, errors, speedups, config):
    """Append to skrom.workflow.ExperimentLog and refresh the compare_results table."""
    from skrom.studio import lineage
    from skrom.workflow import ExperimentLog, compare_results
    flat = {k: v for k, v in metrics.items() if np.ndim(v) == 0 and not isinstance(v, dict)}
    flat["mean_error_pct"] = float(np.mean(errors))
    flat["max_error_pct"] = float(np.max(errors))
    flat["mean_speedup"] = float(np.mean(speedups))
    dataset = lineage.comparison_dataset(_version())
    ExperimentLog("ROM_data/experiments.jsonl").log(
        name, config={**config, "dataset": dataset}, metrics=_jsonable(flat), stage="test",
    )
    saved = lineage.load("rom_results") or {}
    store = saved.get("runs", {}) if dataset is not None and saved.get("dataset") == dataset else {}
    store[name] = {"relative_errors": list(map(float, errors)), "speedups": list(map(float, speedups)),
                   "solutions": list(range(len(errors)))}
    _write("rom_results", {"dataset": dataset, "runs": store})
    _write("compare", {"dataset": dataset, "rows": compare_results(store)})


def _step_errors(fos, sol):
    """Relative L2 error per time step for each test run (transient problems), else []."""
    fos, sol = np.asarray(fos, float), np.asarray(sol, float)
    if fos.ndim != 3 or fos.shape != sol.shape:
        return []
    num = np.linalg.norm(fos - sol, axis=2)
    norms = np.linalg.norm(fos, axis=2)
    # a step whose solution is (nearly) zero, e.g. a zero initial state, is measured against the size of its run:
    # dividing by its own tiny norm gave values like 1e294
    floor = 1e-8 * norms.max(axis=1, keepdims=True)
    return num / np.maximum(np.maximum(norms, floor), np.finfo(float).tiny)


def stage_rom(opts):
    from skrom.problem_classes import masterclass as master

    started = time.perf_counter()
    V = np.load(OUT / "V_sel.npy")
    ref = np.load(OUT / "train_ref.npy")
    from skrom.rom.rom_utils import load_rom_data
    _, data = load_rom_data(None, "ROM_data")
    tr, _, te = _split_masks(data)
    rom = master.rom_simulation(V_sel=V, train_ref=ref, n_sel=V.shape[1], train_mask=tr, test_mask=te)
    rom.run_rom_simulation()
    fos = np.asarray(rom.fos_test_data)
    sol = np.asarray(rom.rom_solutions)
    if fos.ndim == 3:
        from skrom.rom.rom_error_est_t import compute_rom_error_metrics_flat as metrics_fn
    else:
        from skrom.rom.rom_error_est import compute_rom_error_metrics_flat as metrics_fn
    metrics = _online_metrics(fos, sol, metrics_fn)
    lineage.begin_publish("rom", "derived")
    np.save(OUT / "rom_solutions.npy", sol)
    _hook("after_results", metrics=metrics, rom=rom)
    derived = _derived_compare(fos, sol, np.asarray(rom.param_list_test, float))
    _write("rom", {
        "n_sel": int(V.shape[1]),
        "metrics": {k: v for k, v in metrics.items() if np.ndim(v) == 0},
        "per_sample": {k: v for k, v in metrics.items() if np.ndim(v) == 1},
        "rom_error_percent": np.asarray(rom.rom_error, float),
        "speed_up": np.asarray(rom.speed_up, float),
        "evaluation_seconds": time.perf_counter() - started,
        "affine_setup": bool(getattr(rom, "_rom_terms", {})),
        "error_steps": _step_errors(fos, sol),
        "params_test": np.asarray(rom.param_list_test, float),
        "eigenvalues_rom": np.asarray(getattr(rom, "eigenvalues_rom", []), float),
        "eigenvalues_fom_test": (np.asarray(rom.eigenvalues_fom, float)[np.asarray(rom.test_mask, bool)]
                                 if hasattr(rom, "eigenvalues_fom") else []),
    })
    if derived is not None:
        _write("derived", derived)
    else:
        (OUT / "derived.json").unlink(missing_ok=True)
    lineage.finish_publish("derived", "rom")
    _log_run(f"Galerkin ROM, {V.shape[1]} modes", metrics, rom.rom_error, rom.speed_up, {"method": "none", "n_modes": int(V.shape[1])})


def _gnat_training_residuals(rom, original_train):
    """Return residual rows for the active training samples only."""
    from zipfile import BadZipFile

    from skrom.problem_classes import masterclass as master

    name = "gnat_residual_snapshots"
    stored = getattr(rom, name, None)
    if np.array_equal(rom.train_mask, original_train) and stored is not None and len(stored):
        return stored

    indices = np.flatnonzero(rom.train_mask)
    sim = master.fom_simulation(num_snapshots=int(getattr(rom, "num_snapshots", len(rom.param_list))))
    sim.param_list = np.asarray(rom.param_list)[indices]
    sim.train_mask = np.ones(len(indices), dtype=bool)
    sim.test_mask = ~sim.train_mask
    checkpoint_path, save, load = sim._checkpoint_tools()
    residuals = []
    n_solved = 0
    for index, param in zip(indices, sim.param_list):
        path = checkpoint_path(param)
        try:
            cached = load(path)
        except (OSError, ValueError, KeyError, EOFError, BadZipFile):
            cached = None
        rows = cached[2].get(name) if cached is not None else None
        if rows is None:
            sim.cur_itr = n_solved
            sol, seconds, side = sim._solve_capturing(param)
            n_solved += 1
            rows = side.setdefault(name, [])
            if cached is not None:
                sol, seconds, previous_side = cached
                previous_side.pop("__format__", None)
                side = {**previous_side, **side}
            save(path, sol, param, seconds, snap_index=int(index), side=side)
        residuals.extend(rows)
    print(f"[studio] GNAT collected residuals for {len(indices)} training samples ({n_solved} new full solves)")
    return residuals


_BENCHMARK_ORDERS = ((0, 1), (1, 0), (0, 1))


def _boundary_sampling_timing(cubature, prob, V, ref, data, params, *, progress=None):
    """Compare sampled and full quadrature with the same reduced solver and thread count."""
    from threadpoolctl import threadpool_limits

    newton = json.loads(Path("study.json").read_text(encoding="utf-8"))["equation"].get("newton") or {}
    settings = {"tol": float(newton.get("tol", 1e-10)), "maxit": int(newton.get("maxit", 20))}
    elapsed = [[], []]
    with threadpool_limits(limits=1, user_api="blas"):
        solvers = [cubature.reduced_solver(V, ref, rule, **settings) for rule in (None, data)]
        completed = 0
        for sample, param in enumerate(params, 1):
            initial = prob.initial_vector(param)
            samples = [[], []]
            for repeat, order in enumerate(_BENCHMARK_ORDERS, 1):
                for i in order:
                    if progress is not None:
                        label = "sampled quadrature" if i else "full quadrature"
                        progress(completed, f"Timing {label}: test point {sample}/{len(params)}, repeat {repeat}/{len(_BENCHMARK_ORDERS)}")
                    start = time.perf_counter()
                    solvers[i](param, initial)
                    samples[i].append(time.perf_counter() - start)
                    completed += 1
            for series, sample in zip(elapsed, samples):
                series.append(float(np.median(sample)))
    full, sampled = map(np.asarray, elapsed)
    return {"galerkin_seconds": full, "sampled_seconds": sampled, "speed_up": full / sampled,
            "repeats": len(_BENCHMARK_ORDERS), "blas_threads": 1}


def _load_hyper_model(method):
    from skrom.rom import HyperReductionData

    saved = {stage: lineage.load(stage) for stage in lineage.INPUTS}
    model = saved["hyper"] = lineage.load_hyper_training(method)
    if not model:
        raise ValueError(f"Train {method.upper()} in Hyper-reduction first to save the model.")
    lineage.require_results(("hyper",), _version(), saved=saved)
    with np.load(OUT / f"hyper_{method}_model.npz", allow_pickle=False) as arrays:
        model_arrays = dict(arrays)
    if "status" in model_arrays:
        model_arrays["status"] = int(model_arrays["status"])
    return HyperReductionData(method, metadata=model.get("metadata") or {}, **model_arrays), model


HYPER_CACHE = OUT / "hyper_cache"
HYPER_CACHE_KEEP = 8          # trained models kept per method


def _sampled_forms_id():
    """The form files: which part of the residual is sampled is not in the physics fingerprint (it does not change
    a full-model run), but it changes every training matrix."""
    return lineage._sha(*[Path(f).read_text(encoding="utf-8") if Path(f).is_file() else ""
                          for f in ("linear_forms.py", "bilinear_forms.py")])


def _hyper_cache_key(method, opts, train_kw):
    """Identity of a training: what it was built from (physics, runs, split, basis) and how it was trained.
    Training is the expensive step, so the same inputs reuse the stored model, like scikit-rom's (mu, physics)
    checkpoints of the full-model runs."""
    ids = {s: (lineage.load(s) or {}).get("data_id") for s in ("fom", "split", "basis")}
    how = {k: opts.get(k) for k in ("snapshot_stride", "state_scales", "compress_rows")}
    return lineage._sha(_version(), method, ids, how, _jsonable(train_kw), _sampled_forms_id())


def _hyper_cache_load(method, key):
    from skrom.rom import HyperReductionData
    npz, meta = HYPER_CACHE / f"{method}_{key}.npz", HYPER_CACHE / f"{method}_{key}.json"
    try:
        info = json.loads(meta.read_text(encoding="utf-8"))
        with np.load(npz, allow_pickle=False) as arrays:
            model_arrays = dict(arrays)
    except (OSError, ValueError):
        return None
    if "status" in model_arrays:
        model_arrays["status"] = int(model_arrays["status"])
    os.utime(npz)                                  # recently used models are kept longest
    return HyperReductionData(method, metadata=info.get("metadata") or {}, **model_arrays), info.get("train_seconds")


def _hyper_cache_store(method, key, arrays, metadata, seconds):
    HYPER_CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(HYPER_CACHE / f"{method}_{key}.npz", **arrays)
    _write_json(HYPER_CACHE / f"{method}_{key}.json", {"metadata": metadata, "train_seconds": seconds})
    old = sorted(HYPER_CACHE.glob(f"{method}_*.npz"), key=lambda p: p.stat().st_mtime, reverse=True)
    for p in old[HYPER_CACHE_KEEP:]:
        p.unlink(missing_ok=True)
        p.with_suffix(".json").unlink(missing_ok=True)


HYPER_SVD_SKETCH = 300        # singular triplets kept by the SVD preview of an ECSW/ECM training matrix


def _hyper_svd_key(method, opts):
    """Identity of a training matrix: what it is built from, not how the cubature is fitted."""
    ids = {s: (lineage.load(s) or {}).get("data_id") for s in ("fom", "split", "basis")}
    how = {k: opts.get(k) for k in ("snapshot_stride", "state_scales")}
    return lineage._sha(_version(), "svd", method, ids, how, _sampled_forms_id())


def _hyper_svd(M):
    """Leading singular values and right singular vectors of a training matrix, randomized as the ECSW and ECM
    trainers do it (sklearn randomized_svd, 30 oversamples, 2 power iterations); a full SVD when it is small."""
    k = min(HYPER_SVD_SKETCH, min(M.shape))
    if k >= min(M.shape) - 30:
        _, S, Vt = np.linalg.svd(M, full_matrices=False)
    else:
        from sklearn.utils.extmath import randomized_svd
        _, S, Vt = randomized_svd(M, n_components=k, n_oversamples=30, n_iter=2, random_state=22)
    return S[:k], Vt[:k]


def _hyper_svd_store(method, key, S, Vt, shape):
    HYPER_CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(HYPER_CACHE / f"svd_{method}_{key}.npz", S=S, Vt=Vt, shape=np.asarray(shape))
    old = sorted(HYPER_CACHE.glob(f"svd_{method}_*.npz"), key=lambda p: p.stat().st_mtime, reverse=True)
    for p in old[4:]:
        p.unlink(missing_ok=True)


def _hyper_svd_load(method, key):
    try:
        with np.load(HYPER_CACHE / f"svd_{method}_{key}.npz", allow_pickle=False) as f:
            return f["S"], f["Vt"], tuple(int(n) for n in f["shape"])
    except (OSError, ValueError, KeyError):
        return None


def _svd_preview(method, M, t0, key=None, store=True):
    """Compute SVD: singular values of a hyper-reduction training matrix (ECSW / ECM element contributions,
    DEIM nonlinear-term snapshots, GNAT residual snapshots), so the number of modes can be chosen before the fit."""
    M = np.asarray(M, float)
    print(f"[studio] SVD of the {M.shape[0]} x {M.shape[1]} {method.upper()} training matrix "
          f"({'randomized, ' + str(HYPER_SVD_SKETCH) + ' leading modes' if min(M.shape) - 30 > HYPER_SVD_SKETCH else 'full'})", flush=True)
    S, Vt = _hyper_svd(M)
    if store and key:
        try:
            _hyper_svd_store(method, key, S, Vt, M.shape)
        except OSError as exc:
            print(f"[studio] could not keep the singular vectors: {exc}")
    _write(f"hyper_{method}_svd", {"method": method, "singular_values": S, "shape": list(M.shape),
                                   "seconds": time.perf_counter() - t0})
    print(f"[studio] {method.upper()}: {len(S)} singular values, sigma_last / sigma_1 = "
          f"{S[-1] / S[0]:.2e}. Pick the number of modes, then Train.", flush=True)


def _svd_modes(method, train_kw):
    """Training modes the trainer is asked for: ECSW svd=True with n_components, ECM n_components."""
    k = train_kw.get("n_components")
    if k in (None, "") or (method == "ecsw" and not train_kw.get("svd")):
        return None
    return int(k)


def _same_saved_hyper_model(method, artifact, arrays, info):
    active = lineage.load_hyper_training(method)
    if not active or (OUT / "hyper.pending").exists():
        return False
    expected = lineage.stamp("hyper", _jsonable(info), _version())
    if any(active.get(key) != expected[key] for key in ("data_id", "inputs", "version")):
        return False
    from zipfile import BadZipFile

    try:
        with np.load(artifact, allow_pickle=False) as saved:
            return set(saved.files) == set(arrays) and all(
                np.array_equal(saved[name], values) for name, values in arrays.items())
    except (OSError, ValueError, BadZipFile):
        return False


def stage_hyper(opts):
    """Train a hyper-ROM or evaluate a saved model on the held-out samples."""
    from skrom.problem_classes import masterclass as master
    from skrom.rom import HyperReductionData, collect_hyperreduction_snapshots, train_hyperreduction
    from skrom.rom.linear_form_rom import LinearFormROM
    from skrom.rom.rom_utils import compute_nonlinear_snapshots, reconstruct_solution

    started = time.perf_counter()
    method = opts.get("method", "ecsw")
    if method not in lineage.HYPER_METHODS:
        raise ValueError(f"unknown hyper-reduction method {method!r}")
    # the methods this study implements, as the Hyper-reduction node offers them (studio/record.json, else problem_def.py)
    from .record import _hyper_methods
    rec_file = OUT / "record.json"
    implemented = (json.loads(rec_file.read_text(encoding="utf-8")).get("hyper_implemented") if rec_file.exists() else None)         or _hyper_methods(Path("problem_def.py").read_text(encoding="utf-8"))
    if not implemented.get(method, False):
        offered = ", ".join(m.upper() for m, ok in implemented.items() if ok) or "none"
        raise ValueError(f"{method.upper()} is not available for this study (available: {offered}). "
                         "Choose another method in Hyper-reduction, or use the Galerkin ROM.")
    train_kw = dict(opts.get("train", {}))
    V = np.load(OUT / "V_sel.npy")
    ref = np.load(OUT / "train_ref.npy")
    with np.load("ROM_data/ROM_simulation_data.npz", allow_pickle=False) as metadata:
        original_train = np.asarray(metadata["train_mask"], bool)
        tr, _, te = _split_masks(metadata)
    rom = master.rom_simulation(V_sel=V, train_ref=ref, n_sel=V.shape[1], train_mask=tr, test_mask=te)
    prob = master.get_problem(master.PROBLEM)
    boundary_cubature = method in ("ecsw", "ecm") and getattr(prob, "supports_boundary_cubature", False)
    # time-dependent studies: ECSW / ECM on the volume step residual, boundary terms assembled on their facets
    volume_steps = method in ("ecsw", "ecm") and not boundary_cubature and hasattr(prob, "hyper_training_blocks")
    if (getattr(prob, "has_nonlinear_boundary_forms", not getattr(prob, "supports_gnat", True))
            and not boundary_cubature and not volume_steps):
        raise ValueError("Hyper-reduction is unavailable for this study's nonlinear boundary forms. Use the Galerkin ROM.")
    prob._setup()
    cubature = prob.boundary_cubature() if boundary_cubature else None
    evaluate_only = bool(opts.get("evaluate_only"))
    svd_only = bool(opts.get("svd_only"))   # Compute SVD: the spectrum of the training / snapshot matrix only, no fit
    artifact = OUT / f"hyper_{method}_model.npz"
    cache_key = cached = None
    if not evaluate_only:
        cache_key = _hyper_cache_key(method, opts, train_kw)
        cached = None if opts.get("retrain") or svd_only else _hyper_cache_load(method, cache_key)
        if method == "ecm" and not boundary_cubature:
            train_kw.setdefault("n_elements", prob.basis.nelems)
            train_kw.setdefault("n_gauss_points", prob.basis.dx.shape[1])
    if cached:
        data, t_train = cached
        print(f"[studio] Reusing the stored {method.upper()} model trained on this same basis, runs and options "
              f"(training took {t_train or 0:.1f} s). Tick 'Train again' to retrain.", flush=True)
    elif evaluate_only:
        data, model = _load_hyper_model(method)
        t_train = model.get("train_seconds")
        train_kw = model.get("train_options") or {}
        print(f"[studio] Evaluating the saved {method.upper()} model.", flush=True)
    else:
        mask = np.asarray(rom.train_mask, bool)
        states = np.asarray(rom.fos_solutions)[mask]
        params = np.asarray(rom.param_list)[mask]
        t0 = time.perf_counter()
        if method in ("ecsw", "ecm"):
            # The training matrix (rows: snapshot x reduced mode, columns: elements, facets or quadrature points) is
            # the expensive part. Compute SVD stores its leading singular triplets; a training that asks for at most
            # that many modes (ECSW svd=True + n_components, ECM n_components) then starts from those compressed
            # rows, which have the same leading singular vectors, instead of rebuilding the matrix.
            svd_key, k = _hyper_svd_key(method, opts), _svd_modes(method, train_kw)
            sketch = None if svd_only or k is None or opts.get("compress_rows") else _hyper_svd_load(method, svd_key)
            if sketch is not None and k <= len(sketch[0]):
                S, Vt, shape = sketch
                M = S[:, None] * Vt
                print(f"[studio] {method.upper()}: starting from the {len(S)} stored singular triplets of the "
                      f"{shape[0]} x {shape[1]} training matrix (Compute SVD); {k} training modes", flush=True)
            elif boundary_cubature:
                M = cubature.training_matrix(method, V, states, stride=int(opts.get("snapshot_stride", 1)))
            elif volume_steps:
                from skrom.rom.linear_part import stack_row_compressed
                part = "its nonlinear part" if getattr(prob, "R_nonlinear", None) is not None else "the whole step residual"
                print(f"[studio] {method.upper()}: sampling {part}, every {int(opts.get('snapshot_stride', 1))} step(s) "
                      f"of {len(states)} training runs", flush=True)
                M = stack_row_compressed(prob.hyper_training_blocks(method, V, ref, states, params,
                                                                    stride=int(opts.get("snapshot_stride", 1))))
                print(f"[studio] {method.upper()} training matrix {M.shape} (rows compressed without loss)")
            else:
                centered = states - ref
                scales = opts.get("state_scales")
                if scales:
                    centered = np.concatenate([float(c) * centered for c in scales])
                    params = np.tile(params, (len(scales), 1))
                if hasattr(prob, "E"):                      # energy form: ECM on the energy (NonlinearFormROM)
                    from skrom.rom import NonlinearFormROM
                    form = NonlinearFormROM(prob.E, prob.basis, V, prob.free_dofs)
                else:
                    sampled = prob.R if getattr(prob, "R_nonlinear", None) is None else prob.R_nonlinear   # nonlinear part only
                    form = LinearFormROM(sampled, prob.basis, V, free_dofs=prob.free_dofs)
                M = collect_hyperreduction_snapshots(method, centered, ref, V, reconstruct_solution, form, params, prob.assemble_kwargs)
                print(f"[studio] {method.upper()} training matrix {M.shape}")
            if svd_only:
                return _svd_preview(method, M, t0, key=svd_key)
            if method == "ecsw" and opts.get("compress_rows"):
                _, _, Vt = np.linalg.svd(M, full_matrices=False)
                M = Vt[: int(opts["compress_rows"])]
                print(f"[studio] compressed to {M.shape} with the SVD row space")
            if boundary_cubature:
                data = cubature.train(method, V, states, stride=int(opts.get("snapshot_stride", 1)), matrix=M, **train_kw)
            else:
                data = train_hyperreduction(method, M, **train_kw)
        elif method == "gnat":
            if not getattr(prob, "supports_gnat", True):
                raise ValueError("GNAT is unavailable for this study; its residual cannot be sampled by the volume forms.")
            M = collect_hyperreduction_snapshots("gnat", np.asarray(_gnat_training_residuals(rom, original_train), dtype=float))
            print(f"[studio] GNAT residual snapshots {M.shape}")
            if svd_only:
                return _svd_preview(method, M, t0, store=False)
            data = train_hyperreduction("gnat", M, basis=prob.basis, free_dofs=np.asarray(prob.free_dofs), **train_kw)
        elif method == "deim":
            free = np.asarray(prob.free_dofs)
            F = compute_nonlinear_snapshots(prob.fom_rhs, states, params)[:, free]
            print(f"[studio] DEIM snapshots {F.shape}")
            if svd_only:
                return _svd_preview(method, F, t0, store=False)
            data = train_hyperreduction("deim", F, basis=prob.basis, reduced_basis=V[free], free_dofs=free, **train_kw)
        t_train = time.perf_counter() - t0
        _hook("after_hyperreduction", method=method, data=data)
    active = cubature.display_cells(data) if boundary_cubature else np.asarray(data.active_elements)
    if boundary_cubature:
        n_facets = data.metadata["sampled_facets"]
        n_points = data.metadata["sampled_quadrature_points"]
        print(f"[studio] {method.upper()}: {n_facets}/{data.metadata['total_facets']} facets, "
              f"{n_points}/{data.metadata['total_quadrature_points']} surface points")
        sample_label = f"{n_facets} facets" if method == "ecsw" else f"{n_points} surface points"
    else:
        sample_label = f"{active.size} elements"
        print(f"[studio] {method.upper()}: {active.size} active elements of {prob.basis.nelems}")
    model_info = {
        "method": method, "n_active_elements": int(active.size), "n_elements": int(prob.basis.nelems),
        "active_elements": active[:20000], "metadata": data.metadata,
        "train_seconds": t_train, "train_options": train_kw, "trained_model": True,
    }
    if not evaluate_only:
        if not (OUT / "mesh_view.json").exists() or not (OUT / "probes.npz").exists():
            _save_display(prob.basis)
        try:
            from skrom.utils.visualization import save_hyperreduction_vtk
            Path("results").mkdir(exist_ok=True)
            display_data = data
            filename = f"results/{method}_elements.vtk"
            display_method = method
            if boundary_cubature:
                support = np.zeros(prob.basis.nelems)
                support[active] = 1
                display_data = HyperReductionData.ecsw(support)
                filename = f"results/{method}_element_support.vtk"
                display_method = "ecsw"
            save_hyperreduction_vtk(prob.basis, display_data, filename, method=display_method)
            print(f"[studio] wrote {filename}")
        except Exception as exc:
            print(f"[studio] hyper-reduction VTK skipped: {type(exc).__name__}: {exc}")
        from dataclasses import fields
        arrays = {item.name: value for item in fields(HyperReductionData)
                  if item.name not in ("method", "metadata") and (value := getattr(data, item.name)) is not None}
        if not cached:
            try:
                _hyper_cache_store(method, cache_key, arrays, _jsonable(data.metadata), t_train)
            except OSError as exc:
                print(f"[studio] could not keep a copy of the trained model: {exc}")
        if cached and _same_saved_hyper_model(method, artifact, arrays, model_info):
            _write(f"hyper_{method}_training", dict(model_info, reused=True))
            return
        lineage.begin_publish("hyper")
        np.savez(artifact, **arrays)
        _write(f"hyper_{method}_training", dict(model_info, reused=bool(cached)))
        (OUT / f"hyper_{method}.json").unlink(missing_ok=True)
        if (lineage.load("hyper") or {}).get("method") == method:
            (OUT / "hyper.json").unlink()
        lineage.finish_publish("hyper")
        print(f"[studio] Saved the trained {method.upper()} model. Evaluate it in Results.", flush=True)
        return

    print(progress_line(method.upper(), 0, 2, f"Evaluating accuracy on {len(rom.param_list_test)} held-out test points"), flush=True)
    rom.run_hyper_rom_simulation(data)
    print(progress_line(method.upper(), 1, 2, "Saving test fields and metrics"), flush=True)
    fos = np.asarray(rom.fos_test_data)
    sol = np.asarray(rom.hyper_rom_solutions)
    if fos.ndim == 3:
        from skrom.rom.rom_error_est_t import compute_rom_error_metrics_flat as metrics_fn
    else:
        from skrom.rom.rom_error_est import compute_rom_error_metrics_flat as metrics_fn
    metrics = _online_metrics(fos, sol, metrics_fn)
    previous = (lineage.load("hyper") or {}).get("method") if not (OUT / "hyper.pending").exists() else None
    lineage.begin_publish("hyper")
    legacy = OUT / "hyper_solutions.npy"
    if previous in lineage.HYPER_METHODS and previous != method and legacy.exists():
        previous_path = OUT / f"hyper_{previous}_solutions.npy"
        if not previous_path.exists():
            legacy.replace(previous_path)
    np.save(OUT / "hyper_solutions.npy", sol)
    np.save(OUT / f"hyper_{method}_solutions.npy", sol)
    evaluation_seconds = time.perf_counter() - started
    for tag in ("hyper", f"hyper_{method}"):
        _write(tag, {
            **model_info,
            "metrics": {k: v for k, v in metrics.items() if np.ndim(v) == 0},
            "rom_error_percent": np.asarray(rom.hyper_rom_error, float),
            "params_test": np.asarray(rom.param_list_test, float),
            "speed_up": np.asarray(rom.hyper_speed_up, float),
            "evaluation_seconds": evaluation_seconds,
            "error_steps": _step_errors(fos, sol),
        })
    lineage.finish_publish("hyper")
    _log_run(f"{method.upper()}, {V.shape[1]} modes, {sample_label}", metrics, rom.hyper_rom_error, rom.hyper_speed_up,
             {"method": method, "n_modes": int(V.shape[1]), "n_active_elements": int(active.size), **{k: v for k, v in train_kw.items() if np.ndim(v) == 0}})


def stage_evaluate_hyper(opts):
    """Evaluate a saved hyper-reduced model on the held-out samples."""
    stage_hyper({**opts, "evaluate_only": True})


def stage_benchmark_sampling(opts):
    """Measure the cost of full and sampled quadrature on the same reduced problem."""
    method = opts.get("method", "ecsw")
    _, prob = _problem()
    if method not in ("ecsw", "ecm") or not getattr(prob, "supports_boundary_cubature", False):
        raise ValueError("The sampling benchmark requires boundary cubature with ECSW or ECM.")
    data, model = _load_hyper_model(method)
    with np.load("ROM_data/ROM_simulation_data.npz", allow_pickle=False) as metadata:
        _, _, test = _split_masks(metadata)
        params = np.asarray(metadata["param_list"])[test]
    if not len(params):
        raise ValueError("Set aside held-out test points before benchmarking.")
    V, ref = np.load(OUT / "V_sel.npy"), np.load(OUT / "train_ref.npy")
    total = sum(map(len, _BENCHMARK_ORDERS)) * len(params)

    def progress(completed, detail):
        print(progress_line(method.upper(), completed, total, detail), flush=True)

    progress(0, "Preparing the sampling benchmark")
    prob._setup()
    timing = _boundary_sampling_timing(prob.boundary_cubature(), prob, V, ref, data, params, progress=progress)
    _write(f"hyper_{method}_benchmark", {
        "benchmark_method": method, "model_id": model["data_id"], "timing": timing,
    })


def stage_record(opts):
    """Workbench record of this folder (files, mesh, frames, modes, stage results)."""
    from skrom.studio.record import build_record
    from skrom.studio.record import minimal_record
    study = json.loads(Path("study.json").read_text(encoding="utf-8"))
    try:
        rec = build_record(study)
    except Exception as exc:  # e.g. the mesh cannot be built yet: keep the study visible with the error
        print(f"[studio] record: {type(exc).__name__}: {exc}")
        rec = minimal_record(study, error=f"{type(exc).__name__}: {exc}")
    OUT.mkdir(exist_ok=True)
    _write_json(OUT / "record.json", rec)


def _split_masks(data):
    """Train / validation / test masks: studio/split.json when present, else the params.py masks."""
    f = OUT / "split.json"
    if f.exists():
        s = json.loads(f.read_text(encoding="utf-8"))
        if len(s["train_mask"]) == len(data["train_mask"]):
            return (np.asarray(s["train_mask"], bool), np.asarray(s["val_mask"], bool), np.asarray(s["test_mask"], bool))
        print("[studio] the stored split is for a different number of samples; using the params.py masks (run the full model again: it applies the split set in Snapshots > 1)")
        f.rename(OUT / "split.stale.json")
    tm = np.asarray(data["train_mask"], bool)
    return tm, np.zeros_like(tm), np.asarray(data["test_mask"], bool)


def stage_split(opts):
    """skrom.workflow.train_val_test_split on the sampled parameters."""
    from skrom.rom.rom_utils import load_rom_data
    from skrom.workflow import train_val_test_split
    _, data = load_rom_data(None, "ROM_data")
    params = np.asarray(data["param_list"], float).reshape(len(data["param_list"]), -1)
    sp = train_val_test_split(params, val_fraction=float(opts.get("val_fraction", 0.2)),
                              test_fraction=float(opts.get("test_fraction", 0.2)),
                              method=opts.get("method", "random"), seed=int(opts.get("seed", 0)),
                              param_range=np.asarray(data["param_range"], float))
    tr, va, te = sp.as_tuple()
    print("[studio] split:", sp.summary() if hasattr(sp, "summary") else (int(tr.sum()), int(va.sum()), int(te.sum())))
    _retime_split_tests(data, np.asarray(te, bool))
    old = lineage.load("split")
    if (old and old.get("version") == _version()
            and (old.get("inputs") or {}).get("fom") == (lineage.load("fom") or {}).get("data_id")
            and all(np.array_equal(np.asarray(old.get(k, []), bool), np.asarray(m, bool))
                    for k, m in (("train_mask", tr), ("val_mask", va), ("test_mask", te)))):
        print("[studio] split unchanged: the stored split is kept, so the results built on it stay current")
        return
    _write("split", {"method": opts.get("method", "random"), "train_mask": tr, "val_mask": va, "test_mask": te,
                     "counts": [int(tr.sum()), int(va.sum()), int(te.sum())]})


def _retime_split_tests(data, test_mask):
    """Test runs of a new split whose stored full-model time was measured while parallel workers ran: solve them
    again alone (after one solve of sample 0, which rebuilds the operators a solver keeps from its first sample) and
    store that time in their checkpoints and in ROM_data, so ROM speed-ups compare with a serial full-model time."""
    import contextlib
    import io as _io
    from skrom.studio import parallel
    shared = parallel.shared_timing(os.getcwd())
    if not shared or "fos_time" not in data:
        return
    from skrom.problem_classes import masterclass as master
    with contextlib.redirect_stdout(_io.StringIO()):
        sim = master.fom_simulation(num_snapshots=8)      # the problem; the runs come from ROM_data
    plist = data["param_list"]
    path_of = sim._checkpoint_tools()[0]
    redo = [int(i) for i in np.flatnonzero(test_mask) if path_of(plist[i]).name in shared]
    if not redo:
        return
    print(f"[studio] {len(redo)} test run(s) of this split were timed while other workers ran: solving them again "
          "alone, so the ROM speed-up is measured against a serial full-model time", flush=True)
    sim.train_mask = np.asarray(data["train_mask"], bool)
    times = np.asarray(data["fos_time"], float).copy()
    sim.solve_with_checkpoint(plist[0], index=0)
    for i in redo:
        _, times[i], _ = sim.solve_with_checkpoint(plist[i], index=i, force=True)
    lineage.begin_publish("fom")
    f = Path("ROM_data") / "ROM_simulation_data.npz"
    with np.load(f, allow_pickle=True) as saved:
        arrays = {k: saved[k] for k in saved.files}
    arrays["fos_time"] = times
    tmp = f.with_name("ROM_simulation_data.tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, f)
    fom = lineage.load("fom")
    if fom and "fos_time" in fom:                       # same runs and solutions: its identity (data_id) is unchanged
        _write_json(OUT / "fom.json", dict(fom, fos_time=times))
    lineage.finish_publish("fom")
    parallel.forget_shared(os.getcwd(), {path_of(plist[i]).name for i in redo})


def _greedy_sampler(name, param_ranges, n, seed):
    """n parameter points from the study's sampler (params.py my_sampler for a Python sampler)."""
    from skrom.rom import rom_utils as ru
    d = len(param_ranges)
    if name == "python":
        import params as pmod
        return np.asarray(pmod.my_sampler(param_ranges, n, seed=seed), float).reshape(n, d)
    if name in ("generate_lhs", "generate_gaussian_samples"):
        return np.asarray(getattr(ru, name)(d, n, param_ranges, seed=seed), float).reshape(n, d)
    return np.asarray(ru.generate_sobol(d, n, param_ranges, seed=seed), float).reshape(n, d)


def stage_greedy(opts):
    """skrom.workflow.residual_greedy: candidates scored by the full-order residual of the lifted ROM solution,
    one full-order solve per iteration where the estimate is worst, POD-greedy enrichment. Needs no earlier runs:
    it writes ROM_data itself (greedy solves as training runs, plus optional test runs for Results)."""
    import contextlib
    import io as _io
    from skrom.problem_classes import masterclass as master
    from skrom.rom.rom_utils import rom_data_gen, reconstruct_solver_output
    from skrom.workflow import residual_greedy

    prob = master.get_problem(master.PROBLEM)
    if not hasattr(prob, "greedy_residual"):
        raise ValueError("this problem type has no full-order residual for greedy (eigenproblems): "
                         "use a fixed sample and Compute SVD instead")
    with contextlib.redirect_stdout(_io.StringIO()):
        sim = master.fom_simulation(num_snapshots=8)      # domain, parameter ranges; its param_list is replaced below
    ranges = [tuple(map(float, r)) for r in np.asarray(sim.param_range, float).reshape(-1, 2)]
    sampler = opts.get("sampler", "generate_sobol")
    n_pool = max(4, int(opts.get("n_candidates", 64)))
    available_cpus = getattr(os, "process_cpu_count", os.cpu_count)() or 1
    scoring_workers = int(opts.get("workers") or min(4, available_cpus))
    seed0 = int(opts.get("seed", 0))
    fresh = bool(opts.get("fresh_pool", True))
    pool = (lambda it: _greedy_sampler(sampler, ranges, n_pool, seed0 + 1000 + it)) if fresh \
        else _greedy_sampler(sampler, ranges, n_pool, seed0 + 1000)
    tol = float(opts.get("tol", 1e-3))
    print(f"[studio] residual greedy: {'a fresh pool of ' if fresh else 'one pool of '}{n_pool} candidates "
          f"({sampler}){' per iteration' if fresh else ''}, target {tol:g}, at most {int(opts.get('max_iter', 20))} more full-model solves")

    def progress(row):
        _write("greedy_progress", {"history": res_rows + [row]})
        res_rows.append(row)

    res_rows = []
    from threadpoolctl import threadpool_limits
    # Thousands of small projections and reduced Newton solves dominate candidate scoring.
    with threadpool_limits(limits=1, user_api="blas"):
        res = residual_greedy(prob, sim, pool, tol=tol, max_iter=int(opts.get("max_iter", 20)),
                              modes_per_step=int(opts.get("modes_per_step", 1)), inner=opts.get("inner", "h1"),
                              verbose=True, on_iteration=progress, affine=bool(opts.get("affine", True)),
                              workers=scoring_workers, folder=os.getcwd())
    V, ref = np.asarray(res.V), np.asarray(res.ref)
    prob = getattr(sim.fom_solver, "__self__", prob)         # the problem object greedy used (mesh, dofs, caches)
    check = None
    if not getattr(prob, "greedy_rates_from_rom", False):    # residual of a full-order solution: ~0 when the residual matches the solver
        check = res.estimator(res.params[-1], res.solutions[-1])
        print(f"[studio] check: residual estimate of the last full-model solution {check:.2e} (should be ~0)")

    # optional test runs: true errors for Results, and the estimator's effectivity on them
    n_test = int(opts.get("n_test", 0))
    test_params = _greedy_sampler(sampler, ranges, n_test, seed0 + 7919) if n_test > 0 else np.zeros((0, len(ranges)))
    test_sols, test_secs, effect, n_loaded_test = [], [], [], 0
    for j, mu in enumerate(test_params):
        print(progress_line("Greedy test", j, n_test, f"starting sample {j + 1}, params={mu}"), flush=True)
        sim.cur_itr = len(res.params) + j
        sim.train_mask = np.r_[np.ones(len(res.params), bool), np.zeros(j + 1, bool)]
        u, dt, was = sim.solve_with_checkpoint(mu, index=len(res.params) + j)
        u = np.asarray(u, float)
        test_secs.append(dt)
        test_sols.append(u)
        n_loaded_test += int(was)
        print(progress_line("Greedy test", j + 1, n_test, sample_detail(j, mu, was, dt)), flush=True)
        est = res.estimator(mu)
        from skrom.workflow.residual_greedy import _RomState
        st = _RomState(V, ref, res.params, res.solutions)
        u_r = np.asarray(reconstruct_solver_output(prob.rom_solver(cls=st, param=mu), V, ref, prob.rom_solver), float)
        u_r = u_r.reshape(u.shape) if u_r.size == u.size else u_r.T.reshape(u.shape)
        err = float(np.linalg.norm(u - u_r) / max(np.linalg.norm(u), 1e-300))            # as Results reports it
        err_x = res.x_norm(u - u_r) / max(res.x_norm(u), 1e-300)                         # in the estimate's own norm
        effect.append({"mu": mu.tolist(), "true_rel_error": err, "true_rel_error_x": err_x, "estimate": est,
                       "effectivity": est / err_x if err_x > 1e-12 else None})     # below 1e-12 both are round-off
        print(f"[studio] test run {j + 1}/{n_test}: true rel. error {err:.3e} (same norm as the estimate: {err_x:.3e}), "
              f"estimate {est:.3e}" + (f", effectivity {est / err_x:.2f}" if err_x > 1e-12 else ", exact to round-off"))

    # ROM_data, as fom_simulation.run_simulation writes it: the greedy solves are the training runs
    sols = [np.asarray(s, float) for s in res.solutions] + test_sols
    sim.param_list = np.vstack([np.asarray(res.params, float), test_params]) if n_test else np.asarray(res.params, float)
    sim.fos_solutions = np.asarray(sols)
    sim.fos_time = list(res.seconds) + test_secs
    sim.train_mask = np.r_[np.ones(len(res.params), bool), np.zeros(n_test, bool)]
    sim.test_mask = ~sim.train_mask
    sim.num_snapshots = len(sols)
    sim.train_ref = ref
    sim.cur_itr = len(sols) - 1
    new = set(vars(sim)) - sim._baseline_attrs
    lineage.begin_publish("fom", "basis", "greedy")
    rom_data_gen({k: getattr(sim, k) for k in new if not k.startswith("_")}, os.getcwd())

    OUT.mkdir(exist_ok=True)
    np.save(OUT / "V_sel.npy", V)
    np.save(OUT / "train_ref.npy", ref.reshape(-1))
    for stale in ("split.json",):                         # the greedy runs are their own split
        (OUT / stale).unlink(missing_ok=True)
    sol = np.asarray(sim.fos_solutions)
    _write("fom", {"n_samples": len(sols), "params": np.asarray(sim.param_list, float), "param_range": np.asarray(sim.param_range, float),
                   "train_mask": sim.train_mask, "test_mask": sim.test_mask, "fos_time": np.asarray(sim.fos_time, float),
                   "snapshot_shape": list(sol.shape), "greedy": True})
    norm = res.norm                                       # "stiffness": residual_greedy measured in sym(K), not `inner`
    _write("greedy", {"indicator": "residual", "inner": "stiffness" if norm == "stiffness" else opts.get("inner", "h1"),
                      "fresh_pool": fresh, "n_candidates": n_pool,
                      "sampler": sampler, "picked_params": np.asarray(res.params, float), "history": res.history,
                      "converged": bool(res.converged), "n_modes": int(V.shape[1]), "n_fom_solves": int(res.n_fom_solves),
                      "tol": tol, "affine": bool(opts.get("affine", True)) and bool(getattr(prob, "greedy_affine", False)), "check_estimate": check, "test": effect, "n_loaded": int(sum(res.loaded) + n_loaded_test), "floor": res.floor, "stop_reason": res.stop_reason,
                      "estimate_norm": norm})
    _write("basis", {"n_sel": int(V.shape[1]), "n_from_tolerance": int(V.shape[1]), "tolerance": tol,
                     "algorithm": "greedy", "centering": "first state of the first greedy solve", "singular_values": [],
                     "relative_error": [], "n_train_rows": int(res.n_fom_solves), "n_dofs": int(V.shape[0]), "seconds": 0.0})
    lineage.finish_publish("greedy", "basis", "fom")
    (OUT / "greedy_progress.json").unlink(missing_ok=True)
    print(f"[studio] greedy: {res.n_fom_solves} full-model solves, {V.shape[1]} modes, "
          f"{ {'target': 'converged', 'floor': 'stopped at the full model residual floor', 'captured': 'stopped: the basis already reproduces the full model', 'limit': 'stopped at the limit'}.get(res.stop_reason, res.stop_reason) }; ROM_data written ({len(res.params)} training"
          f"{', ' + str(n_test) + ' test' if n_test else ''} runs); "
          f"{sum(res.loaded) + n_loaded_test} of {len(res.params) + n_test} full-model runs loaded from ckpt/, not solved")


def _residual_indicator(master):
    """skrom.workflow.ResidualIndicator for generated linear stationary problems (None otherwise)."""
    from skrom.workflow import ResidualIndicator, stability_constant
    prob = master.get_problem(master.PROBLEM)
    if not (hasattr(prob, "matrices") and hasattr(prob, "load")) or "TIMES" in vars(__import__(type(prob).__module__)):
        return None

    class _Cls:
        cur_itr = 0

    c = _Cls()
    prob.fom_operators(c)
    centre = np.asarray(prob.parameters(1)[1], float).reshape(-1, 2).mean(axis=1)   # mu = 0 can be invalid (E = 0)
    if "stiffness" not in prob.matrices(c, prob.assemble_kwargs(centre)):
        return None
    free = np.asarray(prob.free_dofs)
    K = lambda mu: prob.matrices(c, prob.assemble_kwargs(mu))["stiffness"]
    f = lambda mu: prob.load(c, prob.assemble_kwargs(mu))
    alpha = (lambda mu: stability_constant(K(mu), free)) if len(free) <= 60000 else None
    return ResidualIndicator(K, f, free_dofs=free, alpha=alpha)


def _query_fom_path(mu):
    return lineage.query_fom_path(mu, _version(), OUT.parent)


def _read_query_fom(path):
    if path is not None:
        try:
            with np.load(path, allow_pickle=False) as saved:
                return saved["field"], float(saved["seconds"])
        except (OSError, ValueError, KeyError):
            pass
    return None


def _query_point(q, V, ref, mu, res_ind, verify, estimator="both", *, log=False, previous=None, fom_path=None):
    import time as _t
    from skrom.workflow import hierarchical_indicator
    if previous is not None:
        u, out = previous
    else:
        u, t_rom = q.rom_solve(mu)
        out = {"rom_seconds": t_rom}
        if estimator in ("hier", "both") and V.shape[1] > 1:
            if log:
                print(f"[studio] ROM solved in {t_rom:.3g} s. Solving the smaller Galerkin ROM for the hierarchical indicator.", flush=True)
            q.set_basis(V[:, :-1], ref)
            uc, _ = q.rom_solve(mu)
            out["indicator"] = float(hierarchical_indicator(u, uc))
            q.set_basis(V, ref)
        if res_ind is not None:
            t0 = _t.perf_counter()
            r = res_ind(mu, u)
            out.update({k: (float(v) if isinstance(v, (int, float, np.number)) else v) for k, v in r.items()})   # an explanation stays text
            out["residual_seconds"] = _t.perf_counter() - t0
    fom = _read_query_fom(fom_path)
    if verify or fom is not None:
        if log:
            message = "Reusing the saved full-model solution." if fom is not None else "Solving the full model to verify the query."
            print(f"[studio] {message}", flush=True)
        v = q.verify(mu, rom_result=(u, out["rom_seconds"])) if fom is None else q.verify(mu, rom_result=(u, out["rom_seconds"]), fom_result=fom)
        if fom is None and fom_path is not None:
            with tempfile.NamedTemporaryFile(dir=fom_path.parent, suffix=".tmp", delete=False) as stream:
                pending = Path(stream.name)
                try:
                    np.savez(stream, mu=mu, field=v["u_fom"], seconds=v["fom_s"])
                    stream.close()
                    pending.replace(fom_path)
                finally:
                    stream.close()
                    pending.unlink(missing_ok=True)
        out.update({k: float(v[k]) for k in v if np.ndim(v[k]) == 0})
    return u, out


def _query_model(opts, master, V, ref, metadata):
    from skrom.workflow import RomQuery

    method = opts.get("method", "none")
    if method != "none" and method not in lineage.HYPER_METHODS:
        raise ValueError(f"unknown online ROM method {method!r}")
    estimator = opts.get("estimator", "off")
    if estimator not in ("both", "hier", "resid", "off"):
        raise ValueError(f"unknown online estimator {estimator!r}")
    info = {"method": method, "estimator": estimator}
    data = None
    if method != "none":
        if estimator != "off":
            raise ValueError("Use full-model verification to measure the error of a hyper-reduced query.")
        data, model = _load_hyper_model(method)
        info["hyper_model_id"] = model["data_id"]
    sampling = tuple(metadata[key] for key in ("param_list", "param_range", "train_mask", "test_mask"))
    return RomQuery(master, V, ref, quiet=True, hyper_data=data, fom_sampling=sampling), info


def stage_sweep(opts):
    """Sweep parameter `index` across its range (others fixed): ROM, indicators, optional true error."""
    from skrom.problem_classes import masterclass as master
    V, ref = np.load(OUT / "V_sel.npy"), np.load(OUT / "train_ref.npy")
    with np.load("ROM_data/ROM_simulation_data.npz", allow_pickle=False) as metadata:
        data = {key: metadata[key] for key in ("param_range", "param_list", "train_mask", "test_mask")}
    q, info = _query_model(opts, master, V, ref, data)
    rng = np.asarray(data["param_range"], float).reshape(-1, 2)
    base = np.asarray(opts["mu"], float)
    k, n = int(opts.get("index", 0)), int(opts.get("n", 15))
    estimator = info["estimator"]
    res_ind = _residual_indicator(master) if estimator in ("resid", "both") else None
    rows = []
    verify = bool(opts.get("verify", False))
    label = "Solving ROM and full model" if verify else "Solving ROM"
    for i, x in enumerate(np.linspace(rng[k, 0], rng[k, 1], n)):
        mu = base.copy()
        mu[k] = x
        print(progress_line("Sweep", i, n, f"{label} at {mu.tolist()}"), flush=True)
        _, o = _query_point(q, V, ref, mu, res_ind, verify, estimator)
        o["x"] = float(x)
        rows.append(o)
        print(progress_line("Sweep", i + 1, n, f"Parameter {k + 1} = {x:.4g}, ROM solved in {o['rom_seconds']:.3g} s"), flush=True)
    tr, _, _ = _split_masks(data)
    P = np.asarray(data["param_list"], float).reshape(len(tr), -1)[tr]
    _write("sweep", {**info, "index": k, "base": base, "rows": rows,
                     "train_lo": float(P[:, k].min()), "train_hi": float(P[:, k].max())})


def _saved_query(info, mu):
    query = lineage.load("query")
    if (not query or query.get("solve_timing") != "single_call"

            or any(query.get(key) != value for key, value in info.items())
            or "query" in lineage.check(_version())):
        return None
    query = next((r for r in (query.get("rows") if query.get("field_file") else None) or [query]
                  if r.get("rom_seconds") and np.array_equal(r["mu"], mu)), None)
    if query is None:
        return None
    query = dict(query)
    try:
        field = np.load(lineage.query_solution_path(Path("."), query), allow_pickle=False)
    except (OSError, ValueError):
        return None
    for key in ("stage", "finished", "inputs", "version", "data_id", "rows"):
        query.pop(key, None)
    return field, query


def stage_query(opts):
    """Solve the requested points and store the selected field preview."""
    from skrom.problem_classes import masterclass as master
    from skrom.workflow import ParameterDomain
    V, ref = np.load(OUT / "V_sel.npy"), np.load(OUT / "train_ref.npy")
    method = opts.get("method", "none")
    print(f"[studio] Preparing the {'Galerkin' if method == 'none' else str(method).upper()} ROM for the query.", flush=True)
    with np.load("ROM_data/ROM_simulation_data.npz", allow_pickle=False) as metadata:
        data = {key: metadata[key] for key in ("param_range", "param_list", "train_mask", "test_mask")}
    q, info = _query_model(opts, master, V, ref, data)
    tr, _, _ = _split_masks(data)
    dom = ParameterDomain(np.asarray(data["param_range"], float), np.asarray(data["param_list"], float).reshape(len(tr), -1)[tr])
    estimator = info["estimator"]
    verify = bool(opts.get("verify"))
    points = np.asarray(opts["points"] if "points" in opts else [opts["mu"]], dtype=float)
    index = int(opts.get("preview", 0))
    if points.ndim != 2 or points.shape[1] != len(dom.lo) or not np.isfinite(points).all() or not 0 <= index < len(points):
        raise ValueError("Enter at least one row with a finite value for every parameter.")
    verify_rows = opts.get("verify_rows", [verify] * len(points))
    if not isinstance(verify_rows, list) or len(verify_rows) != len(points) or any(type(flag) is not bool for flag in verify_rows):
        raise ValueError("Provide one FOM checkbox value per query row.")
    res_ind = None
    needs_residual = estimator in ("resid", "both")
    fn = _derived_fn()
    from uuid import uuid4

    saved = lineage.load("query") or {}
    old_rows = saved.get("rows", [saved])
    keep_rows = (len(points) == 1 and verify_rows[0] and saved.get("rows")
                 and all(saved.get(key) == value for key, value in info.items())
                 and "query" not in lineage.check(_version()))
    rows = []
    for i, (mu, compare) in enumerate(zip(points, verify_rows)):
        if len(points) > 1:
            print(progress_line("Query", i, len(points), f"Solving row {i + 1}"), flush=True)
        previous = _saved_query(info, mu) if compare else None
        if previous is None and needs_residual:
            res_ind = _residual_indicator(master)
            needs_residual = False
        message = "Reusing the saved ROM solution" if previous is not None else "Solving the ROM"
        print(f"[studio] {message} at {mu.tolist()}.", flush=True)
        u, out = _query_point(q, V, ref, mu, res_ind if previous is None else None, compare, estimator,
                              log=True, previous=previous, fom_path=_query_fom_path(mu))
        import warnings as _w
        with _w.catch_warnings():
            _w.simplefilter("ignore")
            chk = dom.check(mu)                       # the box, and the distance to the nearest training sample
        if chk["outside_by"] > 0:
            lo, hi = np.asarray(data["param_range"], float).reshape(-1, 2).T
            print(f"[studio] Warning: query {mu.tolist()} is outside the training range ({', '.join(f'{a:g} to {b:g}' for a, b in zip(lo, hi))}), "
                  f"by {chk['outside_by']:.3g} (normalized): the ROM extrapolates and its error is unknown. Tick Run in the FOM "
                  f"column to check it against the full model.", flush=True)
        elif chk.get("sparse"):
            print(f"[studio] Warning: query {mu.tolist()} is inside the range but far from every training sample: the ROM "
                  f"is less reliable there.", flush=True)
        out.update({**info, "mu": mu, "n_modes": int(V.shape[1]), "solve_timing": "single_call", "outside_by": chk["outside_by"], "inside": chk["inside"],
                    "nearest_training": chk.get("nearest_training"), "typical_spacing": chk.get("typical_spacing"),
                    "sparse": chk.get("sparse", False)})
        if fn is not None and previous is None:
            t0 = time.perf_counter()
            dq = _derived_eval(fn, u, _domain_quiet(), mu)
            out["derived_seconds"] = time.perf_counter() - t0
            out["derived"] = {k: (float(v) if v.size == 1 else {"shape": list(v.shape), "min": float(v.min()), "max": float(v.max())}) for k, v in dq.items()}
            print("[studio] derived quantities at the query:", {k: (round(v, 6) if isinstance(v, float) else v) for k, v in out["derived"].items()})
        if previous is None:
            _hook("after_online", param=mu, solution=np.asarray(u), seconds=out["rom_seconds"])
        if not out.get("field_file"):
            out["field_file"] = f"query_{uuid4().hex}.npy"
            np.save(OUT / out["field_file"], np.asarray(u))
        rows.append(out)
        print(progress_line("Query", i + 1, len(points), f"Solved row {i + 1}"), flush=True)
    # publish once, when every row is solved: a stopped query leaves the previous result and its fields as they were
    # (new field files have new names), and never a partial result that looks complete
    published = rows
    if keep_rows:
        out, mu = rows[0], points[0]
        published = [out if np.array_equal(row["mu"], mu) else row for row in old_rows]
        if not any(row is out for row in published):
            published.append(out)
    lineage.begin_publish("query")
    _write("query", dict(rows[min(index, len(rows) - 1)], rows=published))
    files = {row.get("field_file") for row in published}
    import re
    for f in OUT.glob("query_*.npy"):          # replaced rows, and fields of an earlier query that was stopped
        if re.fullmatch(r"query_[0-9a-f]{32}\.npy", f.name) and f.name not in files:
            f.unlink(missing_ok=True)
    lineage.finish_publish("query")


def stage_delete_query_fom(opts):
    """Remove a single online full-model reference and its comparison metrics."""
    mu = np.asarray(opts["mu"], dtype=float)
    if mu.ndim != 1 or not np.isfinite(mu).all():
        raise ValueError("Select a row with finite parameter values.")
    path = _query_fom_path(mu)
    if path is None or not path.is_file():
        print(f"[studio] No saved full-model reference at {mu.tolist()}.", flush=True)
        return
    query = lineage.load("query")
    if query and "query" not in lineage.check(_version()):
        changed = False
        for row in [query, *query.get("rows", [])]:
            if np.array_equal(row.get("mu"), mu):
                for key in ("rel_error_pct", "absolute_error", "speedup", "fom_s", "rom_s", "fom_setup_s", "rom_setup_s"):
                    if key in row:
                        del row[key]
                        changed = True
        if changed:
            _write("query", query)
    path.unlink()
    print(f"[studio] Deleted the saved full-model reference at {mu.tolist()}.", flush=True)


def stage_learn(opts):
    """skrom.workflow.learning_curve: validation projection error as the training set grows."""
    from skrom.rom.rom_utils import load_rom_data
    from skrom.workflow import learning_curve
    fos, data = load_rom_data(None, "ROM_data")
    tr, va, _ = _split_masks(data)
    if not va.any():
        raise ValueError("the learning curve needs validation runs: set a Validation share in Snapshots > 1, then run the full model (stored runs load)")
    S = np.asarray(fos)
    rows = learning_curve(S[tr], S[va], tolerance=float(opts.get("tolerance", 1e-6)))
    for r in rows:
        print(f"[studio] learning curve: {r['n_train']} runs, {r['n_modes']} modes, validation mean {r['val_mean_pct']:.3g} %")
    _write("learn", {"rows": rows})


def _query_rows():
    """The saved online query rows: [(row, mu, rom, fom or None)], fields (steps, dofs) when time dependent."""
    import contextlib
    import io
    result = lineage.load("query") or {}
    rows = result.get("rows") or [result]
    with contextlib.redirect_stdout(io.StringIO()):
        from skrom.problem_classes import masterclass as master
        prob = master.get_problem(master.PROBLEM)
        N = prob.domain()["basis"].N

    def steps_first(a):                              # (steps, dofs): ROM histories may be stored (dofs, steps)
        a = np.asarray(a, float)
        return a.T if a.ndim == 2 and a.shape[0] == N and a.shape[1] != N else a

    out = []
    for i, row in enumerate(rows):
        mu = np.asarray(row["mu"], float)
        rom = steps_first(np.load(lineage.query_solution_path(OUT.parent, result, i if result.get("rows") else None)))
        ref = _read_query_fom(_query_fom_path(mu))
        fom = steps_first(ref[0]) if ref is not None else None
        out.append((row, mu, rom, fom if fom is not None and fom.shape == rom.shape else None))
    return out, prob


def _export_query(opts, res_dir):
    """The online query rows as ParaView files (write_runs): per row the ROM field (array rom) and, where the row was
    checked against the full model, the full model (fom) and |fom - rom| (error); a .pvd animation for a time-dependent
    study. runs.csv lists each row's parameters. Zipped as results/paraview_query.zip."""
    import shutil
    from skrom.utils.visualization.npz_to_vtu import named_fields, write_runs
    rows, _ = _query_rows()
    runs = []
    for i, (row, mu, rom, fom) in enumerate(rows):
        arrays, names = ([rom, fom, np.abs(fom - rom)], ["rom", "fom", "error"]) if fom is not None else ([rom], ["rom"])
        runs.append((f"query row {i + 1}", arrays, mu, "query", names))
    checked = sum(fom is not None for *_, fom in rows)
    nt = runs[0][1][0].shape[0] if runs[0][1][0].ndim == 2 else 1
    every = int(opts.get("every") or max(1, nt // 50))
    folder, archive = res_dir / "paraview_query", res_dir / "paraview_query.zip"
    with tempfile.TemporaryDirectory(prefix=".paraview-", dir=res_dir) as tmp:
        staged = Path(tmp) / "paraview_query"
        sets = {tuple(r[4]) for r in runs}
        for names in sets:                         # rows with and without a full-model check: their own array sets
            group = [r[:4] for r in runs if tuple(r[4]) == names]
            write_runs(group, staged / ("with_full_model" if "fom" in names else "rom_only") if len(sets) > 1 else staged,
                       every, log=lambda m: None, fields=named_fields(), names=list(names))
        zipped = shutil.make_archive(str(Path(tmp) / "paraview_query"), "zip", staged)
        if folder.exists():
            shutil.rmtree(folder)
        staged.rename(folder)
        os.replace(zipped, archive)
    print(f"[studio] ParaView: {len(runs)} query rows written to results/paraview_query ({checked} with the full model "
          f"and the error; open the .vtu files, or the .pvd of a time-dependent study; runs.csv lists the parameters)",
          flush=True)
    return [str(archive)] + sorted(str(f) for f in folder.rglob("*") if f.is_file())


def _export_query_npz(opts, res_dir):
    """The online query rows as one NumPy file, results/query_fields.npz, laid out like the full-model data
    (ROM_data/ROM_simulation_data.npz): param_list, parameter_names, rom_solutions, fom_solutions (NaN where a row was
    not checked), has_fom, error, rom_seconds and, for a time-dependent study, times."""
    rows, prob = _query_rows()
    rom_all = np.stack([rom for _, _, rom, _ in rows])
    fom_all = np.full_like(rom_all, np.nan)
    has_fom = np.array([fom is not None for *_, fom in rows])
    for k, (*_, fom) in enumerate(rows):
        if fom is not None:
            fom_all[k] = fom
    extra = {}
    times = vars(sys.modules[type(prob).__module__]).get("TIMES")
    if rom_all.ndim == 3 and times is not None and len(times) == rom_all.shape[1]:
        extra["times"] = np.asarray(times, float)
    study = json.loads(Path("study.json").read_text(encoding="utf-8")) if Path("study.json").exists() else {}
    path = res_dir / "query_fields.npz"
    tmp = res_dir / ".query_fields.tmp.npz"
    np.savez_compressed(tmp, param_list=np.stack([mu for _, mu, _, _ in rows]), rom_solutions=rom_all,
                        fom_solutions=fom_all, has_fom=has_fom, error=np.abs(fom_all - rom_all),
                        rom_seconds=np.array([float(row.get("rom_seconds", np.nan)) for row, *_ in rows]),
                        parameter_names=np.array([q.get("name", "") for q in study.get("parameters", [])]), **extra)
    os.replace(tmp, path)
    print(f"[studio] NumPy: {len(rows)} query rows written to results/query_fields.npz ({int(has_fom.sum())} with the "
          f"full model and the error; keys {', '.join(['param_list', 'parameter_names', 'rom_solutions', 'fom_solutions', 'has_fom', 'error', 'rom_seconds'] + list(extra))})",
          flush=True)
    return [str(path)]


def _export_paraview(opts, res_dir):
    """Every current full-model run as ParaView files (skrom.utils.visualization.npz_to_vtu.write_runs): one .vtu per
    run, or a .pvd animation per time-dependent run, plus runs.csv with each run's parameters and set; zipped."""
    import shutil
    from skrom.rom.rom_utils import load_rom_data
    from skrom.utils.visualization.npz_to_vtu import write_runs
    fos, data = load_rom_data(None, "ROM_data")
    tr, va, te = _split_masks(data)
    params = np.asarray(data["param_list"], float).reshape(len(tr), -1)
    label = np.where(tr, "training", np.where(va, "validation", np.where(te, "test", "")))
    runs = []
    for i, run in enumerate(fos):
        arr = None if isinstance(run, tuple) else np.asarray(run)
        fields = [np.asarray(x, float) for x in run] if arr is None or arr.dtype == object else [arr.astype(float)]
        runs.append((f"run {i}", fields, params[i], str(label[i])))
    nt = runs[0][1][0].shape[0] if runs[0][1][0].ndim == 2 else 1
    every = int(opts.get("every") or max(1, nt // 50))              # about 50 frames per time-dependent run
    if nt > 1:
        print(f"[studio] ParaView: {len(runs)} time-dependent runs, every {every}. of {nt} steps (and the last)", flush=True)
    folder, archive = res_dir / "paraview_runs", res_dir / "paraview_runs.zip"
    with tempfile.TemporaryDirectory(prefix=".paraview-", dir=res_dir) as tmp:
        staged = Path(tmp) / "paraview_runs"
        from skrom.utils.visualization.npz_to_vtu import named_fields
        write_runs(runs, staged, every, log=lambda m: None, fields=named_fields())
        zipped = shutil.make_archive(str(Path(tmp) / "paraview_runs"), "zip", staged)
        if folder.exists():
            shutil.rmtree(folder)
        staged.rename(folder)
        os.replace(zipped, archive)
    print(f"[studio] ParaView: {len(runs)} runs written to results/paraview_runs (open the .vtu files, or the .pvd of a "
          f"time-dependent run; runs.csv lists each run's parameters and set)", flush=True)
    return [str(archive)] + sorted(str(f) for f in folder.glob("*") if f.is_file())


def _export_vtk(opts, res_dir):
    """Build a complete VTK export before replacing the previously generated files."""
    import contextlib
    import importlib
    import io
    import shutil
    import tempfile

    from skrom.problem_classes import masterclass as master
    from skrom.rom.rom_utils import load_rom_data
    from skrom.utils.visualization import generate_vtk, save_vtk_time_series

    with contextlib.redirect_stdout(io.StringIO()):
        dom = master.get_problem(master.PROBLEM).domain()
    basis, mesh = dom["basis"], dom["mesh"]
    fos, data = load_rom_data(None, "ROM_data")
    _, _, te = _split_masks(data)
    rom = np.load(OUT / "rom_solutions.npy")
    test = np.asarray(fos)[te]
    n = min(int(opts.get("n", 5)), len(test))
    vector = type(basis.elem).__name__ == "ElementVector"
    output = res_dir / "vtk"
    archive = res_dir / "vtk_fields.zip"
    with tempfile.TemporaryDirectory(prefix=".vtk-", dir=res_dir) as tmp:
        tmp = Path(tmp)
        frames = tmp / "frames"
        frames.mkdir()
        field = "solution" if not vector and basis.nodal_dofs.shape[0] == 1 else None   # scalar: point data on the mesh
        from skrom.utils.visualization.npz_to_vtu import named_fields, write_runs
        fields = named_fields()
        if len(fields) > 1:          # named unknowns (ux, uy, p): each a point array, the velocity a vector; no warping
            every = max(1, test.shape[1] // 20) if test.ndim == 3 else 1
            r = rom[:n]
            if test.ndim == 3 and r.shape != test[:n].shape and np.swapaxes(r, 1, 2).shape == test[:n].shape:
                r = np.swapaxes(r, 1, 2)     # ROM histories stored (dofs, steps): align with the full model's (steps, dofs)
            for tag, arr in (("fom", test[:n]), ("rom", r), ("error", np.abs(test[:n] - r))):
                write_runs([(f"test run {i + 1}", [arr[i]], None, "test") for i in range(n)], frames / tag, every,
                           log=lambda m: None, mesh=mesh, basis=basis, fields=fields)
        elif test.ndim == 3:
            nt = test.shape[1]
            times = np.asarray(getattr(importlib.import_module("problem_def"), "TIMES", []), float)
            if times.shape != (nt,):
                times = np.arange(nt, dtype=float)
                print("[studio] vtk: problem_def.TIMES not found; time stamps are step numbers")
            for i in range(n):
                for tag, history in (("fom", test[i]), ("rom", rom[i])):
                    values = history.T if history.shape[0] == nt else history
                    save_vtk_time_series(
                        values, times, mesh, basis, 1.0, frames, f"{tag}_test{i}",
                        interval=max(1, nt // 20), field_name=field,
                    )
        else:                                                   # Test_k = report's "test run k"
            generate_vtk(test, rom, mesh, basis, num_test=n, out_dir=frames, split_dim=vector,
                         field_name=field, indices=np.arange(n))

        staged_archive = shutil.make_archive(str(tmp / "vtk_fields"), "zip", frames)
        previous = tmp / "previous"
        if output.exists():
            output.rename(previous)
        try:
            frames.rename(output)
            os.replace(staged_archive, archive)
        except OSError:
            if not frames.exists() and output.exists():
                output.rename(frames)
            if previous.exists():
                previous.rename(output)
            raise
    return [str(archive)] + sorted(str(path) for path in output.rglob("*") if path.is_file())


def _require_report_results():
    """The report needs current Galerkin ROM results, or at least one current hyper-reduction evaluation."""
    try:
        lineage.require_results(("rom",), _version())
    except ValueError:
        saved = {s: lineage.load(s) for s in lineage.INPUTS}
        for m in lineage.HYPER_METHODS:
            h = lineage.load(f"hyper_{m}")
            if h and h.get("rom_error_percent") is not None and "hyper" not in lineage.check(_version(), {**saved, "hyper": h}):
                return
        raise


def stage_export(opts):
    """Exports through scikit-rom: VTK fields (generate_vtk / save_vtk_time_series), HDF5 snapshots
    (save_array_list_h5), accuracy report (export_report), notebook (write_notebook + rom_workflow_cells)."""
    from skrom.rom.rom_utils import load_rom_data
    kind = opts.get("kind", "vtk")
    if kind in ("report", "vtk", "hdf5", "paraview", "query", "query_npz"):
        if kind == "report":
            _require_report_results()
        else:   # HDF5 and the ParaView files of all runs: the snapshots alone; the query exports: its own result
            lineage.require_results(("fom",) if kind in ("hdf5", "paraview") else ("query",) if kind.startswith("query") else ("rom",), _version())
        lineage.begin_publish(f"export_{kind}")
    res_dir = Path("results")
    res_dir.mkdir(exist_ok=True)
    out = []
    if kind == "vtk":
        out = _export_vtk(opts, res_dir)
    elif kind == "paraview":
        out = _export_paraview(opts, res_dir)
    elif kind == "query":
        out = _export_query(opts, res_dir)
    elif kind == "query_npz":
        out = _export_query_npz(opts, res_dir)
    elif kind == "hdf5":
        from skrom.utils.hdf5_store import save_array_list_h5
        fos, data = load_rom_data(None, "ROM_data")
        save_array_list_h5(res_dir / "snapshots.h5", list(np.asarray(fos)),
                           metadata={"param_list": np.asarray(data["param_list"]).tolist()})
        out = [str(res_dir / "snapshots.h5")]
        rom_current = lineage.load("rom") is not None and "rom" not in lineage.check(_version())
        if rom_current and (OUT / "rom_solutions.npy").exists():      # ROM solutions only when they fit the study
            save_array_list_h5(res_dir / "rom_solutions.h5", list(np.load(OUT / "rom_solutions.npy")))
            out.append(str(res_dir / "rom_solutions.h5"))
        else:
            (res_dir / "rom_solutions.h5").unlink(missing_ok=True)
    elif kind == "report":
        from skrom.workflow import export_report
        from skrom.studio.report import build_report
        want_sweep = bool(opts.get("sweep", False))
        if want_sweep and (not lineage.load("sweep") or "sweep" in lineage.check(_version())):
            print("[studio] No current parameter sweep to include in the report.", flush=True)
        out += build_report(fields=bool(opts.get("fields", True)), sweep=want_sweep, deform=bool(opts.get("deform", True)))
        saved = {stage: lineage.load(stage) for stage in lineage.INPUTS}
        stale = lineage.check(_version(), saved)
        rom_current = bool(saved["rom"]) and "rom" not in stale
        report_inputs = [
            stage for stage in lineage.INPUTS["export_report"]
            if saved[stage] and stage not in stale
            and (stage != "sweep" or want_sweep)
            and (stage != "derived" or rom_current)
        ]
        if rom_current:
            metrics = dict(lineage.load("rom")["metrics"])
            metrics.pop("quantiles", None)
            for ext in ("md", "csv", "json"):          # the metric tables alone (report.html is the full report)
                export_report(metrics, res_dir / f"metrics.{ext}", name=f"ROM accuracy report: problem_{Path.cwd().name[8:]}")
                out.append(str(res_dir / f"metrics.{ext}"))
        else:
            print("[studio] The Galerkin ROM was not evaluated: no metrics.md / .csv / .json tables (the report covers "
                  "the hyper-reduced results).", flush=True)
            for ext in ("md", "csv", "json"):
                (res_dir / f"metrics.{ext}").unlink(missing_ok=True)
    elif kind == "notebook":
        from skrom.workflow import rom_workflow_cells, write_notebook
        study = json.loads(Path("study.json").read_text(encoding="utf-8"))
        nb = Path(f"{Path.cwd().name}.ipynb")
        stored = lineage.load("basis") if "basis" not in lineage.check(_version()) else None   # the basis Results evaluated
        write_notebook(nb, rom_workflow_cells(title=study.get("title", Path.cwd().name), tolerance=float(study.get("rom", {}).get("tolerance", 1e-7)),
                                              reference=str(study.get("rom", {}).get("reference", "mean")), basis=stored,
                                              hyper={m: r for m in lineage.HYPER_METHODS if (r := lineage.load_hyper_training(m))}))
        out = [str(nb)]
    print("[studio] exported:", ", ".join(out[:8]) + (" ..." if len(out) > 8 else ""))
    payload = {"kind": kind, "files": out}
    if kind in ("report", "vtk", "hdf5", "paraview", "query", "query_npz"):
        used = ({"_inputs": ["fom"] + (["rom"] if rom_current else [])} if kind == "hdf5"
                else {"_inputs": report_inputs} if kind == "report" else {})
        _write(f"export_{kind}", dict(payload, **used))
        lineage.finish_publish(f"export_{kind}")
    _write("export", payload)


def stage_check(opts):
    """Cheap end-to-end check: import the generated problem, build the domain, assemble every form
    at the parameter midpoint, and for linear studies solve once."""
    import contextlib, io as _io
    from skrom.problem_classes import masterclass as master
    t0 = time.perf_counter()
    report = []
    with contextlib.redirect_stdout(_io.StringIO()):
        prob = master.get_problem(master.PROBLEM)
        dom = prob.domain()
        params, rng, _, _ = prob.parameters(1)
    mid = np.asarray(rng, float).reshape(-1, 2).mean(axis=1)
    b = dom["basis"]
    nd = int(np.size(dom.get("dirichlet_boundary_dofs", [])))
    report.append(f"mesh {type(dom['mesh']).__name__}: {dom['mesh'].nelements} elements, {b.N} dofs, {nd} Dirichlet dofs")
    if nd == 0:
        report.append("warning: no Dirichlet dofs were selected (check the Dirichlet boundary names / expressions)")

    class _Cls:
        cur_itr = 0

    c = _Cls()
    if hasattr(prob, "matrices"):
        prob.fom_operators(c)
        p = prob.assemble_kwargs(mid)
        mats = prob.matrices(c, p)
        for role, A in mats.items():
            report.append(f"{role} matrix assembled: {A.shape[0]} x {A.shape[1]}, {A.nnz} nonzeros")
        if hasattr(prob, "load"):
            f = prob.load(c, p)
            report.append(f"load vector |f| = {np.linalg.norm(f):.4g}")
        if "TIMES" not in vars(__import__(type(prob).__module__)) and "stiffness" in mats and b.N <= 200000 and                 type(prob).fom_solver.__qualname__.split(".")[0] == type(prob).__name__ and "mass" not in mats:
            u = prob.fom_solver(c, mid)
            if not np.all(np.isfinite(u)):
                raise FloatingPointError("the solution at the parameter midpoint is not finite (singular system?)")
            report.append(f"solve at mu = {mid.round(6).tolist()}: max |u| = {np.max(np.abs(u)):.4g}")
    else:
        prob._setup()
        u0 = prob.initial_guess(mid) if hasattr(prob, "initial_guess") else prob.initial_vector(mid)
        if hasattr(prob, "tangent_residual"):
            K, R = prob.tangent_residual(u0, mid)
            report.append(f"tangent {K.shape[0]} x {K.shape[1]}, {K.nnz} nonzeros; |R(u0)| = {np.linalg.norm(R):.4g}")
        elif hasattr(prob, "fields"):
            kw = prob.fields(b, u0, u0, mid)
            from skfem import asm
            report.append(f"residual at the initial state |R| = {np.linalg.norm(asm(prob.R, b, **kw)):.4g}")
    for line in report:
        print("[studio] check:", line)
    _write("check", {"report": report, "seconds": time.perf_counter() - t0, "ok": True})


STAGES = {"check": stage_check, "export": stage_export, "learn": stage_learn, "sweep": stage_sweep, "split": stage_split, "greedy": stage_greedy, "query": stage_query, "delete_query_fom": stage_delete_query_fom, "record": stage_record, "mesh": stage_mesh, "fom": stage_fom, "basis": stage_basis, "rom": stage_rom, "hyper": stage_hyper, "evaluate_hyper": stage_evaluate_hyper, "benchmark_sampling": stage_benchmark_sampling}


def _register_hooks():
    """Register the study's Python hooks (functions named after skrom.workflow.hooks.STAGES)."""
    from skrom.workflow import hooks
    study = json.loads(Path("study.json").read_text(encoding="utf-8")) if Path("study.json").exists() else {}
    code = (study.get("hooks") or "").strip()
    if not code:
        return
    ns = HOOK_NS
    ns.update(np=np)
    exec(code, ns)
    for stage in hooks.STAGES:
        if callable(ns.get(stage)):
            hooks.register(stage, ns[stage], name=stage)
            print(f"[studio] hook registered: {stage}")


HOOK_NS = {}          # the study's Python hooks; derived_quantities(u, domain, mu) is read from here


def _derived_fn():
    fn = HOOK_NS.get("derived_quantities")
    return fn if callable(fn) else None


def _domain_quiet():
    import contextlib, io as _io
    from skrom.problem_classes import masterclass as master
    with contextlib.redirect_stdout(_io.StringIO()):
        return master.get_problem(master.PROBLEM).domain()


def _derived_eval(fn, u, dom, mu):
    """derived_quantities(u, domain, mu) -> {name: scalar or array}, as float arrays."""
    out = fn(np.asarray(u), dom, np.asarray(mu, float))
    if not isinstance(out, dict):
        raise TypeError("derived_quantities must return a dict {name: value}, e.g. {'max von Mises': 1.2e8, 'stress': sigma}")
    return {str(k): np.asarray(v, float) for k, v in out.items()}


def _derived_compare(fos, sol, params):
    """Evaluate derived_quantities on every test run for the full model and the ROM; compare them."""
    fn = _derived_fn()
    if fn is None:
        for f in (OUT / "derived.json", OUT / "derived_fields.npz"):      # no function any more: no stale comparison
            f.unlink(missing_ok=True)
        return None
    dom = _domain_quiet()
    F, R, t_rom = [], [], []
    for u_f, u_r, mu in zip(fos, sol, params):
        F.append(_derived_eval(fn, u_f, dom, mu))
        t0 = time.perf_counter()
        R.append(_derived_eval(fn, u_r, dom, mu))
        t_rom.append(time.perf_counter() - t0)
    tiny = np.finfo(float).tiny
    qs, arrays = [], {}
    for name in F[0]:
        f = np.stack([d[name] for d in F])
        r = np.stack([d[name] for d in R])
        diff = (f - r).reshape(len(f), -1)
        ref = f.reshape(len(f), -1)
        rel = 100 * np.linalg.norm(diff, axis=1) / np.maximum(np.linalg.norm(ref, axis=1), tiny)
        scalar = f[0].size == 1
        q = {"name": name, "kind": "scalar" if scalar else "field", "shape": list(f.shape[1:]),
             "rel_error_pct": rel, "mean_rel_error_pct": float(rel.mean()), "max_rel_error_pct": float(rel.max())}
        if scalar:
            q.update(fom=f.ravel(), rom=r.ravel())
        else:
            safe = "".join(c if c.isalnum() else "_" for c in name)
            arrays[safe + "_fom"], arrays[safe + "_rom"] = f, r
        qs.append(q)
        print(f"[studio] derived quantity {name}: mean relative error {rel.mean():.3g} %, max {rel.max():.3g} %")
    if arrays:
        np.savez_compressed(OUT / "derived_fields.npz", **arrays)
    return {"quantities": qs, "seconds_per_rom_eval": float(np.mean(t_rom)), "n_test": len(F)}


def _hook(stage, **ctx):
    from skrom.workflow import hooks
    if hooks.has(stage):
        hooks.run(stage, **ctx)


def _require_fresh_inputs(stage):
    """Refuse to compute on inputs from another version of the study, or built from replaced inputs."""
    stage = "hyper" if stage in ("evaluate_hyper", "benchmark_sampling") else stage
    if stage in ("split", "basis", "learn", "rom", "hyper", "query", "sweep"):
        lineage.require(stage, _version())


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")
    stage = sys.argv[1]
    opts = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8")) if len(sys.argv) > 2 else {}
    try:
        if stage != "record":
            _register_hooks()
        _require_fresh_inputs(stage)
        STAGES[stage](opts)
        if stage == "record":
            (OUT / "record.error.json").unlink(missing_ok=True)
        else:
            try:
                stage_record({})
                (OUT / "record.error.json").unlink(missing_ok=True)
            except Exception as exc:  # the stage itself succeeded; the server shows that the record is behind it
                print(f"[studio] workbench record not updated: {type(exc).__name__}: {exc}")
                OUT.mkdir(exist_ok=True)
                _write_json(OUT / "record.error.json", {"stage": stage, "error": f"{type(exc).__name__}: {exc}",
                                                        "traceback": traceback.format_exc(),
                                                        "finished": time.strftime("%Y-%m-%d %H:%M:%S")})
    except Exception as exc:  # readable explanation first, full traceback kept for the Messages detail
        from skrom.studio.checks import explain
        tb = traceback.format_exc()
        hint = explain(exc, tb, Path.cwd())
        _write(stage + ".error", {"error": hint, "detail": f"{type(exc).__name__}: {exc}", "traceback": tb})
        print(f"[studio] Error: {hint}")
        print("[studio] details:\n" + tb)
        sys.exit(1)


if __name__ == "__main__":
    sys.path.insert(0, os.getcwd())
    main()
