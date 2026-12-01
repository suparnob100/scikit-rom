"""Parallel full-model runs that fill the per-sample checkpoint store; the serial run then assembles them.

TL;DR
-----
``prefill(folder, n, workers, mode, force)`` solves the samples of ``parameters(n)`` with ``workers`` threads or
processes. Every worker has its own ``fom_simulation`` (its own problem object, operators and lists), and each
sample goes through ``fom_simulation.solve_with_checkpoint``: the checkpoint holds the complete result of that
sample, its solution and its side results (eigenvalues, GNAT residuals). Nothing is gathered from shared lists.
``masterclass.fom_simulation.run_simulation`` then loads every sample in sample order, restoring side results to the
right samples, and writes ROM_data exactly as a serial run does.

Threads suit linear studies (the sparse solver releases the GIL, no start-up cost). Processes suit nonlinear studies,
whose Newton loops are Python and hold the GIL; numerical libraries are limited to one thread per process.

Timing: a solve that runs while other workers run is slower than the same solve alone, and the ROM's speed-up is
the full model's stored solve time over the ROM's. Samples already stored are not solved again, test runs can be
left to the serial run (``serial_test``) so their time is measured alone, and every checkpoint the workers write is
listed in ``ckpt/shared_timing.json``: the worker re-times such a run alone before it is used as a test run.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from functools import partial
from pathlib import Path

import numpy as np

from skrom.workflow._progress import progress_line, sample_detail, sample_subset

_SIM = {}                     # per process: the worker's fom_simulation
_LOCAL = threading.local()    # per thread
_SHARED = "shared_timing.json"  # in ckpt/: checkpoints whose solve time was measured while other workers ran


def shared_timing(folder):
    """Names of the checkpoints in ``folder/ckpt`` whose stored solve time was measured while other workers ran."""
    try:
        return set(json.loads((Path(folder) / "ckpt" / _SHARED).read_text(encoding="utf-8")))
    except (OSError, ValueError, TypeError):
        return set()


def _save_shared(folder, names):
    f = Path(folder) / "ckpt" / _SHARED
    if not names:
        f.unlink(missing_ok=True)
        return
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(sorted(names)), encoding="utf-8")
    os.replace(tmp, f)


def mark_shared(folder, names):
    if names:
        _save_shared(folder, shared_timing(folder) | set(names))


def forget_shared(folder, names):
    """These checkpoints were solved again alone: their stored time is a serial one now."""
    have = shared_timing(folder)
    if have & set(names):
        _save_shared(folder, have - set(names))


def test_runs(probe, folder):
    """Samples a ROM can be tested on: the test runs of params.py and of an applied split (studio/split.json)."""
    test = np.asarray(getattr(probe, "test_mask", []), bool)
    try:
        split = np.asarray(json.loads((Path(folder) / "studio" / "split.json").read_text(encoding="utf-8"))["test_mask"], bool)
        if split.shape == test.shape:
            test = test | split
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return test


def _new_sim(folder, n):
    os.chdir(folder)
    if folder not in sys.path:
        sys.path.insert(0, folder)
    from skrom.problem_classes import masterclass as master
    with contextlib.redirect_stdout(io.StringIO()):
        sim = master.fom_simulation(num_snapshots=n)
    return sim


def _proc_init(folder, n):
    _SIM["sim"] = _new_sim(folder, n)


def _proc_solve(i, force):
    sim = _SIM["sim"]
    return _solve(sim, i, force)


def _solve(sim, i, force):
    t0 = time.perf_counter()
    _, _, loaded = sim.solve_with_checkpoint(sim.param_list[i], index=i, force=force)
    return i, time.perf_counter() - t0, bool(loaded)


def choose_mode(mode, equation_type):
    """'auto': processes for nonlinear studies (Python Newton loops hold the GIL), threads otherwise."""
    if mode in ("threads", "processes"):
        return mode
    return "processes" if str(equation_type).startswith("nonlinear") else "threads"


def prefill(folder, n, workers, mode="threads", force=False, log=print, serial_test=False):
    """Solve every missing sample's checkpoint with ``workers`` threads or processes; return per-sample info.

    Samples already stored (unless ``force``) are not solved: the serial run loads them. With ``serial_test`` the
    test runs are left to the serial run as well (their entry is ``(i, None, False)``), so the full-model time a
    ROM speed-up is measured against is a solve that ran alone.
    """
    folder = os.path.abspath(folder)
    probe = _new_sim(folder, n)
    m = len(probe.param_list)
    if log is print:
        log = partial(print, flush=True)
    out = [None] * m
    tools = getattr(probe, "_checkpoint_tools", None)
    path_of = tools()[0] if tools else None
    later = test_runs(probe, folder) if serial_test else np.zeros(m, bool)
    shared = shared_timing(folder) if serial_test else set()    # stored test runs timed under load: solved again
    stored = [bool(path_of and not force and path_of(p).exists() and not (later[i] and path_of(p).name in shared))
              for i, p in enumerate(probe.param_list)]
    todo = [i for i in range(m) if not stored[i] and not later[i]]
    workers = max(1, min(int(workers), len(todo) or 1))
    completed = 0

    def report(i, status=None, elapsed=0.0, loaded=False):
        nonlocal completed
        completed += 1
        subset = sample_subset(probe.train_mask, probe.test_mask, i)
        detail = sample_detail(i, probe.param_list[i], loaded, elapsed, subset)
        if status:
            detail = detail.rsplit(" | ", 1)[0] + " | " + status
        log(progress_line("FOM", completed, m, detail))

    def collect(ex, futures):
        for future in as_completed(futures):
            try:
                result = future.result()
            except Exception as exc:
                # stop at once: cancel the queued samples (a `with` exit alone would wait for all of them)
                i = futures[future]
                log(f"[studio] parallel: sample {i + 1}, params={' '.join(str(probe.param_list[i]).split())} failed: "
                    f"{type(exc).__name__}: {exc}; stopping the other workers")
                ex.shutdown(wait=False, cancel_futures=True)
                raise
            i, elapsed, loaded = result
            out[i] = result
            report(i, elapsed=elapsed, loaded=loaded)

    t0 = time.perf_counter()
    log(progress_line("FOM", 0, m, f"using {workers} workers ({mode})"))
    for i in range(m):
        if stored[i]:
            out[i] = (i, 0.0, True)
            report(i, "stored in ckpt/, loaded by the serial run")
        elif later[i]:
            out[i] = (i, None, False)
            report(i, "test run: solved by the serial run, so its time is measured alone")
    if todo and mode == "processes":
        saved = {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}
        os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")   # inherited by workers
        try:
            with ProcessPoolExecutor(workers, initializer=_proc_init, initargs=(folder, n)) as ex:
                collect(ex, {ex.submit(_proc_solve, i, force): i for i in todo})
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
    elif todo:
        # one simulation (problem object, lists, caches) per thread, built here: redirecting stdout inside threads
        # would swap the process-wide sys.stdout under the other threads
        pool = [probe] + [_new_sim(folder, n) for _ in range(workers - 1)]
        free = list(pool)
        lock = threading.Lock()

        def solve_thread(i):
            sim = getattr(_LOCAL, "sim", None)
            if sim is None:
                with lock:
                    sim = _LOCAL.sim = free.pop()
            return _solve(sim, i, force)
        with ThreadPoolExecutor(workers) as ex:
            collect(ex, {ex.submit(solve_thread, i): i for i in todo})
    wall = time.perf_counter() - t0
    solved = [i for i in todo if not out[i][2]]
    if path_of and solved:      # their solve times were measured while other workers ran
        mark_shared(folder, {path_of(probe.param_list[i]).name for i in solved})
    n_later = int(np.count_nonzero(later & ~np.asarray(stored, bool)))
    log(f"[studio] parallel ({mode}, {workers} workers): {len(solved)} of {m} runs solved, "
        f"{m - len(solved) - n_later} already stored in ckpt/"
        + (f", {n_later} test runs left to the serial run (timed alone)" if n_later else "") + f", {wall:.1f} s")
    return out


__all__ = ["choose_mode", "forget_shared", "mark_shared", "prefill", "shared_timing", "test_runs"]
