"""Identity of every stage result, and of the inputs it was built from.

TL;DR
-----
Each result in ``studio/<stage>.json`` is stamped when it is written with

* ``version``: the physics fingerprint of the study it was computed for (``checkpoint_version`` of the generated
  problem: mesh, element, equation, boundary conditions, parameter names);
* ``data_id``: an identity of the result itself (a hash of its arrays);
* ``inputs``: the ``data_id`` of each input stage at the moment it was used.

``check(...)`` compares these with what is on disk now. A result is stale when it was computed for another version of
the study, when one of its inputs has been recomputed or removed since, or when it carries no stamp at all (made
before stamping existed, so nothing proves what it was built from). The worker refuses stale inputs before running a
stage; the record hides stale results and says why.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np

OUT = Path("studio")

# what each stage is built from (only the inputs that exist when it runs are recorded)
INPUTS = {
    "fom": (),
    "greedy": ("fom",),
    "split": ("fom",),
    "basis": ("fom", "split"),
    "learn": ("fom", "split"),
    "rom": ("fom", "split", "basis"),
    "hyper": ("fom", "split", "basis"),
    "query": ("fom", "split", "basis"),
    "sweep": ("fom", "split", "basis"),
    "derived": ("rom",),
    "export_report": ("rom", "hyper", "fom", "split", "basis", "greedy", "learn", "derived", "query", "sweep"),
    "export_vtk": ("rom",),
    "export_hdf5": ("fom", "rom"),       # the snapshots; the ROM solutions when they were current (see stamp)
    "export_paraview": ("fom", "split"),  # every full-model run, labelled by the current split
    "export_query": ("query",),           # the online query rows: ROM field, full model and error where checked
    "export_query_npz": ("query",),       # the same, as one NumPy file
}
NAMES = {"fom": "full-model runs", "split": "dataset split", "greedy": "greedy sampling", "learn": "learning curve",
         "basis": "basis", "rom": "ROM results", "hyper": "hyper-reduction", "query": "online query", "sweep": "sweep",
         "derived": "derived quantities", "export_report": "report export", "export_vtk": "VTK export",
         "export_hdf5": "HDF5 export", "export_paraview": "ParaView export of the runs",
         "export_query": "ParaView export of the query", "export_query_npz": "NumPy export of the query"}
_SKIP = {"finished", "stage", "version", "inputs", "data_id", "reused"}   # "reused": a hyper model loaded from its cache


HYPER_METHODS = ("ecsw", "ecm", "deim", "gnat")


def load_hyper_training(method, folder=Path(".")):
    """Load the saved rule metadata, including models trained by earlier Studio versions."""
    if method not in HYPER_METHODS:
        return None
    folder = Path(folder)
    if not (folder / OUT / f"hyper_{method}_model.npz").is_file():
        return None
    model = load(f"hyper_{method}_training", folder) or load(f"hyper_{method}", folder)
    return model if model and model.get("trained_model") else None


def sampling_timings(trained_methods, folder=Path(".")):
    """Benchmarks that still match the current trained models."""
    return {m: run["timing"] for m, model in trained_methods.items()
            if (run := load(f"hyper_{m}_benchmark", folder)) and run.get("timing")
            and run.get("model_id") == model.get("data_id")
            and run.get("version") == model.get("version") and run.get("inputs") == model.get("inputs")}


def query_solution_path(folder, result, sample=None):
    result = result or {}
    rows = (result.get("rows") if result.get("field_file") else None) or [result]
    if sample is not None and not 0 <= sample < len(rows):
        raise ValueError("No saved field for this query row.")
    row = result if sample is None else rows[sample]
    if sample is not None and result.get("field_file") and not row.get("field_file"):
        raise ValueError("No saved field for this query row.")
    name = row.get("field_file", "query.npy")
    if not re.fullmatch(r"query(?:_[0-9a-f]{32})?\.npy", name):
        raise ValueError("Invalid query field file.")
    return Path(folder) / OUT / name


def query_fom_path(mu, version, folder=Path(".")):
    if not version:
        return None
    values = np.asarray(mu, dtype="<f8") + 0.0
    key = hashlib.sha256(version.encode() + b"\0" + values.tobytes()).hexdigest()
    return Path(folder) / OUT / f"query_fom_{key}.npz"


def query_fom_points(version, folder=Path("."), query=None):
    if not version:
        return []
    points = set()
    for path in (Path(folder) / OUT).glob("query_fom_*.npz"):
        try:
            with np.load(path, allow_pickle=False) as saved:
                mu = saved["mu"]
                if mu.ndim == 1 and query_fom_path(mu, version, folder) == path:
                    points.add(tuple(mu.tolist()))
        except (OSError, ValueError, KeyError):
            continue
    # Earlier archives contain only the field and timing. The last query can identify them.
    if query:
        for row in query.get("rows") or [query]:
            mu = row["mu"]
            if query_fom_path(mu, version, folder).is_file():
                points.add(tuple(mu))
    return sorted(points)


def hyper_solution_path(folder, method=None):
    """Resolve method-specific fields, including the latest run saved by older Studio versions."""
    folder = Path(folder)
    latest = folder / OUT / "hyper_solutions.npy"
    if method is None:
        return latest
    if method not in HYPER_METHODS:
        raise ValueError(f"Unknown hyper-reduction method {method!r}.")
    path = folder / OUT / f"hyper_{method}_solutions.npy"
    if path.exists():
        return path
    if (load("hyper", folder) or {}).get("method") == method:
        return latest
    return path


def begin_publish(*stages):
    """Mark related stage files unsafe until their publication is complete."""
    OUT.mkdir(exist_ok=True)
    for stage in stages:
        (OUT / f"{stage}.pending").touch()


def finish_publish(*stages):
    for stage in stages:
        (OUT / f"{stage}.pending").unlink(missing_ok=True)


def _sha(*parts):
    h = hashlib.sha1()
    for p in parts:
        if isinstance(p, (bytes, bytearray, memoryview)):
            h.update(p)
        elif isinstance(p, np.ndarray):
            h.update(str(p.dtype).encode() + str(p.shape).encode())
            h.update(np.ascontiguousarray(p).tobytes())
        else:
            h.update(json.dumps(p, sort_keys=True, default=str).encode())
    return h.hexdigest()[:16]


def data_id(stage, payload, folder=Path(".")):
    """Identity of a result: its arrays where they live in files, else its payload."""
    folder = Path(folder)
    if stage == "fom":
        f = folder / "ROM_data" / "fos_solutions.npy"
        sol = np.load(f, mmap_mode="r") if f.exists() else None
        masks = [np.asarray(payload.get(k, []), bool) for k in ("train_mask", "test_mask")]
        return _sha(np.asarray(payload.get("params", []), float), np.asarray(payload.get("param_range", []), float),
                    *masks, *([np.asarray(sol)] if sol is not None else []))
    if stage == "basis":
        arrs = [np.load(folder / OUT / n) for n in ("V_sel.npy", "train_ref.npy") if (folder / OUT / n).exists()]
        return _sha(*arrs)
    if stage == "split":
        return _sha(*(np.asarray(payload.get(k, []), bool) for k in ("train_mask", "val_mask", "test_mask")))
    return _sha({k: v for k, v in payload.items() if k not in _SKIP})


def load(stage, folder=Path(".")):
    f = Path(folder) / OUT / f"{stage}.json"
    try:
        return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None
    except (OSError, ValueError):
        return None


def current_version(folder):
    """Read the fingerprint written into the generated problem without importing it."""
    try:
        code = (Path(folder) / "problem_def.py").read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    found = re.search(r'^StudioProblem\.checkpoint_version = "(studio-[\da-f]+)"$', code, re.MULTILINE)
    return found.group(1) if found else None


def current_sampling(folder=Path(".")):
    """The planned points' fingerprint (codegen.sampling_key) written into params.py, without importing it."""
    try:
        code = (Path(folder) / "params.py").read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    found = re.search(r"^SAMPLING_KEY = ['\"]([0-9a-f]+)['\"]", code, re.MULTILINE)
    return found.group(1) if found else None


def stamp(stage, payload, version, folder=Path(".")):
    """Add version, inputs and data_id to a result about to be written (its arrays already saved).

    A payload may name the inputs it really used in ``_inputs`` (a subset of INPUTS[stage]; not stored)."""
    inputs = {}
    payload = dict(payload)
    used = payload.pop("_inputs", None)
    for s in INPUTS.get(stage, ()):
        r = load(s, folder)
        if r is not None and (used is None or s in used):
            inputs[s] = r.get("data_id")
    out = dict(payload, version=version, inputs=inputs)
    out["data_id"] = data_id(stage, out, folder)
    return out


def check(version, stages=None, folder=Path(".")):
    """{stage: why it no longer fits}, for the stages on disk. ``version`` is the current physics fingerprint."""
    stages = stages if stages is not None else {s: load(s, folder) for s in INPUTS}
    why = {}
    for s, r in stages.items():
        if s not in INPUTS:
            continue
        if (Path(folder) / OUT / f"{s}.pending").exists():
            why[s] = "publication of the result was interrupted or is still running"
        elif not r:
            continue
        elif "version" not in r:
            why[s] = "made by an earlier studio that did not record what it was built from"
        elif s == "export_report" and not r.get("inputs"):
            why[s] = "the report did not record the results it used"
        elif version and r["version"] != version:
            why[s] = "computed for an earlier version of the study (its physics changed since)"
        elif (s == "fom" and r.get("sampling_key") and not r.get("greedy")
              and (cur := current_sampling(folder)) and r["sampling_key"] != cur):
            why[s] = ("run at other parameter points (the parameter ranges, sampler, seeds, listed points or number "
                      "of runs changed since)")
        elif s in ("query", "sweep") and r.get("method", "none") != "none":
            model = load_hyper_training(r["method"], folder)
            if (not model or model.get("data_id") != r.get("hyper_model_id")
                    or (Path(folder) / OUT / "hyper.pending").exists()):
                why[s] = "built on a hyper-reduced model that was replaced or is unavailable"
        elif s == "hyper" and r.get("benchmark_method"):
            model = load_hyper_training(r["benchmark_method"], folder)
            if not model or model.get("data_id") != r.get("model_id"):
                why[s] = "timed a hyper-reduced model that was replaced or is unavailable"
    changed = True
    while changed:                                   # an input that is stale, replaced or gone makes its users stale
        changed = False
        for s, r in stages.items():
            if not r or s in why or s not in INPUTS:
                continue
            inputs = r.get("inputs") or {}
            # An older result built on the default split becomes stale as soon as a split is applied.
            if "split" in INPUTS[s] and "split" not in inputs and stages.get("split") is not None:
                why[s] = "built before the current dataset split was applied"
                changed = True
                continue
            for inp, used in inputs.items():
                cur = stages.get(inp)
                if cur is None:
                    why[s] = f"built on {NAMES.get(inp, inp)} that no longer exist"
                elif inp in why:
                    why[s] = f"built on the {NAMES.get(inp, inp)}, which are stale"
                elif cur.get("data_id") != used:
                    why[s] = f"built on earlier {NAMES.get(inp, inp)} (they were recomputed since)"
                else:
                    continue
                changed = True
                break
    return why


def require_results(stages, version, folder=Path("."), *, saved=None):
    """Require available, current results before reading their arrays."""
    if saved is None:
        saved = {s: load(s, folder) for s in INPUTS}
    why = check(version, saved, folder)
    fix = {"fom": "run the full model again (Snapshots > Run full model; runs already stored for these points are loaded)",
           "split": "run the full model again (it applies the split set in Snapshots > 1; stored runs load)", "basis": "compute the basis again (Basis)",
           "rom": "run Evaluate ROM again (Results)"}
    for s in stages:
        reason = why.get(s)
        if not reason and saved[s] is None and s != "split":
            reason = "the result has not been computed"
        if reason:
            raise ValueError(f"the {NAMES.get(s, s)} do not match the current study: {reason}. First {fix.get(s, 'run that stage again')}.")


def require(stage, version, folder=Path(".")):
    """Raise when a required input of ``stage`` is stale or missing."""
    require_results(INPUTS.get(stage, ()), version, folder)


def comparison_dataset(version, folder=Path(".")):
    """Identify the current full-model data and test split shared by comparable runs."""
    fom, split = load("fom", folder), load("split", folder)
    if not version or not (fom or {}).get("data_id") or check(version, {"fom": fom, "split": split}):
        return None
    if split and not split.get("data_id"):
        return None
    return {
        "version": version,
        "fom": fom["data_id"],
        "split": split["data_id"] if split else None,
        "default_test_mask": None if split else fom.get("test_mask"),
    }


def load_comparison(version, folder=Path(".")):
    saved = load("compare", folder)
    dataset = comparison_dataset(version, folder)
    if dataset is not None and saved and saved.get("dataset") == dataset:
        return saved
    return None


__all__ = ["INPUTS", "NAMES", "begin_publish", "check", "comparison_dataset", "current_sampling", "current_version", "data_id", "finish_publish",
           "load", "load_comparison", "require", "require_results", "stamp"]
