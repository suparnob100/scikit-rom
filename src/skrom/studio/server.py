"""Local HTTP server for scikit-rom studio (standard library only).

TL;DR
-----
``serve(workspace, port)`` serves the browser front end from ``static/`` and a JSON API:

- ``GET  /api/catalog``                      scikit-fem / scikit-rom menus (+ probed compatibility)
- ``GET  /api/studies``                      studies in the workspace
- ``GET  /api/python``                       Python that runs the jobs, conda environments; ``POST {path}`` picks one
- ``GET  /api/study/<name>``                 study JSON;  ``PUT`` saves it
- ``POST /api/study/<name>/generate``        write the scikit-rom problem folder, return its files
- ``POST /api/study/<name>/run``             start a stage job ``{"stage": ..., "opts": {...}}`` (stage ``install``: pip install ``opts.module``)
- ``GET  /api/job/<id>?since=n``             job log lines, state, result; ``POST /api/job/<id>/stop``
- ``GET  /api/study/<name>/result/<stage>``  last stored stage result
- ``GET  /api/study/<name>/mesh``            drawable mesh
- ``GET  /api/study/<name>/field?...``       nodal values of a FOM / ROM / error / mode field
- ``POST /api/study/<name>/upload?file=..``  put a mesh file into the problem folder
"""

import importlib
import json
import os
import re
import socket
import sys
import threading
import time
import traceback
import webbrowser
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

from . import codegen
from .jobs import JobManager

STATIC = Path(__file__).parent / "static"
_NAME = re.compile(r"^[A-Za-z0-9_]+$")
_TYPES = {".html": "text/html", ".js": "text/javascript", ".css": "text/css", ".svg": "image/svg+xml",
          ".json": "application/json", ".png": "image/png"}



def _finite(o):
    if isinstance(o, float):
        return o if o == o and o not in (float("inf"), float("-inf")) else None
    if isinstance(o, dict):
        return {k: _finite(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_finite(v) for v in o]
    return o


def _dumps(body):
    """JSON for the browser: NaN / Infinity (not valid JSON) are sent as null."""
    try:
        return json.dumps(body, allow_nan=False)
    except ValueError:
        return json.dumps(_finite(body))



def reveal(folder):
    """Open a folder in the operating system's file manager (Explorer, Finder, or xdg-open)."""
    import subprocess
    import sys
    folder = str(Path(folder).resolve())
    if sys.platform.startswith("win"):
        from .winfront import reveal_in_front    # opened by a background process: raise it over the browser
        reveal_in_front(folder)
    elif sys.platform == "darwin":
        subprocess.Popen(["open", folder])
    else:
        subprocess.Popen(["xdg-open", folder])


RESULT_FILES = ("fom", "split", "greedy", "basis", "rom", "hyper", "query", "sweep", "learn", "derived", "compare", "rom_results", "export")
FIELD_INPUTS = {"fom": ("fom",), "mode": ("basis",), "mean": ("basis",), "query": ("query",),
                "rom": ("rom",), "err": ("rom",), "hyper": ("hyper",), "herr": ("hyper",),
                "hdiff": ("rom", "hyper"), "active": ("hyper",)}


def clear_data(folder, what):
    """Clear results, checkpoints, or both. A full reset also clears cached mesh and workbench data."""
    import shutil
    if what not in ("results", "checkpoints", "all"):
        raise ValueError(f"unknown data kind {what!r}")
    folder = Path(folder).resolve()
    paths = []
    if what in ("results", "all"):
        paths.extend(folder / d for d in ("ROM_data", "results", "studio/views"))
        st = folder / "studio"
        for f in list(st.glob("*")) if st.exists() else []:
            stem = f.name.split(".")[0]
            stage_file = f.suffix in (".json", ".pending") and (
                stem in RESULT_FILES or stem.startswith(("hyper_", "export_")) or f.name.endswith(".error.json"))
            if stage_file or (f.suffix in (".npy", ".npz") and f.name != "probes.npz"):
                paths.append(f)
        if what == "all":
            paths.extend(st / name for name in ("record.json", "mesh.json", "mesh_view.json", "probes.npz"))
    if what in ("checkpoints", "all"):
        paths.extend(folder / d for d in ("ckpt", "fos_checkpoints"))

    for p in paths:
        if p.resolve() != p:
            raise ValueError(f"Cannot clear a redirected result path: {p.relative_to(folder)}.")
    gone = []
    for p in paths:
        if p.is_dir():
            shutil.rmtree(p)
        elif p.exists():
            p.unlink()
        else:
            continue
        gone.append(str(p.relative_to(folder)))
    return gone

# study endpoints that change something or run code: POST only. "file" is both: POST saves a hand edit (handled only
# for POST), GET downloads an export or opens the report, which only reads (and the Host / Origin check still applies)
_POST_ONLY = {"generate", "restore", "preview", "terms", "samples", "validate", "reveal", "clear", "run", "upload"}
_STAGES = {}


class _Forbidden(ValueError):
    """A request body that is not declared as JSON."""


def _stages():
    """The stage names of worker.STAGES, read from its source (jobs always run the current worker)."""
    import ast
    f = Path(__file__).with_name("worker.py")
    t = f.stat().st_mtime
    if _STAGES.get("t") != t:
        names = set()
        for node in ast.parse(f.read_text(encoding="utf-8")).body:
            if (isinstance(node, ast.Assign) and any(getattr(x, "id", None) == "STAGES" for x in node.targets)
                    and isinstance(node.value, ast.Dict)):
                names = {k.value for k in node.value.keys if isinstance(k, ast.Constant)}
        _STAGES.update(t=t, names=names)
    return _STAGES["names"]


def _planned_samples(study):
    """The planned parameter points and their sets: the study's params.py run in the jobs' Python, nothing solved."""
    import subprocess
    from . import pyenv
    code = ("import json, sys\nimport numpy as np\n"
            "req = json.loads(sys.stdin.read())\nns = {'__name__': 'params'}\n"
            "exec(compile(req['code'], 'params.py', 'exec'), ns)\n"
            "p, rng, tr, te = ns['parameters'](req['n'])\np = np.asarray(p, float).reshape(len(p), -1)\n"
            "va = ns['split_masks'](p, rng)[1] if 'split_masks' in ns else np.zeros(len(p), bool)\n"
            "sys.stdout.write('\\n' + json.dumps({'params': p.tolist(), 'train': np.asarray(tr, bool).tolist(),"
            " 'val': np.asarray(va, bool).tolist(), 'test': np.asarray(te, bool).tolist()}))\n")
    req = json.dumps({"code": codegen.render_params(study), "n": codegen.n_runs(study)})
    try:
        r = subprocess.run([pyenv.python(), "-c", code], input=req, capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=120, env=pyenv.env({"MPLBACKEND": "Agg"}))
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(f"params.py could not run in {pyenv.python()}: {exc}") from exc
    if r.returncode != 0:
        raise RuntimeError(f"params.py failed in {pyenv.python()}: "
                           + ((r.stderr or r.stdout).strip().splitlines() or ["no output"])[-1])
    return json.loads(r.stdout.strip().splitlines()[-1])


def _same_points(stored, plan):
    """True when stored full-model runs (fom.json) were made at exactly the planned points, in the same sets."""
    import numpy as np
    try:
        p, q = np.asarray(stored["params"], float), np.asarray(plan["params"], float)
        p, q = p.reshape(len(p), -1), q.reshape(len(q), -1)
        if p.shape != q.shape or not np.allclose(p, q, rtol=1e-12, atol=0.0):
            return False
        return all(np.array_equal(np.asarray(stored[a], bool), np.asarray(plan[b], bool))
                   for a, b in (("train_mask", "train"), ("test_mask", "test")))
    except (KeyError, TypeError, ValueError):
        return False


def _rekey_plan(study, folder):
    """The planned points when the stored full-model runs carry another sampling key than ``study`` (a study run
    before the key was computed differently, or after a setting changed): None when there is nothing to compare."""
    from . import lineage
    r = lineage.load("fom", folder)
    cur = codegen.sampling_key(study)
    if (not r or r.get("greedy") or not r.get("sampling_key") or r["sampling_key"] == cur
            or "params" not in r or r.get("rekey_checked") == cur
            or lineage.current_sampling(folder) != cur):     # params.py on disk is what lineage.check compares with
        return None
    try:
        return cur, r, _planned_samples(study)
    except RuntimeError:
        return None


def _rekey_write(folder, cur, seen, plan):
    """Stamp the stored runs with the current sampling key when they were made at the planned points; else remember
    that this key was compared, so the points are not computed again. The runs' data_id does not use the key."""
    from . import lineage
    f = Path(folder) / lineage.OUT / "fom.json"
    r = lineage.load("fom", folder)
    if not r or r.get("data_id") != seen.get("data_id") or r.get("sampling_key") != seen.get("sampling_key"):
        return False                                  # replaced meanwhile
    r = dict(r)
    same = _same_points(r, plan)
    if same:
        r["sampling_key"] = cur
        r.pop("rekey_checked", None)
    else:
        r["rekey_checked"] = cur
    tmp = f.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(r), encoding="utf-8")
    os.replace(tmp, f)
    return same


class RenderError(RuntimeError):
    """render.py could not produce the PyVista scene."""


class StudyBusy(RuntimeError):
    """A job still owns the study folder."""


_PICK_FOLDER = r"""
import runpy, sys, tkinter
from tkinter import filedialog
front = runpy.run_path(sys.argv[2])            # winfront.py: raise the dialog over the browser
root = tkinter.Tk(); root.withdraw(); root.attributes("-topmost", True)
front["raise_own_dialog"]()
print(filedialog.askdirectory(parent=root, initialdir=sys.argv[1], title="Where should the study folder go?", mustexist=False) or "")
"""


def _pick_folder(start):
    """The folder chosen in this machine's own folder dialog ('' when cancelled or when no dialog can open)."""
    import subprocess
    try:
        r = subprocess.run([sys.executable, "-c", _PICK_FOLDER, start, str(Path(__file__).with_name("winfront.py"))],
                           capture_output=True, text=True, timeout=600)
        return str(Path(r.stdout.strip())) if r.stdout.strip() else ""
    except (OSError, subprocess.SubprocessError):
        return ""


class _Renderer:
    """One long-lived ``python -m skrom.studio.render --serve`` in the jobs' Python.

    A fresh render.py spends about 4 s importing pyvista, trame and skrom before it draws for well under a
    second; this process imports them once (started in the background when the studio starts) and renders the
    views one after another. It is restarted when the jobs' Python or the renderer's code changes, after it dies
    or hangs, and every 200 views. Any failure here falls back to a one-shot render.py process."""

    CODE = ("render.py", "viz.py", "lineage.py")

    def __init__(self):
        self.lock = threading.Lock()
        self.proc, self.replies, self.sig, self.n = None, None, None, 0

    def _signature(self):
        from . import pyenv
        here = Path(__file__).parent
        return (pyenv.python(), tuple((here / f).stat().st_mtime_ns for f in self.CODE if (here / f).exists()))

    def _stop(self):
        p, self.proc = self.proc, None
        if p is not None:
            try:
                p.stdin.close()
                p.wait(timeout=5)
            except Exception:
                p.kill()

    def _start(self, timeout=120):
        import queue
        import subprocess
        from . import pyenv
        self._stop()
        self.sig, self.n = self._signature(), 0
        self.proc = p = subprocess.Popen([pyenv.python(), "-W", "ignore", "-m", "skrom.studio.render", "--serve"],
                                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                         text=True, encoding="utf-8", errors="replace", env=pyenv.env(),
                                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        self.replies = q = queue.Queue()
        threading.Thread(target=lambda: [q.put(line) for line in p.stdout] + [q.put("")], daemon=True).start()
        self._reply(timeout)                    # {"ready": true} once the imports are done

    def _reply(self, timeout):
        import queue
        try:
            line = self.replies.get(timeout=timeout)
        except queue.Empty:
            self._stop()
            raise RenderError(f"the renderer did not answer within {timeout} s")
        if not line:
            self._stop()
            raise RenderError("the renderer stopped")
        return json.loads(line)

    def warm(self):
        """Start the process ahead of the first view (in a background thread)."""
        try:
            with self.lock:
                if self.proc is None or self.proc.poll() is not None:
                    self._start()
        except Exception:
            pass                                # the first view starts it again, or falls back

    def render(self, cwd, spec, out, timeout=600):
        with self.lock:
            if self.proc is None or self.proc.poll() is not None or self.n >= 200 or self.sig != self._signature():
                self._start()
            self.proc.stdin.write(json.dumps({"cwd": str(cwd), "spec": str(spec), "out": str(out)}) + "\n")
            self.proc.stdin.flush()
            self.n += 1
            reply = self._reply(timeout)
        if "error" in reply:
            raise RenderError(reply["error"])

    def close(self):
        with self.lock:
            self._stop()

class Studio:
    def __init__(self, workspace: Path):
        self.ws = Path(workspace).resolve()
        self.ws.mkdir(parents=True, exist_ok=True)
        self.jobs = JobManager()
        from . import pyenv
        pyenv.load(self.ws)
        self._catalog = None
        self._compat = None
        self._compat_err = None
        threading.Thread(target=self._load_compat, daemon=True).start()
        self.renderer = _Renderer()

    def warm_renderer(self):
        """Start the PyVista renderer in the background, so the first view does not wait for its imports."""
        if self.gfx_caps().get("pyvista"):
            self.renderer.warm()

    # ------------------------------------------------------------ catalog
    def _load_compat(self):
        import subprocess
        from . import pyenv
        code = ("import json, sys\nfrom skrom.studio.catalog import cached_compat\n"
                "sys.stdout.write('\\n' + json.dumps(cached_compat(sys.argv[1])))\n")
        try:      # in the Python that runs the jobs: its scikit-fem is the one the studies use
            r = subprocess.run([pyenv.python(), "-c", code, str(self.ws / ".studio" / "skfem_compat.json")],
                               capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=600,
                               env=pyenv.env({"MPLBACKEND": "Agg"}))
            if r.returncode != 0:
                raise RuntimeError(f"{pyenv.python()}: " + ((r.stderr or r.stdout).strip().splitlines() or ["failed"])[-1])
            self._compat = json.loads(r.stdout.strip().splitlines()[-1])
        except Exception as exc:
            self._compat_err = str(exc)

    def catalog(self):
        if self._catalog is None:
            from .catalog import catalog
            self._catalog = catalog()
        return dict(self._catalog, compat=self._compat, compat_error=self._compat_err,
                    workspace=str(self.ws))

    def workbench(self):
        """Records of every study for the workbench UI, plus the scikit-fem inventory."""
        from .catalog import workbench_skfem
        recs = {}
        for st in self.studies():
            f = self.folder(st["name"]) / "studio" / "record.json"
            if f.exists():
                rec = json.loads(f.read_text(encoding="utf-8"))
                # the code shown is the folder as it is now, not as it was at the last record run
                from .record import FILES, functions
                folder = self.folder(st["name"])
                from . import lineage
                version = lineage.current_version(folder)
                saved = {s: lineage.load(s, folder) for s in lineage.INPUTS}
                why = lineage.check(version, saved, folder)
                cached = rec.get("stages", {})
                rom = cached.get("rom")
                generated_study = folder / "study.json"
                if rom and "affine_setup" not in rom and generated_study.exists():
                    study = codegen.normalize(json.loads(generated_study.read_text(encoding="utf-8")))
                    rom["affine_setup"] = study["equation"]["type"] in ("linear", "transient", "dynamic", "eigen") and any(
                        term["affine"] for term in codegen.term_status(study)
                    )
                invalid = {s for s in cached if s in saved
                           and (s in why or (cached[s] or {}).get("data_id") != (saved[s] or {}).get("data_id"))}
                if invalid:
                    for s in invalid:
                        cached.pop(s, None)
                    for s, keys in {
                        "fom": ("frames", "shown_params", "shown_test"),
                        "split": ("shown_params", "shown_test"),
                        "basis": ("modes", "modes_range", "svd"),
                        "rom": ("rom_frames", "err_frames", "err_range"),
                        "hyper": ("hyper_frames", "hyper_points"),
                        "query": ("query_frame",),
                    }.items():
                        if s in invalid:
                            for key in keys:
                                rec.pop(key, None)
                    cached["compare"] = lineage.load_comparison(version, folder)

                # Training and evaluation can replace one method without touching the latest
                # evaluated method. Check these cached rows and previews against their own files.
                dropped = False
                for key, load_method in (
                    ("hyper_by", lambda method: lineage.load(f"hyper_{method}", folder)),
                    ("hyper_trained", lambda method: lineage.load_hyper_training(method, folder)),
                ):
                    methods = cached.get(key, {})
                    for method, entry in list(methods.items()):
                        current = load_method(method)
                        if (not current or entry.get("data_id") != current.get("data_id")
                                or "hyper" in lineage.check(version, {**saved, "hyper": current}, folder)):
                            methods.pop(method)
                            if key == "hyper_by":
                                rec.get("hyper_frames_by", {}).pop(method, None)
                            dropped = True
                if dropped:
                    for method in list(rec.get("hyper_points_by", {})):
                        if method not in cached.get("hyper_by", {}) and method not in cached.get("hyper_trained", {}):
                            rec["hyper_points_by"].pop(method)
                if invalid or dropped:
                    rec["stale"] = "Some stored results are out of date. Rerun the affected stages to update the workbench."
                if saved["query"] and "query" not in why and saved["query"].get("field_file"):
                    cached["query"] = saved["query"]
                rec["query_fom_points"] = lineage.query_fom_points(version, folder, saved["query"])
                cached["sampling_timing_by"] = lineage.sampling_timings(cached.get("hyper_trained", {}), folder)
                err = lineage.load("record.error", folder)
                if err:         # the last stage succeeded but its record was not rebuilt: say so
                    rec["stale"] = (f"The workbench record was not updated after the last {err.get('stage', 'stage')} run "
                                    f"({err.get('error', 'unknown error')}); what is shown may be behind the stored results. "
                                    "Run the stage again.")
                # A record built under another fingerprint than the study has now (e.g. a studio update changed how
                # the fingerprint is computed) judged the stored results against the wrong physics: the page rebuilds
                # it once; running the record stage regenerates the problem files first.
                try:
                    expected = "studio-" + codegen.problem_fingerprint(self.load(st["name"]), folder)
                    # a stored, current result the record does not show (it was judged stale when the record was
                    # built, e.g. runs re-stamped since with the current sampling key): rebuild the record too
                    behind = any(saved.get(s) and s not in why and s not in cached for s in ("fom", "basis", "rom"))
                    rec["needs_record"] = rec.get("version") != expected or behind
                except Exception:
                    rec["needs_record"] = False
                rec["files"] = {n: (folder / n).read_text(encoding="utf-8") for n in FILES if (folder / n).exists()}
                rec["functions"] = functions(rec["files"])
                recs["problem_" + st["name"]] = rec
            else:
                from .record import minimal_record
                recs["problem_" + st["name"]] = json.loads(json.dumps(minimal_record(self.load(st["name"])), default=float))
        if not hasattr(self, "_wb_skfem"):
            self._wb_skfem = workbench_skfem(self._compat)
        return {"PROBLEMS": recs, "SKFEM": self._wb_skfem, "GFX": self.gfx_caps(), "WORKSPACE": str(self.ws),
                "FOLDERS": {"problem_" + st["name"]: str(self.folder(st["name"])) for st in self.studies()}}

    def gfx_caps(self):
        """Whether the PyVista renderer (render.py) can run here; the UI falls back to its canvas view if not."""
        import subprocess
        from . import pyenv
        py = pyenv.python()
        if getattr(self, "_gfx_py", None) != py:    # render.py runs in the jobs' Python: check that one
            need = {"pyvista": "pyvista", "trame": "trame", "trame_vtk": "trame-vtk", "trame_vuetify": "trame-vuetify"}
            code = ("import importlib.util, json, sys\n"
                    f"sys.stdout.write(json.dumps([m for m in {list(need)!r} if importlib.util.find_spec(m) is None]))\n")
            try:
                r = subprocess.run([py, "-c", code], capture_output=True, text=True, timeout=60)
                missing = [need[m] for m in json.loads(r.stdout.strip() or "null")]
            except (OSError, ValueError, TypeError, subprocess.SubprocessError):
                missing = list(need.values())
            self._gfx = {"pyvista": not missing, "missing": missing, "python": py,
                         "install": 'pip install "scikit-rom[studio]"' if missing else ""}
            self._gfx_py = py
        return self._gfx

    # ------------------------------------------------------------ studies
    def study_file(self, name):
        return self.ws / f"{name}.study.json"

    # A study's problem folder sits in the workspace unless the user placed it elsewhere when creating it;
    # those places are kept in <workspace>/.studio/locations.json ({name: parent folder}).
    def _locations_file(self):
        return self.ws / ".studio" / "locations.json"

    def locations(self):
        try:
            return json.loads(self._locations_file().read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    def _write_locations(self, locations):
        import tempfile

        target = self._locations_file()
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=target.parent, delete=False) as stream:
            temp = Path(stream.name)
            try:
                json.dump(locations, stream, indent=1)
                stream.close()
                temp.replace(target)
            finally:
                stream.close()
                temp.unlink(missing_ok=True)

    def set_location(self, name, parent):
        """Reserve a location for a new study."""
        value = str(parent or "").strip()
        parent = Path(value).expanduser() if value else self.ws
        if not parent.is_absolute():
            raise ValueError("give a full path for the study location")
        parent = parent.resolve()
        with self.jobs.lock:
            if self.study_file(name).exists():
                raise ValueError(f"the study {name} already exists")
            target = parent / f"problem_{name}"
            if target.exists() and (not target.is_dir() or any(target.iterdir())):
                raise ValueError(f"{target} is occupied. Use Open to register an existing study.")
            parent.mkdir(parents=True, exist_ok=True)
            locations = self.locations()
            if parent == self.ws:
                locations.pop(name, None)
            else:
                locations[name] = str(parent)
            self._write_locations(locations)
            return {"folder": str(target)}

    def open_folder(self, path, replace=False):
        """Register an existing studio problem folder (problem_<name>/study.json)."""
        folder = Path(str(path or "").strip().strip('"')).expanduser()
        if not folder.is_absolute() or not folder.is_dir():
            raise FileNotFoundError(f"{folder} is not a folder")
        folder = folder.resolve()
        name = folder.name.removeprefix("problem_")
        if not folder.name.startswith("problem_") or not _NAME.match(name):
            raise ValueError("pick a studio problem folder: its name is problem_<name> (letters, digits and _)")
        source = folder / "study.json"
        if not source.is_file():
            raise ValueError(f"{folder} has no study.json, so it was not written by the studio")
        with self.jobs.lock:
            if self.study_file(name).exists():
                current = self.folder(name)
                if current.resolve() == folder:
                    return {"name": name, "folder": str(folder)}
                if not replace:
                    return {"conflict": True, "name": name, "current": str(current)}
                if self.jobs.active(current):
                    raise StudyBusy("a stage is still running for the study of that name")
            study = codegen.normalize(json.loads(source.read_text(encoding="utf-8")))
            locations = self.locations()
            if folder.parent == self.ws:
                locations.pop(name, None)
            else:
                locations[name] = str(folder.parent)
            self._write_locations(locations)
            self.save(name, study)
            return {"name": name, "folder": str(folder)}

    # The validation studies (skrom/studio/validation/*.json) double as the examples offered by New study:
    # each one rebuilds a scikit-rom example folder, so it opens as an ordinary, fully editable study.
    _EXAMPLE_GROUPS = {"thermal": "Thermal", "solid": "Solid", "fluid": "Fluid", "transport": "Transport and reaction"}

    def examples(self):
        from .validate import CASES, missing_uploads
        out = []
        for f in sorted(CASES.glob("*.json")):
            spec = json.loads(f.read_text(encoding="utf-8"))
            study = {k: v for k, v in spec.items() if not k.startswith("_")}
            # the stage settings the validation runs with become the study's own, so the example opens as
            # its notebook ran it: number of runs, basis tolerance and centering, hyper-reduction options
            so = spec.get("_stage_opts") or {}
            run, rom = study.setdefault("run", {}), study.setdefault("rom", {})
            if "n_snapshots" in so.get("fom", {}):
                run["n_snapshots"] = so["fom"]["n_snapshots"]
            for src, dst in (("tolerance", "tolerance"), ("centering", "reference"), ("extra_modes", "extra_modes")):
                if src in so.get("basis", {}):
                    rom[dst] = so["basis"][src]
            for k, o in so.items():
                if k.startswith("hyper:"):
                    m = o.get("method") or k.split(":", 1)[1]
                    study.setdefault("hyper", {})[m] = {kk: vv for kk, vv in o.items() if kk != "method"}
            group = self._EXAMPLE_GROUPS.get(study.get("category"), "Other")
            study["category"] = group                    # the Study menu shows it ("Thermal / problem_...")
            eq, el = study.get("equation") or {}, study.get("element") or {}
            unknown =", ".join(el["fields"]) if el.get("fields") else ("vector" if el.get("vector") else "scalar")
            out.append({
                "key": f.stem, "label": study.get("title") or f.stem,
                "group": group,
                "desc": f"{eq.get('type', '')}; {el.get('name', '')} ({unknown}); parameters "
                        + ", ".join(p.get("name", "") for p in study.get("parameters", [])),
                "slow": bool(spec.get("_slow")), "uploads": spec.get("_uploads", []),
                "missing": missing_uploads(f.stem), "study": study,
            })
        return out

    def copy_example_files(self, name, key):
        """Put the mesh files an example reads into the new study's problem folder."""
        from .validate import CASES, upload_path
        import shutil
        f = CASES / f"{key}.json"
        if not _NAME.match(key) or not f.is_file():
            raise ValueError(f"no example called {key!r}")
        folder = self.folder(name)
        folder.mkdir(parents=True, exist_ok=True)
        copied = []
        for u in json.loads(f.read_text(encoding="utf-8")).get("_uploads", []):
            shutil.copy(upload_path(u), folder / Path(u).name)
            copied.append(Path(u).name)
        return {"copied": copied}

    def save_as(self, name, new, parent):
        """Copy a study under a new name and location; the original study and its folder stay untouched.

        The copy takes the study and the files the user put in the problem folder (meshes, hand-edited code).
        The studio's computed results (studio/) are not copied: the copy starts clean."""
        import shutil
        if not _NAME.match(new or ""):
            raise ValueError("study names use letters, digits and _")
        study = self.load(name)
        if study is None:
            raise ValueError(f"no study called {name}")
        out = self.set_location(new, parent)
        src, dst = self.folder(name), self.folder(new)
        if src.is_dir():
            top = {"studio", "study.json"}
            shutil.copytree(src, dst, dirs_exist_ok=True, ignore=lambda d, names: [
                n for n in names if n == "__pycache__" or (Path(d) == src and n in top)])
        self.save(new, study)
        self.generate(new)
        return {"name": new, "folder": out["folder"]}

    def folder(self, name):
        parent = self.locations().get(name)
        return (Path(parent) if parent else self.ws) / f"problem_{name}"

    def studies(self):
        out = []
        for f in sorted(self.ws.glob("*.study.json")):
            name = f.name[: -len(".study.json")]
            from . import lineage
            folder = self.folder(name)
            try:
                study = self.load(name)
                if study and not self.jobs.active(folder):
                    self.rekey(study, folder)
            except (OSError, ValueError):
                pass
            saved = {s: lineage.load(s, folder) for s in lineage.INPUTS}
            why = lineage.check(lineage.current_version(folder), saved, folder)    # as the workbench does
            done = (["mesh"] if (folder / "studio" / "mesh.json").exists() else []) + [
                s for s in ("fom", "basis", "rom", "hyper") if saved[s] is not None and s not in why]
            out.append({"name": name, "modified": f.stat().st_mtime, "done": done})
        return out

    def load(self, name):
        f = self.study_file(name)
        return codegen.normalize(json.loads(f.read_text(encoding="utf-8"))) if f.exists() else None   # older study files get today's defaults

    def save(self, name, study):
        study = codegen.normalize(study)
        study["name"] = name
        with self.jobs.lock:
            self.study_file(name).write_text(json.dumps(study, indent=1), encoding="utf-8")
        return study

    def generate(self, name):
        with self.jobs.lock:
            study = self.load(name)
            if study is None:
                raise FileNotFoundError(name)
            folder = self.folder(name)
            if self.jobs.active(folder):
                raise StudyBusy("a stage is still running for this study")
            importlib.reload(codegen)
            out = codegen.write_problem(study, folder)
        self.rekey(study, folder)
        return out

    def rekey(self, study, folder):
        """Stored runs with another sampling key may still be at the planned points (a key from an older studio):
        stamp them with the current key so they stay in use. Each key is compared once."""
        found = _rekey_plan(study, folder)            # runs params.py in the jobs' Python, so outside the lock
        if found:
            cur, seen, plan = found
            with self.jobs.lock:
                if not self.jobs.active(folder):
                    _rekey_write(folder, cur, seen, plan)

    # ------------------------------------------------------------ PyVista views
    def _field_sources(self, name, spec):
        from . import lineage
        folder = self.folder(name)
        version = lineage.current_version(folder)
        kind = spec.get("kind", "fom")
        if spec.get("source") == "query":
            stages = ("query",)
        elif kind == "side":
            panels = spec.get("panels") or (["fom", "rom", "err"] + (["hyper", "herr"] if spec.get("hyper") else []))
            stages = tuple(dict.fromkeys(s for p in panels for s in FIELD_INPUTS.get(p, ())))
        else:
            stages = FIELD_INPUTS.get(kind, ())
        saved = {s: lineage.load(s, folder) for s in lineage.INPUTS}
        if spec.get("source") == "query" and kind == "side":
            q_res = lineage.load("query", folder)
            sample = int(spec.get("sample", 0))
            rows = (q_res.get("rows") if q_res and q_res.get("field_file") else None) or [q_res]
            row = (rows[sample] if 0 <= sample < len(rows) else (rows[0] if rows else {})) or {}
            mu = row.get("mu", [])
            fom_path = lineage.query_fom_path(mu, version, folder)
            if not fom_path or not fom_path.is_file():
                raise ValueError(f"Full-model reference has not been solved or saved for query at mu = {mu} yet.")
        method = spec.get("method")
        if method and "hyper" in stages:
            if method not in lineage.HYPER_METHODS:
                raise ValueError(f"Unknown hyper-reduction method {method!r}.")
            latest = saved["hyper"]
            trained = lineage.load_hyper_training(method, folder) if kind == "active" else None
            saved["hyper"] = trained or lineage.load(f"hyper_{method}", folder)
            if saved["hyper"] is None and (latest or {}).get("method") == method:
                saved["hyper"] = latest
        lineage.require_results(stages, version, folder, saved=saved)
        if "hyper" in stages and kind != "active" and not lineage.hyper_solution_path(folder, method).exists():
            model = method or saved["hyper"]["method"]
            raise ValueError(f"Evaluate {model.upper()} ROM in Results to save its solution fields.")
        return [version, *((s, saved[s]["data_id"]) for s in stages)]

    def _view_path(self, name, key, suffix):
        import hashlib
        try:
            sources = self._field_sources(name, json.loads(key))
        except ValueError as exc:
            raise RenderError(str(exc)) from exc
        signature = json.dumps([key, sources])
        h = hashlib.sha1(signature.encode()).hexdigest()[:16]
        return self.folder(name) / "studio" / "views" / (h + suffix)

    def view(self, name, key):
        import subprocess
        d = self.folder(name)
        out = self._view_path(name, key, ".html")
        out.parent.mkdir(parents=True, exist_ok=True)
        if not out.exists():
            spec = out.with_suffix(".json")
            spec.write_text(key, encoding="utf-8")
            try:                                        # the warm renderer: well under a second per view
                self.renderer.render(d, spec, out)
                if out.exists():
                    return out.read_bytes()
            except (RenderError, OSError, ValueError):
                pass                                    # a fresh process gives the definitive answer (and message)
            from . import pyenv
            r = subprocess.run([pyenv.python(), "-W", "ignore", "-m", "skrom.studio.render", str(spec), str(out)], cwd=str(d),
                               capture_output=True, text=True, encoding="utf-8", errors="replace", env=pyenv.env())
            if r.returncode != 0 or not out.exists():
                msg = (r.stderr or r.stdout or "render failed").strip().splitlines()[-1]
                raise RenderError(msg)
        return out.read_bytes()

    def view_png(self, name, key):
        """Off-screen PyVista screenshot of a view (render.py with png=True), for Export image."""
        import json as _json
        v = _json.loads(key or "{}")
        v["png"] = True
        k2 = _json.dumps(v, sort_keys=True)
        self.view(name, k2)
        png = self._view_path(name, k2, ".png")
        if not png.exists():
            raise RenderError("no screenshot was written")
        return png.read_bytes()

    # ------------------------------------------------------------ fields
    @lru_cache(maxsize=8)
    def _probes(self, name, mtime):
        import scipy.sparse as sp
        return sp.load_npz(self.folder(name) / "studio" / "probes.npz")

    def probes(self, name):
        f = self.folder(name) / "studio" / "probes.npz"
        return self._probes(name, f.stat().st_mtime)

    def field(self, name, q):
        d = self.folder(name)
        kind = q.get("kind", "fom")
        i = int(q.get("sample", 0))
        t = q.get("time")
        from . import lineage

        self._field_sources(name, q)
        if kind == "active":                 # vertices of the hyper-reduction's active elements
            method = q.get("method")
            hy = (lineage.load_hyper_training(method, d) or lineage.load(f"hyper_{method}", d)
                  if method else None) or lineage.load("hyper", d)
            mesh = json.loads((d / "studio" / "mesh_view.json").read_text(encoding="utf-8"))
            vals = np.zeros(len(mesh["points"]))
            cells = np.asarray(mesh["cells"])
            act = np.asarray(hy["active_elements"], int)
            vals[np.unique(cells[act])] = 1.0
            weights = None              # per active element (summed over its quadrature points), for 1D stem plots
            model = d / "studio" / f"hyper_{hy['method']}_model.npz"
            if model.is_file():
                with np.load(model, allow_pickle=False) as saved:
                    w = np.asarray(saved["weights"], float) if "weights" in saved.files else None
                if w is not None and w.shape[0] == len(cells):
                    weights = w.reshape(len(cells), -1).sum(axis=1)[act].tolist()
            return {"value": vals.tolist(), "min": 0.0, "max": 1.0, "ncomp": 1, "n_time": 1, "time_index": 0,
                    "n_active": int(act.size), "method": hy["method"], "elements": act.tolist(), "weights": weights}
        if kind == "query":
            u = np.load(lineage.query_solution_path(d, lineage.load("query", d), i if "sample" in q else None))
        elif q.get("source") == "query" and kind in ("fom", "err", "herr"):
            q_res = lineage.load("query", d)
            rows = (q_res.get("rows") if q_res and q_res.get("field_file") else None) or [q_res]
            row = (rows[i] if 0 <= i < len(rows) else (rows[0] if rows else {})) or {}
            mu = row.get("mu", [])
            version = lineage.current_version(d)
            fom_path = lineage.query_fom_path(mu, version, d)
            if not fom_path or not fom_path.is_file():
                raise ValueError("No saved full-model reference for this query row.")
            with np.load(fom_path, allow_pickle=False) as saved:
                u_fom = np.asarray(saved["field"], float)
            if kind == "fom":
                u = u_fom
            else:
                u_rom = np.asarray(np.load(lineage.query_solution_path(d, q_res, i if "sample" in q else None)), float)
                if u_fom.shape != u_rom.shape and u_rom.ndim == 2 and u_rom.T.shape == u_fom.shape:
                    u_rom = u_rom.T
                u = np.abs(u_fom - u_rom)
        elif kind == "mode":
            V = np.load(d / "studio" / "V_sel.npy", mmap_mode="r")
            u = np.asarray(V[:, i])
        elif kind == "mean":
            u = np.load(d / "studio" / "train_ref.npy")
        else:
            fos = np.load(d / "ROM_data" / "fos_solutions.npy", mmap_mode="r", allow_pickle=True)
            if kind == "fom":
                u = np.asarray(fos[i])
            else:
                sf = d / "studio" / "split.json"
                masks = json.loads((sf if sf.exists() else d / "studio" / "fom.json").read_text(encoding="utf-8"))
                test_ids = np.where(np.asarray(masks["test_mask"], bool))[0]
                def red(fname):
                    return np.asarray(np.load(d / "studio" / fname, mmap_mode="r")[i])
                if kind in ("hyper", "herr", "hdiff"):
                    from .lineage import hyper_solution_path
                    hyp = np.asarray(np.load(hyper_solution_path(d, q.get("method")), mmap_mode="r")[i])
                if kind == "fomtest":            # the full model of test run i (fom takes the run's global index)
                    u = np.asarray(fos[test_ids[i]])
                elif kind == "rom":
                    u = red("rom_solutions.npy")
                elif kind == "err":
                    u = np.abs(np.asarray(fos[test_ids[i]]) - red("rom_solutions.npy"))
                elif kind == "hyper":
                    u = hyp
                elif kind == "herr":
                    u = np.abs(np.asarray(fos[test_ids[i]]) - hyp)
                elif kind == "hdiff":
                    u = np.abs(red("rom_solutions.npy") - hyp)
                else:
                    return {"error": f"unknown field kind {kind!r}"}
        if u.ndim == 2 and q.get("frames"):     # several time steps in one reply (the 1D comparison playback)
            nt = u.shape[0]
            ids = np.unique(np.round(np.linspace(0, nt - 1, max(2, min(int(q["frames"]), nt)))).astype(int))
            P = self.probes(name)
            if P.shape[1] != u.shape[1]:
                return {"error": f"vector has {u.shape[1]} entries, basis has {P.shape[1]} dofs"}
            F = np.asarray(P @ np.asarray(u[ids], float).T).T
            if q.get("npts") and F.shape[1] != int(q["npts"]):
                return {"error": "time playback is available for scalar fields only"}
            return {"frames": F.tolist(), "time_indices": ids.tolist(), "n_time": nt,
                    "min": float(F.min()), "max": float(F.max())}
        if u.ndim == 2:
            nt = u.shape[0]
            ti = nt - 1 if t in (None, "", "last") else max(0, min(nt - 1, int(t)))
            u = u[ti]
        else:
            nt, ti = 1, 0
        P = self.probes(name)
        u = np.asarray(u, float).ravel()
        if u.size != P.shape[1]:
            return {"error": f"vector has {u.size} entries, basis has {P.shape[1]} dofs"}
        vals = P @ u
        out = {"n_time": nt, "time_index": ti}
        npts = int(q["npts"]) if q.get("npts") else None
        if npts and vals.size != npts and vals.size % npts == 0:
            comps = vals.reshape(-1, npts)
            from .viz import scalar_of, study_fields
            fields, group = study_fields(d)      # named unknowns (ux, uy, p): one field or the speed, never a norm of all
            value, out["label"] = scalar_of(comps, q.get("comp", "mag"), fields if len(fields) == comps.shape[0] else (), group)
            out["value"] = value.tolist()
            out["ncomp"] = comps.shape[0]
        else:
            out["value"] = vals.tolist()
            out["ncomp"] = 1
        v = np.asarray(out["value"])
        out["min"], out["max"] = float(v.min()), float(v.max())
        return out


def _code_files():
    """The skrom source files this server process runs (the jobs run in fresh processes and always use the current code)."""
    out = {}
    for m in list(sys.modules.values()):
        f = getattr(m, "__file__", None)
        if f and getattr(m, "__name__", "").startswith("skrom") and f.endswith(".py"):
            out[f] = os.path.getmtime(f) if os.path.exists(f) else None
    return out


_STARTED = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "files": {}}


def code_state():
    """Which of the server's own source files changed on disk since it started: then it needs a restart."""
    changed = sorted(Path(f).name for f, t in _STARTED["files"].items()
                     if (os.path.getmtime(f) if os.path.exists(f) else None) != t)
    page = max((f.stat().st_mtime for f in STATIC.iterdir() if f.is_file()), default=0.0)
    return {"started": _STARTED["time"], "changed": changed, "restartable": True, "page": page}


_UPDATE = {}                 # the last update.check() answer, with the time it was made
UPDATE_EVERY = 6 * 3600      # seconds between checks for a newer scikit-rom


def _restart(httpd):
    """Stop serving; serve() then frees the port and starts the studio again with the same command line."""
    time.sleep(0.3)                                   # let the reply to /api/restart go out
    httpd.restart = True
    httpd.shutdown()


def _handler(studio: Studio):
    class H(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _send(self, code, body, ctype="application/json"):
            data = body if isinstance(body, bytes) else _dumps(body).encode("utf-8")
            if (ctype.startswith("text/") or ctype == "application/json") and "charset" not in ctype:
                ctype += "; charset=utf-8"                # every studio file and page is UTF-8 (e.g. the minus in captions)
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def _body(self):
            n = int(self.headers.get("Content-Length") or 0)
            return self.rfile.read(n) if n else b""

        def _json(self):
            """A JSON request body. application/json is required: a page of another site cannot send that type
            without a CORS preflight, which this server never grants."""
            ctype = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
            if ctype != "application/json":
                raise _Forbidden("send the request body as Content-Type: application/json")
            return json.loads(self._body() or b"{}")

        def _foreign(self):
            """Why a request does not come from the studio's own page (None when it does): the Host must be this
            server (DNS rebinding), and a browser's Origin, when sent, this same origin (pages of other sites)."""
            port = self.server.server_address[1]
            host = (self.headers.get("Host") or "").lower()
            if host not in (f"127.0.0.1:{port}", f"localhost:{port}"):
                return f"unexpected Host {host!r}"
            origin = self.headers.get("Origin")
            if origin is not None and origin.lower() != f"http://{host}":
                return f"requests from {origin!r} are not accepted"
            return None

        def _route(self, method):
            u = urlparse(self.path)
            parts = [p for p in u.path.split("/") if p]
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            why = self._foreign()
            if why:
                return self._send(403, {"error": f"Forbidden: {why}"})
            a = parts[1:] if parts[:1] == ["api"] else []
            changes = (a[:1] == ["restart"] or (a[:1] == ["python"] and method != "GET")
                       or (a[:1] == ["job"] and a[2:3] == ["stop"])
                       or (a[:1] == ["study"] and len(a) > 2 and a[2] in _POST_ONLY))
            if changes and method != "POST":        # any page can make a browser send a GET (an <img>, a link)
                return self._send(405, {"error": "use POST"})
            try:
                if method == "GET" and (not parts or parts[0] in ("index.html",)):
                    return self._send(200, (STATIC / "index.html").read_bytes(), "text/html")
                if method == "GET" and parts[0] == "static":
                    f = (STATIC / "/".join(parts[1:])).resolve()
                    if STATIC.resolve() not in f.parents or not f.exists():
                        return self._send(404, {"error": "not found"})
                    return self._send(200, f.read_bytes(), _TYPES.get(f.suffix, "application/octet-stream"))
                if parts[0] != "api":
                    return self._send(404, {"error": "not found"})
                api = parts[1:]
                if api == ["catalog"]:
                    return self._send(200, studio.catalog())
                if api == ["workbench"]:
                    return self._send(200, studio.workbench())
                if api == ["version"]:         # the page compares this with the code on disk: restart when changed
                    return self._send(200, code_state())
                if api == ["update"]:          # a newer scikit-rom on GitHub: GET checks (cached), POST installs it
                    from . import update
                    if method == "POST":
                        with studio.jobs.lock:
                            if studio.jobs.active():
                                return self._send(409, {"error": "a stage is still running; wait for it or stop it first"})
                        try:
                            res = update.apply(log=lambda m: print("scikit-rom update: " + m))
                        except Exception as exc:
                            return self._send(400, {"error": str(exc)})
                        _UPDATE.clear()
                        return self._send(200, res)
                    if q.get("refresh") == "1" or time.time() - _UPDATE.get("at", 0) > UPDATE_EVERY:
                        try:
                            _UPDATE.update(update.check(), at=time.time(), error="")
                        except Exception as exc:               # offline, GitHub unreachable: say so, check again later
                            _UPDATE.clear()
                            _UPDATE.update(available=False, error=str(exc), at=time.time())
                    return self._send(200, {k: v for k, v in _UPDATE.items() if k != "at"})
                if api == ["restart"] and method == "POST":
                    with studio.jobs.lock:
                        busy = studio.jobs.active()
                    if busy:
                        return self._send(409, {"error": "a stage is still running; wait for it or stop it first"})
                    threading.Thread(target=_restart, args=(studio.httpd,), daemon=True).start()
                    return self._send(200, {"restarting": True})
                if api == ["studies"]:
                    return self._send(200, studio.studies())
                if api == ["examples"]:                          # the example studies New study offers
                    return self._send(200, studio.examples())
                if api == ["open_folder"] and method == "POST":   # register a problem folder from anywhere
                    req = self._json()
                    try:
                        return self._send(200, studio.open_folder(req.get("path", ""), bool(req.get("replace"))))
                    except (ValueError, OSError) as exc:
                        return self._send(400, {"error": str(exc)})
                if api == ["pick_folder"] and method == "POST":   # the native folder dialog of this machine
                    return self._send(200, {"path": _pick_folder(self._json().get("start") or str(studio.ws)),
                                            "workspace": str(studio.ws)})
                if api == ["python"]:          # which Python runs the jobs; POST {"path": ...} picks another
                    from . import pyenv
                    if method == "POST":
                        try:
                            return self._send(200, pyenv.choose(self._json().get("path", "")))
                        except ValueError as exc:
                            return self._send(400, {"error": str(exc)})
                    return self._send(200, pyenv.state())
                if api == ["jobs"]:            # jobs still running: the page reattaches to them (progress, Stop)
                    with studio.jobs.lock:
                        live = [j for j in studio.jobs.jobs.values() if j.state in ("running", "queued", "stopping")]
                    return self._send(200, [{"id": j.id, "stage": j.stage, "study": j.folder.name.removeprefix("problem_"),
                                             "state": j.state, "method": j.opts.get("method", "ecsw")
                                              if j.stage in ("hyper", "evaluate_hyper") else None} for j in live])
                if api[0] == "job":
                    job = studio.jobs.get(api[1])
                    if job is None:
                        return self._send(404, {"error": "no such job"})
                    if len(api) > 2 and api[2] == "stop":
                        job.stop()
                    return self._send(200, job.status(int(q.get("since", 0))))
                if api[0] == "study":
                    name = api[1]
                    if not _NAME.match(name):
                        return self._send(400, {"error": "study names use letters, digits and _"})
                    rest = api[2:]
                    if not rest and method == "GET":
                        s = studio.load(name)
                        return self._send(200 if s else 404, s or {"error": "no such study"})
                    if not rest and method == "PUT":
                        return self._send(200, studio.save(name, self._json()))
                    if rest == ["generate"]:
                        return self._send(200, studio.generate(name))
                    if rest == ["example_files"] and method == "POST":   # mesh files a new study from an example reads
                        try:
                            return self._send(200, studio.copy_example_files(name, self._json().get("example", "")))
                        except (ValueError, OSError) as exc:
                            return self._send(400, {"error": str(exc)})
                    if rest == ["save_as"] and method == "POST":   # copy the study under a new name and location
                        try:
                            j = self._json()
                            return self._send(200, studio.save_as(name, j.get("name", ""), j.get("parent", "")))
                        except (ValueError, OSError) as exc:
                            return self._send(400, {"error": str(exc)})
                    if rest == ["location"] and method == "POST":  # where a new study's problem folder goes
                        try:
                            return self._send(200, studio.set_location(name, self._json().get("parent", "")))
                        except (ValueError, OSError) as exc:
                            return self._send(400, {"error": str(exc)})
                    if rest in (["file"], ["restore"]) and method == "POST":   # save a hand edit / restore generated text
                        req = self._json()
                        study, folder = studio.load(name), studio.folder(name)
                        if study is None:
                            return self._send(404, {"error": "no such study"})
                        with studio.jobs.lock:
                            if studio.jobs.active(folder):
                                raise StudyBusy("a stage is still running for this study; stop it first")
                            importlib.reload(codegen)
                            try:
                                out = (codegen.save_file(study, folder, req.get("name", ""), req.get("text", "")) if rest == ["file"]
                                       else codegen.write_problem(study, folder, restore=(req.get("name", ""),)))
                            except ValueError as exc:
                                return self._send(400, {"error": str(exc)})
                        return self._send(200, {"edited": out["edited"]})
                    if rest == ["preview"]:
                        study = codegen.normalize(self._json())
                        study["name"] = name
                        return self._send(200, codegen.render(study))
                    if rest == ["terms"]:           # per weak-form term: affine (assembled + projected once) or not, and why
                        study = codegen.normalize(self._json() or studio.load(name) or {})
                        return self._send(200, {"terms": codegen.term_status(study)})
                    if rest == ["samples"]:         # the planned parameter points and their sets: params.py run, nothing solved
                        study = codegen.normalize(self._json() or studio.load(name) or {})
                        try:
                            return self._send(200, _planned_samples(study))
                        except RuntimeError as exc:
                            return self._send(400, {"error": str(exc)})
                    if rest == ["validate"]:
                        from .checks import validate_study
                        st = studio.load(name)
                        return self._send(200, {"messages": validate_study(st, studio.folder(name)) if st else []})
                    if rest == ["reveal"]:          # open the study's problem folder in the file manager of this machine
                        folder = studio.folder(name)
                        if not (folder / "problem_def.py").exists():
                            studio.generate(name)
                        sub = self._json().get("sub")
                        if sub in ("results",):         # a known subfolder only (Results: report, figures, metrics)
                            folder = folder / sub
                            folder.mkdir(exist_ok=True)
                        reveal(folder)
                        return self._send(200, {"folder": str(folder)})
                    if rest == ["clear"]:
                        req = self._json()
                        folder = studio.folder(name)
                        with studio.jobs.lock:
                            if studio.jobs.active(folder):
                                raise StudyBusy("a stage is still running for this study; stop it first")
                            if folder.resolve() != folder:
                                raise ValueError("Cannot clear results for a redirected study folder.")
                            removed = clear_data(folder, req.get("what", "results"))
                        return self._send(200, {"removed": removed})
                    if rest == ["run"]:
                        req = self._json()
                        stage = req.get("stage")
                        if stage != "install" and stage not in _stages():     # the stage name becomes file names
                            return self._send(400, {"error": f"unknown stage {stage!r}"})
                        with studio.jobs.lock:
                            if stage in ("mesh", "fom", "check", "greedy"):       # greedy runs the full model too
                                from .checks import validate_study
                                errs = [m for m in validate_study(studio.load(name) or {}, studio.folder(name)) if m["level"] == "error"]
                                if errs:
                                    return self._send(400, {"error": "The study has problems: " + " ".join(m["message"] for m in errs[:4])})
                            folder = studio.folder(name)
                            if req.get("stage") == "install":   # pip install a missing module into the jobs' Python
                                from . import pyenv
                                try:
                                    cmd = pyenv.pip_command((req.get("opts") or {}).get("module", ""))
                                except ValueError as exc:
                                    return self._send(400, {"error": str(exc)})
                                folder.mkdir(parents=True, exist_ok=True)
                                return self._send(200, {"job": studio.jobs.submit(folder, "install", {}, cmd).id})
                            # regenerate before every run: hand edits made in another editor get their fingerprint
                            studio.generate(name)
                            job = studio.jobs.submit(folder, req["stage"], req.get("opts", {}))
                            return self._send(200, {"job": job.id})
                    if rest[0] == "result":
                        from . import lineage
                        stage, folder = rest[1], studio.folder(name)
                        data = lineage.load(stage, folder)
                        if data is not None and (stage in lineage.INPUTS or stage.startswith("hyper_")):
                            saved = {s: lineage.load(s, folder) for s in lineage.INPUTS}
                            base = "hyper" if stage.startswith("hyper_") else stage
                            saved[base] = data
                            why = lineage.check(lineage.current_version(folder), saved, folder)
                            if base in why:
                                return self._send(409, {"error": why[base]})
                        return self._send(200, data)
                    if rest == ["mesh"]:
                        f = studio.folder(name) / "studio" / "mesh_view.json"
                        return self._send(200, f.read_bytes() if f.exists() else b"null")
                    if rest == ["field"]:
                        try:
                            return self._send(200, studio.field(name, q))
                        except ValueError as exc:
                            return self._send(409, {"error": str(exc)})
                    if rest == ["viewmeta"]:        # title / scalar bar of a rendered view
                        try:
                            f = studio._view_path(name, q.get("v", "{}"), ".meta.json")
                        except RenderError as exc:
                            return self._send(409, {"error": str(exc)})
                        return self._send(200, json.loads(f.read_text(encoding="utf-8")) if f.exists() else {})
                    if rest == ["viewpng"]:         # PNG screenshot of the same PyVista view (Export image)
                        try:
                            return self._send(200, studio.view_png(name, q.get("v", "{}")), "image/png")
                        except RenderError as exc:
                            return self._send(502, {"error": f"PyVista screenshot failed: {exc}"})
                    if rest == ["view"]:            # PyVista scene (render.py), cached per view key
                        try:
                            return self._send(200, studio.view(name, q.get("v", "{}")), "text/html")
                        except RenderError as exc:      # the UI falls back to its canvas view and shows why
                            return self._send(502, {"error": f"PyVista render failed: {exc}"})
                    if rest == ["file"]:            # download a file of the problem folder (exports, notebook, code)
                        d = studio.folder(name).resolve()
                        f = (d / q.get("path", "")).resolve()
                        if d not in f.parents or not f.is_file():
                            return self._send(404, {"error": "no such file"})
                        parts = f.relative_to(d).parts
                        if len(parts) > 1 and parts[0] == "results":
                            from . import lineage
                            asset = parts[1]
                            stage = ("export_report" if asset.startswith(("report.", "metrics.")) or asset == "report_figures"
                                     else "export_vtk" if asset in ("vtk", "vtk_fields.zip")
                                     else "export_hdf5" if asset.endswith(".h5")
                                     else "export_paraview" if asset in ("paraview_runs", "paraview_runs.zip") else None)
                            if stage:
                                try:
                                    lineage.require_results((stage,), lineage.current_version(d), d)
                                except ValueError as exc:
                                    return self._send(409, {"error": str(exc)})
                        self.send_response(200)
                        if q.get("view"):           # open in the browser (the report page, its PDF, figures)
                            import mimetypes
                            self.send_header("Content-Type", mimetypes.guess_type(f.name)[0] or "application/octet-stream")
                        else:
                            self.send_header("Content-Type", "application/octet-stream")
                            self.send_header("Content-Disposition", f'attachment; filename="{f.name}"')
                        data = f.read_bytes()
                        self.send_header("Content-Length", str(len(data)))
                        self.end_headers()
                        self.wfile.write(data)
                        return
                    if rest == ["upload"]:
                        fn = Path(q["file"]).name
                        d = studio.folder(name)
                        content = self._body()
                        with studio.jobs.lock:
                            if studio.jobs.active(d):
                                raise StudyBusy("a stage is still running for this study; stop it first")
                            d.mkdir(parents=True, exist_ok=True)
                            (d / fn).write_bytes(content)
                        return self._send(200, {"saved": fn})
                return self._send(404, {"error": "unknown endpoint"})
            except StudyBusy as exc:
                return self._send(409, {"error": str(exc)})
            except _Forbidden as exc:
                return self._send(415, {"error": str(exc)})
            except Exception as exc:
                return self._send(500, {"error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()})

        def do_GET(self):
            self._route("GET")

        def do_POST(self):
            self._route("POST")

        def do_PUT(self):
            self._route("PUT")

    return H


class _StudioServer(ThreadingHTTPServer):
    """One studio per port. On Windows SO_REUSEADDR lets a second server bind a port that is already
    listening, and requests are then split between the two (an old studio answering half of them), so
    the address is taken exclusively there."""
    allow_reuse_address = os.name != "nt"
    # pending connections the OS keeps while every thread is busy. The default (5) overflows while parallel full-model
    # workers load the CPU and the page polls its jobs: the OS then refuses connections ("Failed to fetch")
    request_queue_size = 128

    def server_bind(self):
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


PORT_TRIES = 50     # ports tried from the requested one up when it is taken


def _bind(studio, port):
    """The server on ``port``, or on the next free port above it when another program (or another studio) holds
    it. Port 0 lets the OS pick any free port."""
    last = None
    for p in range(port, port + PORT_TRIES) if port else [0]:
        try:
            return _StudioServer(("127.0.0.1", p), _handler(studio))
        except OSError as exc:
            last = exc
    raise SystemExit(f"scikit-rom studio: ports {port} to {port + PORT_TRIES - 1} are all in use "
                     f"({last.strerror or last}). Start it with --port <another port>, or --port 0 for any free port.")


def _with_port(argv, port):
    """``argv`` with its --port set to ``port``: a restarted studio comes back on the port the page is open at."""
    out, skip = [], False
    for a in argv:
        if skip:
            skip = False
        elif a == "--port":
            skip = True
        elif not a.startswith("--port="):
            out.append(a)
    return out + ["--port", str(port)]


def serve(workspace=".", port=8765, open_browser=True):
    studio = Studio(Path(workspace))
    httpd = _bind(studio, port)
    if port and httpd.server_address[1] != port:
        print(f"scikit-rom studio: port {port} is in use by another program; using port {httpd.server_address[1]}")
    port = httpd.server_address[1]
    studio.httpd = httpd
    for mod in ("checks", "pyenv"):                   # loaded on demand otherwise; load now, so their changes count too
        try:
            importlib.import_module("skrom.studio." + mod)
        except Exception:
            pass
    _STARTED["files"] = _code_files()
    threading.Thread(target=studio.warm_renderer, daemon=True).start()
    url = f"http://127.0.0.1:{port}/"
    print(f"scikit-rom studio: {url}  (workspace {studio.ws})")
    if open_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        studio.renderer.close()
    if getattr(httpd, "restart", False):             # Restart studio: the new server runs in this console; wait for it
        import subprocess
        argv = _with_port(list(getattr(sys, "orig_argv", None) or [sys.executable, "-m", "skrom.studio"] + sys.argv[1:]), port)
        if "--no-browser" not in argv:
            argv.append("--no-browser")               # the page that asked reloads itself
        print("scikit-rom studio: restarting with the current code")
        try:
            raise SystemExit(subprocess.call(argv))
        except KeyboardInterrupt:
            pass
