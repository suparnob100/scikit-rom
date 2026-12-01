"""Which Python runs the studio's jobs, and installing a missing module into it.

TL;DR
-----
The server itself keeps running in the Python that started it. Every stage job
(``skrom.studio.worker``) runs in :func:`python`, which is that same Python unless another
one was chosen in the UI (a conda environment from ``~/.conda/environments.txt``). The
choice is kept in ``<workspace>/.studio_python``. Jobs get this checkout's ``src`` on
``PYTHONPATH``, so the chosen environment needs scikit-rom's dependencies, not an install
of scikit-rom itself.
"""

import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

SRC = Path(__file__).resolve().parents[2]          # .../src, the scikit-rom this studio belongs to
# modules the worker imports; a chosen environment is checked against these (sklearn: ECSW / ECM training)
NEEDED = ["numpy", "scipy", "skfem", "matplotlib", "pyamg", "meshio", "h5py", "threadpoolctl", "sklearn", "sympy"]
# scikit-rom itself (this checkout's src): a module it needs at import (pyDOE, ...) is reported by its own name
SKROM = ["skrom.problem_classes.masterclass", "skrom.rom", "skrom.workflow"]
TTL = 60.0                                          # seconds; packages can be installed outside the studio
# import name -> pip package, where they differ
PIP_NAMES = {"skfem": "scikit-fem", "sklearn": "scikit-learn", "yaml": "pyyaml", "cv2": "opencv-python", "pydoe": "pyDOE",
             "PIL": "pillow", "trame_vtk": "trame-vtk", "trame_vuetify": "trame-vuetify",
             "trame_pyvista": "trame-pyvista", "skimage": "scikit-image", "dateutil": "python-dateutil"}
_MODULE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*$")

_chosen = None
_ws = None
_missing = {}


def _same(a, b):
    return os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))


def load(workspace):
    """Read the saved choice for this workspace (ignored if that python.exe is gone)."""
    global _chosen, _ws
    _ws = Path(workspace)
    f = _ws / ".studio_python"
    p = f.read_text(encoding="utf-8").strip() if f.exists() else ""
    _chosen = p if p and Path(p).is_file() and not _same(p, sys.executable) else None


def python():
    return _chosen or sys.executable


def env(extra=None):
    """Environment for a job: this checkout's src first on PYTHONPATH."""
    e = dict(os.environ, **(extra or {}))
    e["PYTHONPATH"] = os.pathsep.join([str(SRC)] + [p for p in e.get("PYTHONPATH", "").split(os.pathsep) if p])
    return e


def _name(path):
    p = Path(path).resolve().parent
    if p.name.lower() == "scripts":                 # venv: <env>/Scripts/python.exe
        p = p.parent
    return p.name if p.parent.name.lower() == "envs" else (p.name + " (base)" if (p / "conda-meta").exists() else p.name)


def environments():
    """The server's Python plus every conda environment that has a python.exe."""
    out, seen = [], []

    def add(p):
        if p and Path(p).is_file() and not any(_same(p, s) for s in seen):
            seen.append(p)
            out.append({"name": _name(p), "path": str(p)})
    add(sys.executable)
    lst = Path.home() / ".conda" / "environments.txt"
    if lst.exists():
        for line in lst.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if line:
                add(str(Path(line) / ("python.exe" if os.name == "nt" else "bin/python")))
    return out


_broken = {}
_checked = {}                                       # path -> time.monotonic() of its last probe


def missing(path=None, refresh=False):
    """Modules of NEEDED that ``path`` cannot import (cached per path for TTL seconds).

    Each module is really imported in that Python, and so is scikit-rom (SKROM) as the jobs import it: a package
    that is installed but fails to load (a DLL error, a binary built for another NumPy) counts as missing, and its
    error is kept in ``broken(path)``. Finding the files (``find_spec``) is not enough to call an environment ready.
    """
    path = path or python()
    if refresh or path not in _missing or time.monotonic() - _checked.get(path, 0.0) > TTL:
        code = ("import importlib, json, sys\n"
                "bad = {}\n"
                "for m in %r:\n"
                "    try:\n"
                "        importlib.import_module(m)\n"
                "    except BaseException as e:\n"
                "        bad[m] = (type(e).__name__ + ': ' + str(e)).strip()[:300]\n"
                "for m in %r:\n"
                "    try:\n"
                "        importlib.import_module(m)\n"
                "    except BaseException as e:\n"
                "        name = getattr(e, 'name', None) or ''\n"
                "        key = name.split('.')[0] if isinstance(e, ImportError) and name and not name.startswith('skrom') else m\n"
                "        bad.setdefault(key, (type(e).__name__ + ': ' + str(e)).strip()[:300])\n"
                "        break\n"
                "sys.stdout.write('\\n' + json.dumps(bad))\n") % (NEEDED, SKROM)
        _checked[path] = time.monotonic()
        try:
            r = subprocess.run([path, "-c", code], capture_output=True, text=True, timeout=180,
                               cwd=tempfile.gettempdir(), env=env({"MPLBACKEND": "Agg"}))
            out = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else ""
            bad = json.loads(out) if (r.returncode == 0 and out.startswith("{")) else None
            if bad is None:
                _missing[path], _broken[path] = ["(python did not start)"], {"python": (r.stderr or "")[-300:]}
            else:
                _missing[path] = sorted(bad)
                _broken[path] = {m: e for m, e in bad.items() if not e.startswith(("ModuleNotFoundError", "ImportError: No module"))}
        except (OSError, subprocess.TimeoutExpired) as exc:
            _missing[path], _broken[path] = [f"(python did not start: {exc})"], {}
    return _missing[path]


def broken(path=None):
    """{module: error} for modules that are installed in ``path`` but fail to import."""
    path = path or python()
    missing(path)
    return dict(_broken.get(path, {}))


def state():
    cur = python()
    return {"current": cur, "name": _name(cur), "server": sys.executable, "environments": environments(),
            "missing": missing(cur), "broken": broken(cur)}


def choose(path):
    """Run jobs with ``path`` from now on (kept for this workspace)."""
    global _chosen
    if not Path(path).is_file():
        raise ValueError(f"no python at {path}")
    if not any(_same(path, e["path"]) for e in environments()):
        raise ValueError("pick one of the listed environments")
    _chosen = None if _same(path, sys.executable) else path
    if _ws is not None:
        f = _ws / ".studio_python"
        if _chosen:
            f.write_text(_chosen, encoding="utf-8")
        elif f.exists():
            f.unlink()
    missing(path, refresh=True)
    return state()


def pip_command(module):
    """``python -m pip install <package>`` for a missing import name."""
    if not _MODULE.match(module or ""):
        raise ValueError(f"not a module name: {module!r}")
    top = module.split(".")[0]
    _missing.pop(python(), None)
    return [python(), "-m", "pip", "install", PIP_NAMES.get(top, top)]
