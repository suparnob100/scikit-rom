"""What the installed scikit-fem and scikit-rom offer, for the studio's menus.

TL;DR
-----
``catalog()`` lists mesh classes, constructors, elements, helpers, built-in forms,
solvers and scikit-rom samplers / POD / hyper-reduction methods. ``probe_compat()``
asks scikit-fem which (mesh class, constructor, element) combinations build a
``Basis`` and which meshes accept ``refined()``; each probe runs in a killable
subprocess because a few combinations exhaust memory.
"""

import inspect
import json
import queue
import subprocess
import sys
import threading
from pathlib import Path

import skfem
import skfem.helpers
import skfem.models

_SKIP_MESH = ("Mesh", "Mesh2D", "Mesh3D", "MeshDG")
_SKIP_EL = ("Element", "ElementVector", "ElementComposite", "ElementDG", "ElementGlobal",
            "ElementH1", "ElementHcurl", "ElementHdiv")
_DIM = {"Line": 1, "Tri": 2, "Quad": 2, "Tet": 3, "Hex": 3, "Wedge": 3}


def _dim(name):
    return next(d for k, d in _DIM.items() if k in name)


def mesh_classes():
    return sorted(n for n in dir(skfem) if n.startswith("Mesh") and n not in _SKIP_MESH
                  and inspect.isclass(getattr(skfem, n)) and issubclass(getattr(skfem, n), skfem.Mesh))


def element_classes():
    return sorted(n for n in dir(skfem) if n.startswith("Element") and n not in _SKIP_EL
                  and inspect.isclass(getattr(skfem, n)) and issubclass(getattr(skfem, n), skfem.Element)
                  and not n.startswith(("ElementVector", "ElementComposite")))


def element_args():
    out = {}
    for e in element_classes():
        try:
            getattr(skfem, e)()
        except TypeError:
            out[e] = "2"
        except Exception:
            out[e] = None
    return {k: v for k, v in out.items() if v}


def catalog():
    meshes = {m: {"dim": _dim(m), "init": sorted(i for i in dir(getattr(skfem, m)) if i.startswith("init_"))}
              for m in mesh_classes()}
    models = {}
    for mod in ("poisson", "elasticity", "general", "helmholtz"):
        try:
            mm = __import__("skfem.models." + mod, fromlist=["x"])
            models[mod] = sorted(n for n in dir(mm) if not n.startswith("_") and isinstance(getattr(mm, n), (skfem.BilinearForm, skfem.LinearForm, type(lambda: 0))) and n[0].islower())
        except Exception:
            pass
    return {
        "skfem_version": skfem.__version__,
        "meshes": meshes,
        "elements": element_classes(),
        "element_args": element_args(),
        "helpers": sorted(n for n in dir(skfem.helpers) if not n.startswith("_") and callable(getattr(skfem.helpers, n))),
        "models": models,
        "mesh_methods": sorted(n for n in ("refined", "with_boundaries", "with_subdomains", "scaled", "translated",
                                           "smoothed", "mirrored", "remove_elements", "oriented") if hasattr(skfem.Mesh, n)),
        "linear_solvers": {
            "skfem.solve (scipy spsolve)": "solve",
            "skfem.solver_iter_pcg": "solver_iter_pcg",
            "skfem.solver_iter_krylov (gmres)": "solver_iter_krylov",
            "skrom petsc_solve_csr (PETSc KSP)": "petsc_solve_csr",
        },
        "preconditioners": ["none", "build_pc_ilu", "build_pc_diag", "build_pc_amgsa (skrom)"],
        "samplers": ["generate_sobol", "generate_lhs", "generate_gaussian_samples"],
        "pod_methods": ["svd", "snapshots", "randomized", "incremental", "hierarchical"],
        "hyper_methods": ["deim", "ecsw", "ecm", "gnat"],
    }


_WORKER = r'''
import sys, json, warnings
warnings.filterwarnings("ignore")
for line in sys.stdin:
    code = json.loads(line)
    try:
        ns = {}
        exec(code, ns)
        out = {"ok": True}
    except BaseException as e:
        out = {"ok": False}
    sys.stdout.write(json.dumps(out) + "\n"); sys.stdout.flush()
'''


def probe_compat(workers=4, timeout=20.0):
    """{mesh: {constructor: {"elements": [...], "refine": bool}}} as scikit-fem reports it."""
    args = element_args()
    els = [e for e in element_classes() if e in args or True]
    jobs = []
    for m in mesh_classes():
        for i in sorted(n for n in dir(getattr(skfem, m)) if n.startswith("init_")):
            a = ", ".join(["np.linspace(0, 1, 21)"] * _dim(m)) if i == "init_tensor" else ""
            expr = f"{m}.{i}({a})"
            head = "import numpy as np\nfrom skfem import *\n"
            jobs.append(((m, i, "__refine__"), head + f"{expr}.refined(1)"))
            for e in els:
                jobs.append(((m, i, e), head + f"Basis({expr}, {e}({args.get(e, '')}), intorder=3)"))
    work = queue.Queue()
    for j in jobs:
        work.put(j)
    res = {}

    def spawn():
        return subprocess.Popen([sys.executable, "-c", _WORKER], stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, text=True, bufsize=1)

    def run():
        p = spawn()
        while True:
            try:
                key, code = work.get_nowait()
            except queue.Empty:
                break
            p.stdin.write(json.dumps(code) + "\n")
            p.stdin.flush()
            box = []
            t = threading.Thread(target=lambda: box.append(p.stdout.readline()))
            t.start()
            t.join(timeout)
            if box and box[0]:
                res[key] = json.loads(box[0])["ok"]
            else:
                p.kill()
                p.wait()
                p = spawn()
                res[key] = False
        p.stdin.close()
        p.kill()

    ts = [threading.Thread(target=run) for _ in range(workers)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    out = {}
    for (m, i, e), ok in res.items():
        if e == "__refine__":
            continue
        if ok:
            out.setdefault(m, {}).setdefault(i, {"elements": [], "refine": bool(res.get((m, i, "__refine__")))})["elements"].append(e)
    for m in out.values():
        for v in m.values():
            v["elements"].sort()
    return {"skfem_version": skfem.__version__, "element_args": args, "meshes": out}


def cached_compat(path: Path):
    path = Path(path)
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("skfem_version") == skfem.__version__:
            return data
    data = probe_compat()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")
    return data


def workbench_skfem(compat=None):
    """scikit-fem inventory in the shape the workbench UI reads (SKFEM)."""
    import meshio
    refdom = {}
    for m in mesh_classes():
        try:
            refdom[m] = getattr(skfem, m).elem.refdom.__name__
        except Exception:
            refdom[m] = ""
    els = {}
    for e in element_classes():
        try:
            els[e] = getattr(skfem, e).refdom.__name__
        except Exception:
            els[e] = ""
    cat = catalog()
    return {
        "version": skfem.__version__, "meshio": meshio.__version__,
        "meshes": {m: {"init": cat["meshes"][m]["init"], "refdom": refdom[m]} for m in cat["meshes"]},
        "elements": els, "helpers": cat["helpers"], "models": cat["models"],
        "assembly": ["asm", "condense", "enforce", "solve", "project"],
        "bases": sorted(n for n in dir(skfem) if n.endswith("Basis") and inspect.isclass(getattr(skfem, n))),
        "mesh_methods": cat["mesh_methods"],
        "compat": compat or {"meshes": {}, "element_args": {}},
    }
