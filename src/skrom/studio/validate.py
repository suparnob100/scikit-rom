"""Rebuild the validation studies and check them against the expected metrics.

TL;DR
-----
``python -m skrom.studio.validate`` (fast cases) or ``--all`` / ``name ...``. Each case is a
study JSON in ``skrom/studio/validation/``: the folder is written with ``codegen.write_problem``
into a temporary workspace and every stage runs with ``skrom.studio.worker`` exactly as the UI
runs it. Expected values come from the example notebooks (or, where the notebook data predate
the current scikit-rom, from the current code; see ``_expected.source``).
Metrics can override the relative tolerance with a value/rtol pair or specify a
maximum error when matching a reference in both directions is unnecessary.
"""

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
from importlib import resources
from pathlib import Path

from . import codegen

CASES = Path(str(resources.files("skrom.studio") / "validation"))


def repo_root():
    """Folder that holds examples/ (for mesh files the cases upload)."""
    here = Path(__file__).resolve()
    for p in here.parents:
        if (p / "examples").is_dir():
            return p
    return Path.cwd()


def upload_path(u):
    """A file a case needs: shipped with the package (validation/<u>), else in a source checkout (<repo>/<u>)."""
    shipped = CASES / u
    if shipped.is_file():
        return shipped
    checkout = repo_root() / u
    if checkout.is_file():
        return checkout
    raise FileNotFoundError(f"{u}: not shipped with the package; this case needs a scikit-rom source checkout")


def missing_uploads(name):
    """Files a case needs that are not available here (an installed package without the repository)."""
    out = []
    for u in json.loads((CASES / f"{name}.json").read_text(encoding="utf-8")).get("_uploads", []):
        try:
            upload_path(u)
        except FileNotFoundError:
            out.append(u)
    return out


def cases(include_slow=False):
    out = []
    for f in sorted(CASES.glob("*.json")):
        c = json.loads(f.read_text(encoding="utf-8"))
        if include_slow or not c.get("_slow"):
            out.append(f.stem)
    return out


def _stage(folder, stage, opts, timeout):
    of = folder / "studio" / f"_opts_{stage.replace(':', '_')}.json"
    of.parent.mkdir(exist_ok=True)
    of.write_text(json.dumps(opts), encoding="utf-8")
    r = subprocess.run([sys.executable, "-W", "ignore", "-m", "skrom.studio.worker", stage.split(":")[0], str(of)],
                       cwd=str(folder), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
    if r.returncode != 0:
        err = folder / "studio" / f"{stage.split(':')[0]}.error.json"
        msg = json.loads(err.read_text(encoding="utf-8"))["error"] if err.exists() else (r.stdout + r.stderr)[-800:]
        raise RuntimeError(f"stage {stage} failed: {msg}")
    result = stage.split(":")[0]
    if result in ("hyper", "evaluate_hyper"):
        result = f"hyper_{opts.get('method', 'ecsw')}" + ("_training" if result == "hyper" else "")
    return json.loads((folder / "studio" / f"{result}.json").read_text(encoding="utf-8"))


def run_case(name, workspace=None, timeout=3600):
    """Run every stage of a validation case; return (results, checks)."""
    spec = json.loads((CASES / f"{name}.json").read_text(encoding="utf-8"))
    expected = spec.pop("_expected")
    spec.pop("_slow", None)
    uploads = spec.pop("_uploads", [])
    opts = spec.pop("_stage_opts", {})
    ws = Path(workspace or tempfile.mkdtemp(prefix="skrom_validate_")).resolve()   # stages run with cwd = the folder
    folder = ws / f"problem_{name}"
    if folder.exists():
        shutil.rmtree(folder)
    codegen.write_problem(spec, folder)
    for u in uploads:
        shutil.copy(upload_path(u), folder / Path(u).name)
    stages = ["mesh", "fom", "basis", "rom"] + [k for k in expected if k.startswith("hyper:") for k in [k.split(".")[0]]]
    stages = list(dict.fromkeys(stages))
    res = {}
    for st in stages:
        o = dict(opts.get(st, {}))
        if st == "basis":               # as the workbench does: centering from the study's rom.reference
            o.setdefault("centering", codegen.normalize(spec)["rom"]["reference"])
        if st.startswith("hyper:") and "method" not in o:
            o["method"] = st.split(":")[1]
        res[st] = _stage(folder, st, o, timeout)
        if st.startswith("hyper:"):
            res[st] = _stage(folder, "evaluate_hyper", {"method": o["method"]}, timeout)
    checks = []
    rtol = float(expected.get("rtol", 2e-4))          # notebooks print 5 significant digits
    if "modes" in expected:
        checks.append(("modes", expected["modes"], res["basis"]["n_sel"], res["basis"]["n_sel"] == expected["modes"]))
    for k, v in expected.items():
        if "." in k:
            stage, metric = k.split(".", 1)
            got = res[stage]["metrics"][metric]
            if isinstance(v, dict) and "max" in v:
                reference = v["max"]
                ok = got is not None and 0 <= got <= reference
            else:
                reference = v["value"] if isinstance(v, dict) else v
                tolerance = v.get("rtol", rtol) if isinstance(v, dict) else rtol
                ok = got is not None and (
                    abs(got - reference) <= tolerance * abs(reference) or abs(got - reference) < 1e-14
                )
            checks.append((k, reference, got, ok))
    return res, checks


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m skrom.studio.validate")
    ap.add_argument("names", nargs="*")
    ap.add_argument("--all", action="store_true", help="include the slow cases (minutes each)")
    ap.add_argument("--workspace", default=None)
    a = ap.parse_args(argv)
    names = a.names or cases(a.all)
    failed = 0
    for n in names:
        t0 = time.time()
        try:
            _, checks = run_case(n, a.workspace)
        except Exception as exc:
            print(f"FAIL {n}: {exc}")
            failed += 1
            continue
        bad = [c for c in checks if not c[3]]
        failed += bool(bad)
        print(f"{'ok  ' if not bad else 'FAIL'} {n:20s} {time.time() - t0:6.1f}s  " +
              "  ".join(f"{k}={g:.4e}" if isinstance(g, float) else f"{k}={g}" for k, _, g, _ in checks))
        for k, v, g, _ in bad:
            print(f"     {k}: reference {v}, got {g}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
