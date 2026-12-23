"""Install the petsc4py wheel in this folder that matches the running Python and platform, and check that it loads.

Usage (from a scikit-rom source checkout, in the environment that runs scikit-rom):

    python petsc_installer/install_petsc.py            # install
    python petsc_installer/install_petsc.py --dry-run  # only say what would be installed

The wheels come from the simnibs/petsc4py project and are not on PyPI, which is why they are not a package extra.

The Windows wheel needs Intel MKL but does not declare it, so there MKL is added when PETSc cannot load without it.
It has to be older than 2026: the wheel needs mkl_intel_thread.2.dll, and MKL 2026 ships mkl_intel_thread.3.dll.
On Linux and macOS mpi4py is installed along with the wheel.
"""

import platform
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WINDOWS_MKL = "mkl>=2024,<2026"
LOAD_CHECK = "from petsc4py import PETSc; PETSc.Vec().createSeq(1).set(1.0)"


def matching_wheel():
    tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    plat = {"win32": "win_amd64", "linux": "manylinux", "darwin": "macosx"}.get(sys.platform)
    machine = platform.machine().lower()
    for whl in sorted(HERE.glob("petsc4py-*.whl")):
        name = whl.name.lower()
        if tag not in name or not plat or plat not in name:
            continue
        if sys.platform == "linux" and machine not in name:
            continue
        if sys.platform == "darwin" and not (("arm64" in name) == (machine == "arm64")):
            continue
        return whl
    return None


def petsc_error():
    """Why PETSc does not load in this environment, or None when it does (checked in a new process)."""
    done = subprocess.run([sys.executable, "-c", LOAD_CHECK], capture_output=True, text=True, errors="replace")
    if done.returncode == 0:
        return None
    return (done.stderr.strip().splitlines() or [f"Python exited with code {done.returncode}"])[-1]


def main():
    whl = matching_wheel()
    if whl is None:
        have = ", ".join(w.name for w in sorted(HERE.glob("petsc4py-*.whl"))) or "none"
        sys.exit(f"No petsc4py wheel here for Python {sys.version_info.major}.{sys.version_info.minor} on "
                 f"{sys.platform}/{platform.machine()}. Available: {have}.\n"
                 "In a conda environment, install PETSc from conda-forge instead: conda install -c conda-forge petsc4py")
    windows = sys.platform == "win32"
    pip = [sys.executable, "-m", "pip", "install"]
    cmd = pip + [str(whl)] + ([] if windows else ["mpi4py"])
    print("Installing:", whl.name, "" if windows else "and mpi4py", flush=True)
    if "--dry-run" in sys.argv:
        print(" ".join(cmd))
        if windows:
            print("then, only if PETSc does not load without it:")
            print(" ".join(pip + [f'"{WINDOWS_MKL}"']))
        return
    code = subprocess.call(cmd)
    if code:
        sys.exit(code)

    error = petsc_error()
    if error and windows:
        print(f"PETSc needs Intel MKL. Installing: {WINDOWS_MKL}", flush=True)
        code = subprocess.call(pip + [WINDOWS_MKL])
        if code:
            sys.exit(code)
        error = petsc_error()
    if error:
        sys.exit(f"petsc4py was installed, but PETSc does not load: {error}")
    print("PETSc is installed and loads correctly.")


if __name__ == "__main__":
    main()
