"""Install the petsc4py wheel in this folder that matches the running Python and platform, plus mpi4py.

Usage (from a scikit-rom source checkout, in the environment that runs scikit-rom):

    python petsc_installer/install_petsc.py            # install
    python petsc_installer/install_petsc.py --dry-run  # only say which wheel would be installed

The wheels come from the simnibs/petsc4py project and are not on PyPI, which is why they are not a package extra.
"""

import platform
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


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


def main():
    whl = matching_wheel()
    if whl is None:
        have = ", ".join(w.name for w in sorted(HERE.glob("petsc4py-*.whl"))) or "none"
        sys.exit(f"No petsc4py wheel here for Python {sys.version_info.major}.{sys.version_info.minor} on "
                 f"{sys.platform}/{platform.machine()}. Available: {have}.")
    cmd = [sys.executable, "-m", "pip", "install", str(whl), "mpi4py"]
    print("Installing:", whl.name, "and mpi4py")
    if "--dry-run" in sys.argv:
        print(" ".join(cmd))
        return
    sys.exit(subprocess.call(cmd))


if __name__ == "__main__":
    main()
