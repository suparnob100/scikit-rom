"""Command-line interface for scikit-rom.

TL;DR
-----
This module exposes commands for creating starter problem folders from bundled templates.

Notes
-----
The commands are small wrappers around template discovery and filesystem copying.
"""

import importlib.resources as pkg_res
import shutil
from pathlib import Path

import click


@click.group()
def cli():
    """Command-line tool for skrom.

    TL;DR
    -----
    Command-line tool for skrom.
    """
    pass


@cli.command("create-problem")
@click.argument("name")
def create_problem(name):
    """Create a new problem_<name> folder with starter code.

    TL;DR
    -----
    Create a new problem_<name> folder with starter code.
    """
    target = Path(f"problem_{name}")
    if target.exists():
        click.echo(f"[!] {target} already exists.")
        return

    # 1) Copy the entire template tree into problem_<name>
    src = pkg_res.files("skrom") / "templates" / "problem_template"
    shutil.copytree(src, target, ignore=shutil.ignore_patterns("__pycache__*", "*.pyc"))

    # 2) Rename the notebook stub at the template root
    nb = target / "problem.ipynb"
    if nb.exists():
        new_nb = target / f"problem_{name}.ipynb"
        nb.rename(new_nb)
    else:
        click.echo(f"[!] No notebook stub found at {nb}; skipping.")

    # problem_def.py derives its registry name from its folder name at import time
    # (PROBLEM_NAME = basename of the parent folder), so no text patching is needed.

    click.echo(f"Created problem folder at: {target}")


@cli.command("studio")
@click.option("--workspace", default=None,
              help="Folder that holds the studies and their generated problem folders "
                   "[default: %LOCALAPPDATA%\\skrom\\studio-workspace, as run_studio.bat uses; "
                   "~/.local/share/skrom/studio-workspace elsewhere].")
@click.option("--port", default=8765, show_default=True, help="Local port for the browser front end.")
@click.option("--no-browser", is_flag=True, help="Do not open a browser window.")
def studio(workspace, port, no_browser):
    """Start scikit-rom studio, the browser front end for building and reducing problems.

    TL;DR
    -----
    Start scikit-rom studio, the browser front end for building and reducing problems.
    """
    from skrom.studio import default_workspace, serve

    serve(workspace or default_workspace(), port, open_browser=not no_browser)


@cli.command("paraview")
@click.argument("folder", default=".", type=click.Path(exists=True, file_okay=False))
@click.argument("files", nargs=-1)
@click.option("--out", default="paraview", show_default=True, help="Output folder, inside the problem folder.")
@click.option("--every", default=1, show_default=True, help="Write every n-th time step of a time-dependent run.")
def paraview(folder, files, out, every):
    """Write a problem folder's stored solutions (.npz) as ParaView files.

    TL;DR
    -----
    Reads ckpt/*.npz (or the FILES given, relative to FOLDER), takes the mesh from the problem, and writes .vtu
    files (a .pvd animation for time-dependent runs) to FOLDER/paraview.
    """
    import subprocess
    import sys

    # masterclass reads its problem from the working directory when it is imported: run inside the folder
    cmd = [sys.executable, "-m", "skrom.utils.visualization.npz_to_vtu", *files, "--out", out, "--every", str(every)]
    raise SystemExit(subprocess.call(cmd, cwd=folder))
