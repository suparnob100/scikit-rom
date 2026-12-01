"""Repository-local setup for scikit-rom notebooks.

TL;DR
-----
Call ``bootstrap_notebook`` before importing workflow modules from ``skrom``.

Notes
-----
This module intentionally uses only the standard library.  Problem workflow
modules detect their active problem from the working directory at import time,
so setup must finish before those modules are imported.
"""

from dataclasses import dataclass
import builtins
import importlib
import json
import os
from pathlib import Path
import sys
from types import ModuleType
from urllib.parse import urlencode, urljoin
from urllib.request import Request, urlopen


@dataclass(frozen=True)
class NotebookContext:
    """Resolved paths and registered problem module for one notebook."""

    repo_root: Path | None              # None for a problem folder outside a source checkout (studio workspace)
    notebook_path: Path
    notebook_dir: Path
    problem_name: str
    problem_module: ModuleType


def find_repository_root(start: str | Path | None = None, *, required: bool = True) -> Path | None:
    """Return the nearest parent containing this source checkout (None when ``required`` is False and there is none)."""

    start_path = Path.cwd() if start is None else Path(start)
    start_path = start_path.resolve()
    if start_path.is_file():
        start_path = start_path.parent

    for folder in (start_path, *start_path.parents):
        if (
            (folder / "pyproject.toml").is_file()
            and (folder / "src" / "skrom").is_dir()
        ):
            return folder

    if not required:
        return None
    raise RuntimeError(
        "Launch Jupyter from this repository or one of its subdirectories."
    )


def _resolve_notebook_candidate(
    value: str | Path,
    *,
    repo_root: Path | None,
) -> Path | None:
    """Resolve a possible notebook path; inside a checkout, reject paths outside it.

    Without a checkout (a studio workspace), a notebook is accepted when it sits in a ``problem_*`` folder.
    """

    candidate = Path(value).expanduser()
    candidates = (
        (candidate,)
        if candidate.is_absolute()
        else ((Path.cwd() / candidate,) if repo_root is None else (Path.cwd() / candidate, repo_root / candidate))
    )
    for path in candidates:
        resolved = path.resolve()
        if repo_root is None:
            if not resolved.parent.name.startswith("problem_"):
                continue
        else:
            try:
                resolved.relative_to(repo_root)
            except ValueError:
                continue
        if resolved.is_file() and resolved.suffix == ".ipynb":
            return resolved
    return None


def _kernel_id() -> str | None:
    """Return the active Jupyter kernel identifier when available."""

    try:
        from ipykernel.connect import get_connection_file
    except ImportError:
        return None

    try:
        connection_file = get_connection_file()
    except RuntimeError:
        return None

    stem = Path(connection_file).stem
    return stem.removeprefix("kernel-") if stem.startswith("kernel-") else None


def _running_servers():
    """Yield running Jupyter servers without requiring Jupyter at import time."""

    try:
        from jupyter_server.serverapp import list_running_servers
    except ImportError:
        try:
            from notebook.notebookapp import list_running_servers
        except ImportError:
            return ()
    return list_running_servers()


def _discover_from_jupyter_session(repo_root: Path | None) -> Path | None:
    """Match the current kernel to a notebook in a running Jupyter server."""

    kernel_id = _kernel_id()
    if kernel_id is None:
        return None

    for server in _running_servers():
        server_url = server.get("url")
        if not server_url:
            continue
        token = server.get("token", "")
        query = f"?{urlencode({'token': token})}" if token else ""
        request = Request(urljoin(server_url, "api/sessions") + query)
        try:
            with urlopen(request, timeout=2) as response:
                sessions = json.load(response)
        except (OSError, ValueError):
            continue

        server_root = Path(
            server.get("root_dir")
            or server.get("notebook_dir")
            or repo_root
            or Path.cwd()
        )
        for session in sessions:
            if session.get("kernel", {}).get("id") != kernel_id:
                continue
            session_path = session.get("path") or session.get(
                "notebook", {}
            ).get("path")
            if session_path:
                return _resolve_notebook_candidate(
                    server_root / session_path,
                    repo_root=repo_root,
                )
    return None


def _discover_from_ipython_namespace(repo_root: Path | None) -> Path | None:
    """Read notebook paths injected by notebook frontends such as VS Code."""

    get_ipython = getattr(builtins, "get_ipython", None)
    if get_ipython is None:
        return None

    try:
        shell = get_ipython()
    except Exception:
        return None
    if shell is None:
        return None

    user_ns = getattr(shell, "user_ns", {})
    for name in (
        "__vsc_ipynb_file__",
        "__notebook_path__",
        "VSCODE_NOTEBOOK_PATH",
    ):
        value = user_ns.get(name)
        if isinstance(value, (str, Path)):
            candidate = _resolve_notebook_candidate(
                value,
                repo_root=repo_root,
            )
            if candidate is not None:
                return candidate
    return None


def discover_notebook_path(
    *,
    repo_root: str | Path | None = None,
) -> Path:
    """Discover the active notebook without embedding its path in a cell."""

    root = (
        find_repository_root(required=False)
        if repo_root is None
        else find_repository_root(repo_root)
    )

    for variable in ("SKROM_NOTEBOOK_PATH", "JPY_SESSION_NAME"):
        value = os.environ.get(variable)
        if value:
            candidate = _resolve_notebook_candidate(value, repo_root=root)
            if candidate is not None:
                return candidate

    candidate = _discover_from_ipython_namespace(root)
    if candidate is not None:
        return candidate

    candidate = _discover_from_jupyter_session(root)
    if candidate is not None:
        return candidate

    local_notebooks = [
        path.resolve()
        for path in Path.cwd().glob("*.ipynb")
        if _resolve_notebook_candidate(path, repo_root=root) is not None
    ]
    if len(local_notebooks) == 1:
        return local_notebooks[0]
    if local_notebooks and Path.cwd().name.startswith("problem_"):
        # Exact file identity is irrelevant to bootstrap when every candidate
        # shares the active problem directory.  The newest file is usually the
        # notebook currently being edited by frontends that expose no path.
        return max(
            local_notebooks,
            key=lambda path: path.stat().st_mtime_ns,
        )

    raise RuntimeError(
        "Could not identify the active notebook. Launch Jupyter from the "
        "repository root or a problem_* directory, or set SKROM_NOTEBOOK_PATH."
    )


def _discover_outside_checkout() -> Path:
    """The notebook of a problem folder outside a checkout (a studio workspace): the same discovery,
    restricted to ``problem_*`` folders."""

    for variable in ("SKROM_NOTEBOOK_PATH", "JPY_SESSION_NAME"):
        value = os.environ.get(variable)
        if value:
            candidate = _resolve_notebook_candidate(value, repo_root=None)
            if candidate is not None:
                return candidate
    for find in (_discover_from_ipython_namespace, _discover_from_jupyter_session):
        candidate = find(None)
        if candidate is not None:
            return candidate
    if Path.cwd().name.startswith("problem_"):
        local = sorted(Path.cwd().glob("*.ipynb"), key=lambda path: path.stat().st_mtime_ns)
        if local:
            return local[-1].resolve()
    raise RuntimeError(
        "Could not identify the active notebook. Open it from its problem_<name> folder "
        "(the studio writes it there), or set SKROM_NOTEBOOK_PATH."
    )


def bootstrap_notebook(
    notebook_path: str | Path | None = None,
    *,
    repo_root: str | Path | None = None,
) -> NotebookContext:
    """Prepare paths, working directory, and problem registration."""

    # a source checkout when there is one; a studio problem folder (any location) otherwise
    root = (
        find_repository_root(required=False)
        if repo_root is None
        else find_repository_root(repo_root)
    )
    if notebook_path is None:
        notebook_path = discover_notebook_path(repo_root=root) if root is not None else _discover_outside_checkout()
    requested_path = Path(notebook_path)
    resolved_path = (
        requested_path.resolve()
        if requested_path.is_absolute()
        else ((root or Path.cwd()) / requested_path).resolve()
    )

    if root is not None:
        try:
            resolved_path.relative_to(root)
        except ValueError as exc:
            raise ValueError("Notebook path must remain inside the repository.") from exc
    elif not resolved_path.parent.name.startswith("problem_"):
        raise ValueError(
            "Outside a scikit-rom checkout the notebook must sit in its problem_<name> folder "
            f"(it is in {resolved_path.parent})."
        )
    if not resolved_path.is_file():
        raise FileNotFoundError(f"Notebook not found: {resolved_path}")

    notebook_dir = resolved_path.parent
    paths = (notebook_dir.parent,) if root is None else (notebook_dir.parent, root / "src")
    for folder in paths:
        folder_text = str(folder)
        if folder_text in sys.path:
            sys.path.remove(folder_text)
        sys.path.insert(0, folder_text)

    os.chdir(notebook_dir)
    importlib.invalidate_caches()
    problem_name = notebook_dir.name
    problem_module = importlib.import_module(f"{problem_name}.problem_def")

    return NotebookContext(
        repo_root=root,
        notebook_path=resolved_path,
        notebook_dir=notebook_dir,
        problem_name=problem_name,
        problem_module=problem_module,
    )


__all__ = [
    "NotebookContext",
    "bootstrap_notebook",
    "discover_notebook_path",
    "find_repository_root",
]
