"""scikit-rom studio: a local browser front end that builds, solves and reduces scikit-rom problems.

TL;DR
-----
``skrom studio`` (or ``python -m skrom.studio``) starts the server and opens the browser.
"""

import os
from pathlib import Path

from .server import serve


def default_workspace():
    """Where studies live unless ``--workspace`` says otherwise; the same folder ``run_studio.bat`` uses."""
    if os.name == "nt" and os.environ.get("LOCALAPPDATA"):
        root = Path(os.environ["LOCALAPPDATA"])
    else:
        root = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")
    return str(root / "skrom" / "studio-workspace")


__all__ = ["serve", "default_workspace"]
