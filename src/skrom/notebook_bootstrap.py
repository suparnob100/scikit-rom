"""Initialize a scikit-rom notebook from any repository subdirectory.

TL;DR
-----
Use ``from skrom.notebook_bootstrap import notebook`` as the first notebook
import.  The active notebook, repository, and problem module are discovered
automatically.
"""

from .notebook_setup import bootstrap_notebook


notebook = bootstrap_notebook()

__all__ = ["notebook"]
