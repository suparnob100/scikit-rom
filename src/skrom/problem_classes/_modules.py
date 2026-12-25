"""Keep the modules of different problem folders apart."""

import sys
from pathlib import Path


def forget_other_problem_modules(problem_dir: Path) -> None:
    """Drop ``domain``, ``params``, ... imported from another problem folder.

    TL;DR
    -----
    Problem folders reuse the same module names. Without this, a second problem
    loaded in one session silently gets the first folder's modules.
    """
    folder = Path(problem_dir).resolve()
    for file in folder.glob("*.py"):
        module_file = getattr(sys.modules.get(file.stem), "__file__", None)
        if module_file is None:
            continue
        other = Path(module_file).resolve().parent
        if other != folder and other.name.startswith("problem_"):
            del sys.modules[file.stem]
