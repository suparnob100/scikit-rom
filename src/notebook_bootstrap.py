"""Backward-compatible notebook bootstrap import.

TL;DR
-----
Existing notebooks using ``from notebook_bootstrap import notebook`` continue
to work; new notebooks should import from ``skrom.notebook_bootstrap``.
"""

from skrom.notebook_bootstrap import notebook

__all__ = ["notebook"]
