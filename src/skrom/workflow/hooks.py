"""Python hooks attached to workflow stages.

TL;DR
-----
Register a function for a stage; the workflow calls it with keyword
arguments describing that stage. ``fom_simulation`` calls ``after_mesh``
and ``after_snapshot``; the other stages are called by the
``skrom.workflow`` helpers or by your own notebook with ``hooks.run``.

Example
-------
>>> from skrom.workflow import hooks
>>> @hooks.register("after_snapshot")
... def check_positive(index, param, solution, **_):
...     assert solution.min() > -1e-9, f"negative temperature at {param}"
"""

from __future__ import annotations

import inspect
import time
import traceback
from dataclasses import dataclass

STAGES = {
    "after_mesh": "mesh, basis, problem",
    "after_snapshot": "index, param, solution, seconds, problem",
    "after_basis": "V, singular_values, n_modes",
    "after_hyperreduction": "method, data",
    "after_online": "param, solution, seconds",
    "after_results": "metrics, rom",
}


@dataclass
class Hook:
    stage: str
    func: object
    name: str
    enabled: bool = True


class HookRegistry:
    """Ordered hooks per stage."""

    def __init__(self):
        self._hooks: dict[str, list[Hook]] = {s: [] for s in STAGES}

    def register(self, stage, func=None, *, name=None):
        """Attach ``func`` to ``stage``; usable as a decorator."""
        if stage not in STAGES:
            raise ValueError(f"unknown stage {stage!r}; choose from {sorted(STAGES)}")

        def deco(f):
            self._hooks[stage].append(Hook(stage, f, name or getattr(f, "__name__", "hook")))
            return f

        return deco(func) if func is not None else deco

    def remove(self, stage, name):
        self._hooks[stage] = [h for h in self._hooks[stage] if h.name != name]

    def clear(self, stage=None):
        for s in [stage] if stage else list(STAGES):
            self._hooks[s] = []

    def list(self, stage=None):
        return [h for s in ([stage] if stage else STAGES) for h in self._hooks[s]]

    def has(self, stage):
        return any(h.enabled for h in self._hooks.get(stage, ()))

    @staticmethod
    def _call(h, ctx):
        sig = inspect.signature(h.func)
        if any(p.kind == p.VAR_KEYWORD for p in sig.parameters.values()):
            return h.func(**ctx)
        return h.func(**{k: v for k, v in ctx.items() if k in sig.parameters})

    def run(self, stage, **ctx):
        """Call every enabled hook of ``stage``; errors propagate."""
        return [self._call(h, ctx) for h in self._hooks.get(stage, ()) if h.enabled]

    def test(self, stage, **ctx):
        """Call each hook of ``stage`` and report instead of raising.

        Returns a list of ``{"name", "ok", "seconds", "result" | "error"}``,
        the data behind the Test button in the workbench.
        """
        report = []
        for h in self._hooks.get(stage, ()):
            t0 = time.perf_counter()
            try:
                out = self._call(h, ctx)
                report.append({"name": h.name, "ok": True, "seconds": time.perf_counter() - t0, "result": out})
            except Exception as exc:  # report, do not raise
                report.append({"name": h.name, "ok": False, "seconds": time.perf_counter() - t0,
                               "error": "".join(traceback.format_exception_only(type(exc), exc)).strip()})
        return report


registry = HookRegistry()
register = registry.register
run = registry.run
test = registry.test
has = registry.has

__all__ = ["STAGES", "Hook", "HookRegistry", "has", "register", "registry", "run", "test"]
