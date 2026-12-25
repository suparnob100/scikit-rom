"""A short, optional way to build a reduced-order model step by step.

TL;DR
-----
``ROM`` runs the usual steps on a scikit-rom problem, one call per step::

    from skrom.easy import ROM

    model = ROM.from_directory("problem_heat", problem_type="steady")
    model.generate_snapshots(n_samples=10)    # solve the full model
    model.build_basis(tolerance=1e-6)         # subtract the reference, run POD
    u = model.solve_rom(4.0)                  # solve the small system
    model.validate().summary()                # compare with the full model

Notes
-----
``ROM`` adds no numerical method. It calls ``Problem``, ``fom_simulation``,
``svd_mode_selector``, ``train_hyperreduction`` and ``RomQuery`` as they are,
and nothing in scikit-rom depends on it. The physics and both solvers stay in
the problem class. Nothing is written to disk unless
``generate_snapshots(reuse=True)`` is used.
"""

from __future__ import annotations

import contextlib
import copy
import importlib
import importlib.util
import inspect
import io
import itertools
import os
import sys
import threading
import time
import warnings
from pathlib import Path

import numpy as np

__all__ = ["ROM", "ValidationReport"]

_LOCK = threading.RLock()        # the core reads the working folder and sys.modules, which are process-wide
_COUNTER = itertools.count()


# ---------------------------------------------------------------- problem types
class _Steady:
    """One solution field per parameter value."""

    ndim, returns = 1, "one field, shape (n_dofs,)"

    @staticmethod
    def reference(snapshots):
        return snapshots.mean(axis=0)


class _TimeDependent:
    """A solution history per parameter value; every time step is a snapshot."""

    ndim, returns = 2, "a history, shape (n_times, n_dofs)"

    @staticmethod
    def reference(snapshots):
        return np.array(snapshots[0, 0], copy=True)


class _Eigenvalue:
    """One mode shape per parameter value. A mean would mix the shapes, so none is subtracted."""

    ndim, returns = 1, "one mode shape, shape (n_dofs,)"

    @staticmethod
    def reference(snapshots):
        return np.zeros(snapshots.shape[-1])


_TYPES = {"steady": _Steady, "time_dependent": _TimeDependent, "eigenvalue": _Eigenvalue}
_EIGEN_FOM = ("eigenvalues_fom", "omega_fos")          # lists the solvers fill: Studio's name, the examples' name
_EIGEN_ROM = ("eigenvalues_rom", "omega_rom")


# ---------------------------------------------------------------- results
class ValidationReport:
    """Errors of the reduced model against full solutions, one entry per case.

    TL;DR
    -----
    ``summary()`` prints the result; the attributes hold the numbers.

    Attributes
    ----------
    parameters : ndarray, shape (n_cases, n_parameters)
    relative_l2 : ndarray
        ``||u_fom - u_rom|| / ||u_fom||`` as a fraction, not a percentage.
    max_relative_l2, mean_relative_l2 : float
    eigenvalue_error : ndarray or None
        Relative error of the eigenvalue or frequency, for eigenvalue problems.
    fom_seconds, rom_seconds : ndarray
        Solve times. ``rom_seconds`` includes rebuilding the full field and
        excludes the one-off setup of the reduced model.
    speedup : float
        Median full solve time divided by median reduced solve time.
    n_training_cases : int
        How many of the cases were also used for training. Always 0 for the
        problem's own test cases; ``summary()`` says so when it is not.
    """

    def __init__(self, label, n_modes, parameters, relative_l2, fom_seconds, rom_seconds, eigenvalue_error=None,
                 n_training_cases=0):
        self.label, self.n_modes = label, n_modes
        self.parameters = np.asarray(parameters)
        self.relative_l2 = np.asarray(relative_l2, dtype=float)
        self.fom_seconds = np.asarray(fom_seconds, dtype=float)
        self.rom_seconds = np.asarray(rom_seconds, dtype=float)
        self.eigenvalue_error = None if eigenvalue_error is None else np.asarray(eigenvalue_error, dtype=float)
        self.n_training_cases = n_training_cases

    @property
    def max_relative_l2(self):
        return float(self.relative_l2.max())

    @property
    def mean_relative_l2(self):
        return float(self.relative_l2.mean())

    @property
    def speedup(self):
        return float(np.median(self.fom_seconds) / max(np.median(self.rom_seconds), 1e-12))

    def summary(self):
        """Print the errors and solve times."""
        worst = np.array2string(self.parameters[int(np.argmax(self.relative_l2))], precision=4)
        lines = [
            f"{self.label}, {self.n_modes} modes, {len(self.relative_l2)} test cases",
            f"  relative error   mean {self.mean_relative_l2:.2e}   largest {self.max_relative_l2:.2e} at mu = {worst}",
        ]
        if self.n_training_cases:
            lines.append(f"  note: {self.n_training_cases} of these cases were used for training, so their errors do not "
                         "measure accuracy at new values")
        if self.eigenvalue_error is not None:
            lines.append(f"  eigenvalue error mean {self.eigenvalue_error.mean():.2e}   "
                         f"largest {self.eigenvalue_error.max():.2e}")
        lines.append(f"  time per solve   full {np.median(self.fom_seconds):.2e} s   "
                     f"reduced {np.median(self.rom_seconds):.2e} s   speed-up {self.speedup:.1f}x")
        print("\n".join(lines))

    def __repr__(self):
        return (f"ValidationReport({len(self.relative_l2)} cases, {self.n_modes} modes, "
                f"max_relative_l2={self.max_relative_l2:.2e})")


# ---------------------------------------------------------------- the model
class ROM:
    """Build, solve and check a reduced-order model of a scikit-rom problem.

    TL;DR
    -----
    ``generate_snapshots``, ``build_basis``, optionally ``hyperreduce``, then
    ``solve_rom`` and ``validate``.

    Parameters
    ----------
    problem : type or Problem
        A ``Problem`` subclass, or an instance of one. For a problem folder use
        :meth:`from_directory`.
    problem_type : {"steady", "time_dependent", "eigenvalue"}
        What ``fom_solver`` returns: one field, a history of shape
        ``(n_times, n_dofs)``, or one mode shape. It is never guessed. It may be
        left out when the problem class has a ``problem_type`` attribute.
    per_case_reference : bool, optional
        For a time-dependent ``rom_solver`` that reads its reference as
        ``cls.test_ref[cls.cur_itr]`` (one per case) instead of
        ``cls.train_ref``. Default is False.

    Attributes
    ----------
    snapshots, training_parameters, test_parameters : ndarray
        Available after :meth:`generate_snapshots`.
    reference, singular_values, basis, n_modes
        Available after :meth:`build_basis`. ``basis`` has one mode per column.
    hyperreduction_data : HyperReductionData or None
        Selected elements and weights, after :meth:`hyperreduce`.
    """

    def __init__(self, problem, problem_type=None, *, per_case_reference=False):
        if isinstance(problem, (str, os.PathLike)):
            raise TypeError(f"To open a problem folder, use ROM.from_directory({str(problem)!r}, problem_type=...).")
        make = problem if isinstance(problem, type) else (lambda: copy.copy(problem))
        self._setup(make, problem, problem_type, per_case_reference)

    @classmethod
    def from_directory(cls, directory, problem_type=None, *, per_case_reference=False):
        """Open a problem folder: one that holds ``problem_def.py``.

        TL;DR
        -----
        Works with folders made by ``skrom create-problem`` or by Studio.

        Notes
        -----
        The folder's modules (``domain``, ``params``, ...) are kept private to
        this model, so several folders can be open at the same time.
        """
        folder = Path(directory).expanduser().resolve()
        if not (folder / "problem_def.py").is_file():
            raise FileNotFoundError(f"No problem_def.py in {folder}.")
        self = cls.__new__(cls)
        self._folder, self._modules = folder, {}
        problem = self._load_folder_problem()
        self._setup(problem, problem, problem_type, per_case_reference)
        return self

    def _setup(self, make, problem, problem_type, per_case_reference):
        from skrom.problem_classes import masterclass

        problem_type = problem_type or getattr(problem, "problem_type", None)
        choices = ", ".join(repr(t) for t in _TYPES)
        if problem_type is None:
            raise ValueError(f"Give the problem type: problem_type= one of {choices}.")
        if problem_type not in _TYPES:
            raise ValueError(f"problem_type must be one of {choices}; got {problem_type!r}.")
        self._master, self._make = masterclass, make
        self._folder = getattr(self, "_folder", None)
        self._modules = getattr(self, "_modules", {})
        self._name = f"problem_easy_{next(_COUNTER)}"
        self._per_case_reference = bool(per_case_reference)
        self.problem_type, self._type = problem_type, _TYPES[problem_type]
        self._clear_snapshots()

    def __repr__(self):
        done = [f"{len(self.snapshots)} snapshots"] if self.snapshots is not None else []
        done += [f"{self.n_modes} modes"] if self.basis is not None else []
        done += [self.hyperreduction_data.method.value.upper()] if self.hyperreduction_data is not None else []
        return f"ROM({self.problem_type}: {', '.join(done) or 'no snapshots yet'})"

    # ------------------------------------------------------------ keeping problems apart
    @contextlib.contextmanager
    def _private_modules(self):
        """Work inside the problem folder, with that folder's own ``domain``, ``params``, ... modules."""
        if self._folder is None:
            yield
            return
        own = {p.stem for p in self._folder.glob("*.py")}
        own |= {p.name for p in self._folder.iterdir() if (p / "__init__.py").is_file()}

        def take():
            return {n: sys.modules.pop(n) for n in list(sys.modules) if n.partition(".")[0] in own}

        others, here, path = take(), os.getcwd(), str(self._folder)
        sys.modules.update(self._modules)
        sys.path.insert(0, path)
        os.chdir(self._folder)
        try:
            yield
        finally:
            os.chdir(here)
            if path in sys.path:
                sys.path.remove(path)
            self._modules = take()
            sys.modules.update(others)

    @contextlib.contextmanager
    def _active(self):
        """Let the core find this problem for the duration of one call."""
        master = self._master
        with _LOCK, self._private_modules():
            old = master.PROBLEM, master.PROBLEM_DIR
            master.PROBLEM, master.PROBLEM_DIR = self._name, self._folder or Path.cwd()
            master.PROBLEM_REGISTRY[self._name] = self._make
            try:
                yield master
            finally:
                master.PROBLEM_REGISTRY.pop(self._name, None)
                master.PROBLEM, master.PROBLEM_DIR = old

    def _load_folder_problem(self):
        """Import ``problem_def.py`` and return its problem class."""
        from skrom.problem_classes import masterclass as master

        name, registry = self._folder.name, master.PROBLEM_REGISTRY
        with _LOCK, self._private_modules():
            importlib.invalidate_caches()
            master._unify_masterclass_module_aliases()
            before = dict(registry)
            registry.pop(name, None)
            module_name = f"_skrom_easy_problem_def_{next(_COUNTER)}"
            spec = importlib.util.spec_from_file_location(module_name, self._folder / "problem_def.py")
            module = importlib.util.module_from_spec(spec)
            sys.modules[module_name] = module
            try:
                spec.loader.exec_module(module)
                master._auto_register_problem_from_module(module, name)
                problem = registry.get(name)
            finally:
                registry.clear()
                registry.update(before)
        if problem is None:
            raise ValueError(f"{self._folder / 'problem_def.py'} does not define exactly one Problem class. "
                             "Decorate the class with @register_problem(PROBLEM_NAME).")
        return problem

    # ------------------------------------------------------------ state
    def _clear_snapshots(self):
        self.snapshots = self.training_parameters = self.test_parameters = None
        self._simulation, self._full_solutions, self._svd, self._reuse = None, {}, None, False
        self._clear_basis()

    def _clear_basis(self):
        self.reference = self.singular_values = self.basis = self.n_modes = None
        self.hyperreduction_data = self._galerkin = self._hyper = None

    def _need(self, what, step):
        if getattr(self, what) is None:
            raise RuntimeError(f"No {what} yet. Call {step}() first.")

    # ------------------------------------------------------------ full model
    def _start_simulation(self, n_samples, sampling, seed):
        """Create the core's offline object with the training cases first, then the test cases."""
        with self._active() as master:
            values, ranges, train, test = self._make().parameters(n_samples)
            values = np.asarray(values, dtype=float).reshape(len(values), -1)
            train, test = np.asarray(train, dtype=bool), np.asarray(test, dtype=bool)
            ranges = [tuple(map(float, r)) for r in np.asarray(ranges, dtype=float).reshape(-1, 2)]
            tests = values[test]
            training = values[train] if sampling is None else _sample(sampling, n_samples, ranges, seed)
            if isinstance(sampling, str) and sampling != "uniform":
                attempt = 0                          # the problem may draw its test cases from the same seed
                while _shared(tests, training, ranges).any() and attempt < 20:
                    attempt += 1
                    new_seed = int(np.random.SeedSequence([seed, attempt]).generate_state(1)[0])
                    training = _sample(sampling, n_samples, ranges, new_seed)
            shared = _shared(tests, training, ranges)
            if shared.any():
                warnings.warn(f"{shared.sum()} of {len(tests)} test cases are also training cases. They are left out "
                              "of the test set.", stacklevel=3)
                tests = tests[~shared]
            values = np.vstack([training, tests])
            train = np.arange(len(values)) < len(training)
            self._simulation = master.fom_simulation(len(training), sampling=(values, ranges, train, ~train))
        self.training_parameters, self.test_parameters = values[train], values[~train]

    def _full_solve(self, mu, index=None, reuse=False):
        """Return ``(solution, seconds, eigenvalue)``; each parameter value is solved once."""
        mu = np.atleast_1d(np.asarray(mu, dtype=float)).ravel()
        key = mu.tobytes()
        if key in self._full_solutions:
            return self._full_solutions[key]
        sim = self._simulation
        with self._active():
            if index is not None and reuse:
                solution, seconds, _ = sim.solve_with_checkpoint(mu, index=index)
            else:
                masks = sim.train_mask, sim.test_mask
                if index is None:                          # an extra case: neither a training nor a test run
                    index = len(sim.param_list)
                    sim.train_mask, sim.test_mask = (np.append(m, False) for m in masks)
                sim.cur_itr = index
                try:
                    start = time.perf_counter()
                    solution = sim.fom_solver(cls=sim, param=mu)
                    seconds = time.perf_counter() - start
                finally:
                    sim.train_mask, sim.test_mask = masks
        self._check_solution(solution)
        result = np.array(solution, dtype=float), seconds, _last(sim, _EIGEN_FOM)
        self._full_solutions[key] = result
        return result

    def _check_solution(self, solution):
        if isinstance(solution, (tuple, list)):
            raise ValueError("fom_solver returned several fields. ROM handles one field; use the standard "
                             "fom_simulation / rom_simulation workflow for this problem.")
        if np.ndim(solution) != self._type.ndim:
            raise ValueError(f"problem_type={self.problem_type!r} expects {self._type.returns}, but fom_solver "
                             f"returned shape {np.shape(solution)}.")

    def generate_snapshots(self, n_samples=20, *, sampling=None, seed=0, reuse=False, show_progress=True):
        """Solve the full model at the training parameters.

        TL;DR
        -----
        The training solves run once here. The test cases are solved later, by
        :meth:`validate`.

        Parameters
        ----------
        n_samples : int
            Passed to the problem's ``parameters`` method.
        sampling : {"uniform", "random", "sobol", "latin"} or array_like, optional
            Replace the problem's own training values: ``n_samples`` values of the
            named design in the problem's parameter range, or your own values, one
            row per case. ``"uniform"`` needs a single parameter.
        seed : int
            Seed of ``"random"``, ``"sobol"`` and ``"latin"``. If the design shares
            a value with the problem's test cases, it is drawn again from a seed
            derived from this one, so the result is still reproducible.
        reuse : bool
            Keep every solution in the folder's ``ckpt/`` and load the ones already
            there. A stored solution is not solved again after the physics changes,
            so leave this off while editing the problem.

        Notes
        -----
        Training and test cases never overlap. A test case that equals a fixed
        training value (the problem's own, ``"uniform"`` or yours) is left out of
        the test set, with a warning.
        """
        if reuse and self._folder is None:
            raise ValueError("reuse=True needs a problem folder; open one with ROM.from_directory.")
        self._clear_snapshots()
        try:
            self._start_simulation(n_samples, sampling, seed)
            n, solutions = len(self.training_parameters), []
            start = shown = time.perf_counter()
            for i, mu in enumerate(self.training_parameters):
                solutions.append(self._full_solve(mu, index=i, reuse=reuse)[0])
                if show_progress and i + 1 < n and time.perf_counter() - shown > 5:
                    shown = time.perf_counter()
                    print(f"{i + 1} of {n} training solves done", flush=True)
            self._reuse = reuse
            self.snapshots = np.asarray(solutions)
            if show_progress:
                print(f"{n} training solves done in {time.perf_counter() - start:.1f} s")
        except BaseException:
            self._clear_snapshots()
            raise
        return self

    def solve_fom(self, *mu):
        """Solve the full model for one parameter value, e.g. ``solve_fom(4.0)`` or ``solve_fom(1.0, 0.3)``."""
        if self._simulation is None:
            self._start_simulation(1, None, 0)
            self._full_solve(self.training_parameters[0], index=0)       # the first run assembles the operators
            self.training_parameters = self.test_parameters = None
        return self._full_solve(_parameter(mu))[0].copy()

    # ------------------------------------------------------------ basis
    def build_basis(self, *, n_modes=None, tolerance=1e-6):
        """Subtract the reference from the snapshots and run POD.

        TL;DR
        -----
        Choose the size with ``tolerance`` or fix it with ``n_modes``. Call it
        again for another size; the training solves are not repeated.

        Notes
        -----
        The reference is the mean solution for steady problems, the initial state
        for time-dependent ones, and zero for eigenvalue problems. ``tolerance``
        is the one of ``svd_mode_selector``.
        """
        from skrom.utils.reduced_basis.svd import (
            _mode_count_from_decay,
            _relative_reconstruction_error,
            svd_mode_selector,
        )

        self._need("snapshots", "generate_snapshots")
        reference = self._type.reference(self.snapshots)
        if self._svd is None:
            rows = (self.snapshots - reference).reshape(-1, self.snapshots.shape[-1])
            _, modes, values = svd_mode_selector(rows, return_singular_values=True)
            self._svd = modes, np.asarray(values)
        modes, values = self._svd
        if n_modes is None:
            n_modes = _mode_count_from_decay(_relative_reconstruction_error(values), tolerance)
        if not 1 <= int(n_modes) <= modes.shape[1]:
            raise ValueError(f"n_modes must be between 1 and {modes.shape[1]} for these snapshots; got {n_modes}.")
        self._clear_basis()
        self.reference, self.singular_values = reference, values
        self.n_modes = int(n_modes)
        self.basis = np.array(modes[:, :self.n_modes])
        self._galerkin = self._reduced_model()
        return self

    def _reduced_model(self, data=None):
        """The core's online object for this basis, given the snapshots from memory instead of ``ROM_data``."""
        from skrom.workflow.online import RomQuery

        sim, n = self._simulation, len(self.snapshots)
        stored = {k: v for k, v in vars(sim).items() if k not in sim._baseline_attrs and not k.startswith("_")}
        stored.update(
            fos_solutions=self.snapshots, param_list=self.training_parameters, train_ref=self.reference,
            fos_time=np.array([self._full_solve(mu)[1] for mu in self.training_parameters]),
            train_mask=np.ones(n, dtype=bool), test_mask=np.zeros(n, dtype=bool),
        )

        def from_memory(target, _directory=None):
            for name, value in stored.items():
                setattr(target, name, np.asanyarray(value))        # what np.savez / np.load would return

        with self._active() as master:
            load, master.load_rom_data = master.load_rom_data, from_memory
            try:
                query = RomQuery(master, self.basis, self.reference, hyper_data=data)
            finally:
                master.load_rom_data = load
        query.quiet = False
        if self._per_case_reference:
            query.rom.test_ref = np.broadcast_to(self.reference, (1_000_000, 1, self.reference.size))
        return query

    # ------------------------------------------------------------ hyper-reduction
    def available_hyperreduction(self):
        """Names of the hyper-reduction methods this problem has a solver for."""
        return [m for m in ("ECSW", "ECM", "DEIM", "GNAT") if self._has_hyper_solver(m.lower())]

    def _has_hyper_solver(self, method):
        with self._active():
            solver = getattr(self._make(), f"hyper_rom_solver_{method}", None)
            if not callable(solver):
                return False
            try:
                inspect.signature(solver).bind(cls=None, param=None)
            except TypeError:
                try:
                    inspect.signature(solver).bind(None, None)
                except TypeError:
                    return False
            code = getattr(inspect.unwrap(getattr(solver, "__func__", solver)), "__code__", None)
            if code is not None and "NotImplementedError" in code.co_names:
                with contextlib.redirect_stdout(io.StringIO()):
                    try:
                        solver(None, None)
                    except NotImplementedError:
                        return False
                    except Exception:
                        pass
            return True

    def hyperreduce(self, method, *, state_scales=(1.0,), stride=1, **options):
        """Train a hyper-reduced model on top of the basis.

        TL;DR
        -----
        ``method`` is ``"ECSW"``, ``"ECM"``, ``"DEIM"`` or ``"GNAT"``. The problem
        needs the matching ``hyper_rom_solver_*``; see
        :meth:`available_hyperreduction`.

        Parameters
        ----------
        state_scales : sequence of float
            ECSW and ECM on steady problems: also train on the snapshots with their
            distance from the reference scaled by these factors.
        stride : int
            ECSW and ECM on time-dependent problems: use every ``stride``-th step.
        **options
            Passed to ``train_hyperreduction``, for example ``n_modes`` and
            ``n_samples`` (GNAT), ``selection="sopt"`` (DEIM) or ``tol`` (ECM).

        Notes
        -----
        ``solve_rom`` and ``validate`` use the hyper-reduced model from now on.
        Pass ``hyperreduced=False`` to them for the model without it.
        """
        from skrom.rom.hyperreduction import normalize_hyperreduction_method, train_hyperreduction

        self._need("basis", "build_basis")
        method = normalize_hyperreduction_method(method).value
        if not self._has_hyper_solver(method):
            raise ValueError(f"This problem has no {method.upper()} solver (hyper_rom_solver_{method}). "
                             f"Available: {', '.join(self.available_hyperreduction()) or 'none'}.")
        with self._active():
            matrix, defaults = self._training_matrix(method, state_scales, stride)
            data = train_hyperreduction(method, matrix, **{**defaults, **options})
        self._hyper = self._reduced_model(data)
        self.hyperreduction_data = data
        return self

    def _training_matrix(self, method, state_scales, stride):
        from skrom.fom.fem_utils import load_domain
        from skrom.rom.hyperreduction import collect_hyperreduction_snapshots
        from skrom.rom.linear_form_rom import LinearFormROM
        from skrom.rom.nonlinear_form_rom import NonlinearFormROM
        from skrom.rom.rom_utils import compute_nonlinear_snapshots, reconstruct_solution

        problem = self._make()
        domain = problem.domain()
        basis, V, params = domain["basis"], self.basis, self.training_parameters
        free = domain.get("free_dofs", getattr(self._simulation, "free_dofs", None))
        if free is None:
            raise ValueError("Hyper-reduction needs 'free_dofs' in the dictionary that domain() returns.")
        free = np.asarray(free, dtype=int)

        if method == "gnat":
            residuals = getattr(self._simulation, "gnat_residual_snapshots", None)
            if not residuals:
                raise ValueError("GNAT needs the Newton residuals of the training runs: fom_solver must append them "
                                 "to cls.gnat_residual_snapshots.")
            return (collect_hyperreduction_snapshots("gnat", residuals),
                    {"basis": basis, "free_dofs": free, "normalize_snapshots": True})
        if method == "deim":
            if not hasattr(problem, "fom_rhs"):
                raise ValueError("DEIM needs the problem's nonlinear term: a method fom_rhs(u, param).")
            load_domain(problem)
            matrix = compute_nonlinear_snapshots(problem.fom_rhs, self.snapshots, params)[:, free]
            return matrix, {"basis": basis, "reduced_basis": V[free], "free_dofs": free}

        if hasattr(problem, "hyper_training_blocks"):
            blocks = problem.hyper_training_blocks(method, V, self.reference, self.snapshots, params, stride=stride)
            matrix = np.vstack(list(blocks))
        else:
            if not hasattr(problem, "assemble_kwargs"):
                raise ValueError(f"{method.upper()} needs a method assemble_kwargs(u, param) on the problem: the "
                                 "fields its residual form reads.")
            form, keywords = problem.linear_forms()[0], problem.assemble_kwargs
            if type(form).__name__ == "NonlinearForm":
                residual = NonlinearFormROM(form, basis, V, free)
            else:
                residual = LinearFormROM(form, basis, V, free_dofs=free)
            extra = {}
            if "global_mask" in domain and "global_mask" not in keywords(self.reference, params[0]):
                extra["extra_kwargs"] = {"global_mask": domain["global_mask"]}
            centred = self.snapshots - self.reference
            matrix = collect_hyperreduction_snapshots(
                method, np.concatenate([s * centred for s in state_scales]), self.reference, V, reconstruct_solution,
                residual, np.tile(params, (len(state_scales), 1)), keywords, **extra)
        if method == "ecsw":
            return matrix, {"svd": True, "n_components": None, "const_tol": 1e-8, "zero_tol": 1e-8, "plot": False,
                            "verbosity": 0}
        return matrix, {"n_elements": basis.nelems, "n_gauss_points": basis.dx.shape[1], "tol": 1e-8, "plot": False,
                        "verbose": False}

    # ------------------------------------------------------------ reduced model
    def _query(self, hyperreduced):
        self._need("basis", "build_basis")
        if hyperreduced and self._hyper is None:
            raise RuntimeError("No hyper-reduced model yet. Call hyperreduce(method=...) first.")
        use = self._hyper is not None if hyperreduced is None else hyperreduced
        return self._hyper if use else self._galerkin

    def _reduced_solve(self, query, mu, full_field=True):
        """Return ``(solution, seconds, eigenvalue)``. The first run projects the operators and is not timed."""
        mu = np.atleast_1d(np.asarray(mu, dtype=float)).ravel()
        with self._active():
            if query._rom_itr == 0:
                query.rom_solve(mu)
            start = time.perf_counter()
            u, _ = query.rom_solve(mu, full_order=full_field)
            seconds = time.perf_counter() - start
        shape = self.snapshots.shape[1:]
        if full_field and u.shape != shape and u.T.shape == shape:
            u = u.T
        return np.array(u, dtype=float), seconds, _last(query.rom, _EIGEN_ROM)

    def solve_rom(self, *mu, hyperreduced=None, full_field=True):
        """Solve the reduced model for one parameter value, e.g. ``solve_rom(4.0)``.

        TL;DR
        -----
        Returns the full field. ``full_field=False`` returns the reduced
        coordinates instead. A warning is given outside the parameter range.
        """
        from skrom.workflow.online import ParameterDomain

        query, mu = self._query(hyperreduced), _parameter(mu)
        if not ParameterDomain(self._simulation.param_range).contains(mu)[0]:
            ranges = ", ".join(f"[{low:g}, {high:g}]" for low, high in self._simulation.param_range)
            warnings.warn(f"mu = {mu.tolist()} is outside the parameter range {ranges}: the reduced model is "
                          "extrapolating.", stacklevel=2)
        return self._reduced_solve(query, mu, full_field)[0]

    def validate(self, parameters=None, *, hyperreduced=None):
        """Compare the reduced model with full solutions and return a :class:`ValidationReport`.

        TL;DR
        -----
        Uses the problem's own test cases unless ``parameters`` is given, one
        entry or row per case. Full solutions are kept, so checking another basis
        size does not solve them again.
        """
        query = self._query(hyperreduced)
        n_parameters, tests = self.training_parameters.shape[1], None
        if parameters is None:
            tests = parameters = self.test_parameters
            if len(parameters) == 0:
                raise ValueError("There are no test cases apart from the training cases; "
                                 "pass validate(parameters=[...]).")
        parameters = np.asarray(parameters, dtype=float).reshape(-1, n_parameters)
        errors, eigen, full_time, reduced_time = [], [], [], []
        for i, mu in enumerate(parameters):
            index = None if tests is None else len(self.training_parameters) + i
            u, seconds, value = self._full_solve(mu, index=index, reuse=self._reuse)
            v, reduced_seconds, reduced_value = self._reduced_solve(query, mu)
            if self.problem_type == "eigenvalue" and np.vdot(u, v) < 0:
                v = -v                                                    # the sign of a mode shape is arbitrary
            scale = np.linalg.norm(u)
            errors.append(np.linalg.norm(u - v) / scale if scale > 0 else np.linalg.norm(v))
            full_time.append(seconds)
            reduced_time.append(reduced_seconds)
            if value is not None and reduced_value is not None:
                eigen.append(abs(reduced_value - value) / abs(value))
        use_eigen = self.problem_type == "eigenvalue" and len(eigen) == len(errors)
        label = "Reduced model" if query is self._galerkin else (
            f"{self.hyperreduction_data.method.value.upper()} model")
        trained = _shared(parameters, self.training_parameters, self._simulation.param_range)
        return ValidationReport(label, self.n_modes, parameters, errors, full_time, reduced_time,
                                eigen if use_eigen else None, int(trained.sum()))


# ---------------------------------------------------------------- helpers
def _parameter(mu):
    """``(4.0,)``, ``(1.0, 0.3)`` or ``([1.0, 0.3],)`` as one parameter vector."""
    if not mu:
        raise TypeError("Give the parameter value, e.g. solve_rom(4.0).")
    return np.atleast_1d(np.asarray(mu[0] if len(mu) == 1 else mu, dtype=float)).ravel()


def _last(target, names):
    """Last entry of the first list in ``names`` that the solver has filled."""
    for name in names:
        values = getattr(target, name, None)
        if values is not None and len(values):
            return float(np.ravel(values[-1])[0])
    return None


def _shared(cases, training, ranges):
    """Mark the ``cases`` that equal a training case, up to rounding, in every parameter."""
    cases, training = np.asarray(cases, dtype=float), np.asarray(training, dtype=float)
    if not len(cases) or not len(training):
        return np.zeros(len(cases), dtype=bool)
    width = np.ptp(np.asarray(ranges, dtype=float).reshape(-1, 2), axis=1)
    distance = np.abs(cases[:, None] - training[None]) / np.where(width > 0, width, 1.0)
    return (distance.max(axis=2) < 1e-10).any(axis=1)


def _sample(sampling, n, ranges, seed):
    """Training parameters from a named design or from the user's own values."""
    from skrom.rom.rom_utils import generate_lhs, generate_sobol

    d = len(ranges)
    if not isinstance(sampling, str):
        return np.asarray(sampling, dtype=float).reshape(-1, d)
    if sampling == "uniform":
        if d != 1:
            raise ValueError(f"sampling='uniform' is for one parameter; this problem has {d}. "
                             "Use 'sobol', 'latin' or 'random', or pass your own values.")
        return np.linspace(*ranges[0], n)[:, None]
    if sampling == "random":
        low, high = np.transpose(ranges)
        return np.random.default_rng(seed).uniform(low, high, (n, d))
    if sampling in ("sobol", "latin"):
        return np.asarray((generate_sobol if sampling == "sobol" else generate_lhs)(d, n, ranges, seed=seed))
    raise ValueError(f"sampling must be 'uniform', 'random', 'sobol', 'latin' or an array; got {sampling!r}.")
