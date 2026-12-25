"""Reduced-order modeling workflow.

TL;DR
-----
This module registers problem classes and runs full-order, reduced-order, and hyper-reduced simulations.

Notes
-----
It provides the base problem interface, problem lookup helpers, checkpoint handling, offline FOM snapshots, and online ROM or hyper-ROM evaluation paths.
"""

from pathlib import Path
import hashlib
import inspect
import importlib.util
import json
import numpy as np
import os
import re
import sys
import tempfile
import time
import warnings
from abc import ABC, abstractmethod
from typing import Tuple, Dict, Type
from skrom.fom.fem_utils import unwrap_attr
from skrom.problem_classes._modules import forget_other_problem_modules
from skrom.workflow import hooks as _hooks
from skrom.workflow._progress import progress_line, sample_detail, sample_subset
from skrom.rom.hyperreduction import (
    HyperReductionData,
    HyperReductionMethod,
    _apply_legacy_hyperreduction_data,
    require_hyperreduction_data,
)
from skrom.rom.rom_utils import (
    cache_rom_result,
    load_rom_data,
    reconstruct_solution,
    rom_data_gen,
)


# -------------------------------------------------------------
# WINDOWS-SAFE FILE HELPERS
# -------------------------------------------------------------
def _win_long_path(path):
    """Return a Windows extended-length path when running on Windows.
    
    TL;DR
    -----
    Return a Windows extended-length path when running on Windows.
    
    Notes
    -----
    This avoids FileNotFoundError/OSError caused by long OneDrive/project paths
    during checkpoint writes. On non-Windows systems, it returns the normal
    absolute path string.
    """
    path_str = os.path.abspath(os.fspath(path))
    if os.name != "nt":
        return path_str
    if path_str.startswith("\\\\?\\"):
        return path_str
    if path_str.startswith("\\\\"):
        return "\\\\?\\UNC\\" + path_str[2:]
    return "\\\\?\\" + path_str


# -------------------------------------------------------------
# PROBLEM DETECTION
# -------------------------------------------------------------
cwd = Path.cwd()
if cwd.name.startswith("problem_"):
    PROBLEM = cwd.name
    PROBLEM_DIR = cwd
else:
    PROBLEM = None
    PROBLEM_DIR = None


def _require_problem_context() -> tuple[str, Path]:
    """Return the active problem context or raise when a workflow needs it."""
    if PROBLEM is None or PROBLEM_DIR is None:
        raise ValueError(
            "Run the workflow from a directory named 'problem_X', where X can "
            "be a number or string."
        )
    return PROBLEM, PROBLEM_DIR


# -------------------------------------------------------------
# PROBLEM REGISTRY AND INTERFACE
# -------------------------------------------------------------
class Problem(ABC):
    """Interface for parameterized problems used by the ROM workflow.
    
    TL;DR
    -----
    Interface for parameterized problems used by the ROM workflow.
    
    Notes
    -----
    The class defines the required methods for:
    - mesh and basis setup
    - affine components of bilinear and linear forms
    - parameter-dependent coefficient evaluation
    - sampling of the parameter space
    - full-order and reduced-order solvers
    - hyper-reduced solvers based on DEIM/S-OPT, GNAT, ECSW, and ECM
    """
    @abstractmethod
    def domain(self):
        """Return geometry and FEM bases.
        
        TL;DR
        -----
        Return geometry and FEM bases.
        """
        pass

    @abstractmethod
    def bilinear_forms(self):
        """Return affine bilinear form components.
        
        TL;DR
        -----
        Return affine bilinear form components.
        """
        pass

    @abstractmethod
    def linear_forms(self):
        """Return affine linear form components.
        
        TL;DR
        -----
        Return affine linear form components.
        """
        pass

    @abstractmethod
    def properties(self):
        """Return function to compute parameter-dependent coefficients.
        
        TL;DR
        -----
        Return function to compute parameter-dependent coefficients.
        """
        pass

    @abstractmethod
    def parameters(self, n_samples):
        """Generate sampling of parameter space.
        
        TL;DR
        -----
        Generate sampling of parameter space.

        Notes
        -----
        Called as ``parameters(n)``. Returns
        ``(param_list, param_ranges, train_mask, test_mask)``.
        """
        pass

    @abstractmethod
    def fom_solver(self, cls, param):
        """Solve full-order FEM system for given parameters.
        
        TL;DR
        -----
        Solve full-order FEM system for given parameters.

        Notes
        -----
        Called as ``fom_solver(cls=..., param=...)``; ``cls`` is the workflow
        instance and ``param`` one parameter vector.
        """
        pass

    @abstractmethod
    def rom_solver(self, cls, param):
        """Solve reduced-order model for given parameters.
        
        TL;DR
        -----
        Solve reduced-order model for given parameters.
        """
        pass

    def hyper_rom_solver_deim(self, cls, param):
        """Solve DEIM-based hyper-reduced system for given parameters.
        
        TL;DR
        -----
        Solve DEIM-based hyper-reduced system for given parameters.

        Notes
        -----
        Optional: a problem that does not use DEIM need not define it.
        """
        raise NotImplementedError(
            "This problem does not define hyper_rom_solver_deim(...)."
        )

    def hyper_rom_solver_ecsw(self, cls, param):
        """Solve ECSW-based hyper-reduced system for given parameters.
        
        TL;DR
        -----
        Solve ECSW-based hyper-reduced system for given parameters.

        Notes
        -----
        Optional: a problem that does not use ECSW need not define it.
        """
        raise NotImplementedError(
            "This problem does not define hyper_rom_solver_ecsw(...)."
        )

    def hyper_rom_solver_ecm(self, cls, param):
        """Solve ECM-based hyper-reduced system for given parameters.
        
        TL;DR
        -----
        Solve ECM-based hyper-reduced system for given parameters.

        Notes
        -----
        Optional: a problem that does not use ECM need not define it.
        """
        raise NotImplementedError(
            "This problem does not define hyper_rom_solver_ecm(...)."
        )

    def hyper_rom_solver_gnat(self, cls, param):
        """Optionally solve a GNAT minimum-residual hyper-ROM.

        GNAT remains optional so existing registered problem classes do not
        become abstract when the algorithm is added to scikit-rom.
        """
        raise NotImplementedError(
            "This problem does not define hyper_rom_solver_gnat(...)."
        )


# Decorator to register problem classes by name
PROBLEM_REGISTRY: Dict[str, Type[Problem]] = {}


def _unify_masterclass_module_aliases() -> None:
    """Ensure all imports of this file share the same module object.
    
    TL;DR
    -----
    Ensure all imports of this file share the same module object.
    
    Notes
    -----
    This prevents two independent registries when the same file is imported as
    both ``masterclass`` and ``skrom.problem_classes.masterclass``.
    """
    current_module = sys.modules[__name__]
    for alias in ("skrom.problem_classes.masterclass", "masterclass"):
        if sys.modules.get(alias) is not current_module:
            sys.modules[alias] = current_module


def register_problem(name: str):
    """Register a problem class under a string key.
    
    TL;DR
    -----
    Register a problem class under a string key.
    
    Parameters
    ----------
    name : str
        Registry key for the problem class.
    
    Returns
    -------
    deco : callable
        Decorator that adds the class to ``PROBLEM_REGISTRY`` and returns it.
    
    Notes
    -----
    The registry supports dynamic selection of a problem class based on the
    working directory name.
    """
    def deco(cls: Type[Problem]) -> Type[Problem]:
        """Register the decorated problem class.
        
        TL;DR
        -----
        Register the decorated problem class.
        
        
        Notes
        -----
        The surrounding register function returns this decorator to store the class in the registry.
        """
        PROBLEM_REGISTRY[name] = cls
        return cls
    return deco


def _auto_register_problem_from_module(module, name: str) -> None:
    """Fallback registration for a local ``problem_def.py`` that defines one
    concrete problem class but does not explicitly register it.
    
    TL;DR
    -----
    Fallback registration for a local ``problem_def.py`` that defines one.
    """
    if name in PROBLEM_REGISTRY:
        return

    required_methods = (
        "domain",
        "bilinear_forms",
        "linear_forms",
        "properties",
        "parameters",
        "fom_solver",
        "rom_solver",
        "hyper_rom_solver_deim",
        "hyper_rom_solver_ecsw",
        "hyper_rom_solver_ecm",
    )

    candidates = []
    for obj in module.__dict__.values():
        if not inspect.isclass(obj) or obj is Problem:
            continue

        is_problem_subclass = False
        try:
            is_problem_subclass = issubclass(obj, Problem)
        except TypeError:
            is_problem_subclass = False

        has_problem_methods = all(callable(getattr(obj, m, None)) for m in required_methods)

        if (is_problem_subclass or has_problem_methods) and not inspect.isabstract(obj):
            candidates.append(obj)

    unique_candidates = []
    for cls in candidates:
        if cls not in unique_candidates:
            unique_candidates.append(cls)

    if len(unique_candidates) == 1:
        PROBLEM_REGISTRY[name] = unique_candidates[0]


def _warn_if_folder_changed(name: str) -> None:
    """Warn when the session has moved to another problem folder since this module was imported."""
    here = Path.cwd()
    if (
        PROBLEM_DIR is not None
        and name == PROBLEM
        and here != PROBLEM_DIR
        and here.name.startswith("problem_")
        and here.name != PROBLEM
    ):
        warnings.warn(
            f"The working folder is '{here.name}', but this session was started for '{PROBLEM}' and still uses "
            "that problem. Restart Python in the new folder, or open it with skrom.easy.ROM.from_directory.",
            stacklevel=3,
        )


def _load_local_problem_module() -> None:
    """Import the local ``problem_def.py`` file for the active problem folder.
    
    TL;DR
    -----
    Import the local ``problem_def.py`` file for the active problem folder.
    
    Notes
    -----
    Importing this module executes the ``@register_problem(...)`` decorator
    inside the problem definition. This populates ``PROBLEM_REGISTRY`` before
    ``get_problem`` tries to instantiate the selected problem.
    """
    _unify_masterclass_module_aliases()

    problem_name, problem_dir_path = _require_problem_context()
    problem_file = problem_dir_path / "problem_def.py"

    if not problem_file.exists():
        return

    problem_dir = str(problem_dir_path)
    if problem_dir in sys.path:
        sys.path.remove(problem_dir)
    sys.path.insert(0, problem_dir)          # first, so this folder's modules win over another problem's
    forget_other_problem_modules(problem_dir_path)

    module_name = f"_skrom_local_problem_def_{problem_name}"
    spec = importlib.util.spec_from_file_location(module_name, problem_file)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not create an import specification for '{problem_file}'.")

    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module

    try:
        spec.loader.exec_module(module)
    except Exception as exc:
        raise ImportError(
            f"Could not import local problem definition from '{problem_file}'. "
            "Check problem_def.py for import errors and make sure it uses "
            f"@register_problem('{problem_name}')."
        ) from exc

    _auto_register_problem_from_module(module, problem_name)


def get_problem(name: str) -> Problem:
    """Instantiate a registered problem class.
    
    TL;DR
    -----
    Instantiate a registered problem class.
    
    Parameters
    ----------
    name : str
        Registry key used in ``PROBLEM_REGISTRY``.
    
    Returns
    -------
    problem_instance : Problem
        Instance of the registered class.
    
    Raises
    ------
    ValueError
        If ``name`` is not present in the registry.
    """
    if name is None:
        name, _ = _require_problem_context()

    _warn_if_folder_changed(name)
    if name not in PROBLEM_REGISTRY:
        _load_local_problem_module()

    try:
        return PROBLEM_REGISTRY[name]()
    except KeyError:
        raise ValueError(
            f"Unknown problem '{name}'. Available problems: {list(PROBLEM_REGISTRY.keys())}. "
            f"A local problem_def.py was checked in '{PROBLEM_DIR}'. Make sure the problem "
            f"class is decorated with @register_problem('{name}')."
        )


def assign_properties(prob: Problem) -> Tuple:
    """Collect callable handles from a problem instance.
    
    TL;DR
    -----
    Collect callable handles from a problem instance.
    
    Parameters
    ----------
    prob : Problem
        Problem instance.
    
    Returns
    -------
    properties : tuple
        Tuple with:
        (parameters, bilinear_forms, linear_forms, domain, properties,
        fom_solver, rom_solver, hyper_deim_solver, hyper_ecsw_solver,
        hyper_ecm_solver).
    """
    parameters        = prob.parameters
    a                 = prob.bilinear_forms()
    l                 = prob.linear_forms()
    domain_           = prob.domain
    properties        = prob.properties()
    fom_solver        = prob.fom_solver
    rom_solver        = prob.rom_solver
    hyper_deim_solver = prob.hyper_rom_solver_deim
    hyper_ecsw_solver = prob.hyper_rom_solver_ecsw
    hyper_ecm_solver  = prob.hyper_rom_solver_ecm

    return (
        parameters, a, l, domain_, properties,
        fom_solver,
        rom_solver,
        hyper_deim_solver,
        hyper_ecsw_solver,
        hyper_ecm_solver,
    )


def _training_reference_from_snapshots(snapshots, train_mask):
    """Return the default centering reference for saved FOM snapshots."""
    train_snapshots = np.asarray(snapshots)[train_mask]
    if train_snapshots.ndim >= 3:
        return np.array(train_snapshots[0, 0], copy=True)
    return np.mean(train_snapshots, axis=0)


# -------------------------------------------------------------
# OFFLINE SNAPSHOT GENERATION
# -------------------------------------------------------------
CKPT_FORMAT = 2   # 1: solution only; 2: plus the sample's side results (eigenvalues, GNAT residuals)


class _LegacyCheckpoint(Exception):
    """A checkpoint without the per-sample side results this solver produces."""


class fom_simulation:
    """Offline snapshot generation workflow.
    
    TL;DR
    -----
    Offline snapshot generation workflow.
    
    Notes
    -----
    The workflow:
    - draws parameter samples
    - runs full-order solves
    - stores solutions and solve times
    - computes a reference field for centering
    - saves outputs to a ROM_data directory
    
    Attributes
    ----------
    num_snapshots : int
        Number of parameter samples.
    param_list : array_like
        Parameter samples.
    fos_solutions : list of ndarray
        Full-order solutions for each parameter sample.
    fos_time : list of float
        Solve time for each full-order solve.
    train_ref : ndarray
        Reference field used to center training snapshots.
    """

    def __init__(self, num_snapshots: int = 32, *, sampling=None):
        """Initialize the offline workflow.
        
        TL;DR
        -----
        Initialize the offline workflow.
        
        Parameters
        ----------
        num_snapshots : int, optional
            Number of snapshots used in the offline run. Default is 32.
        sampling : tuple, optional
            Existing parameters, parameter ranges, and training and test masks.
        """
        # Bind prob methods
        prob = get_problem(PROBLEM)
        (
        self.parameters,
        self.bilinear_forms,
        self.linear_forms,
        self.domain,
        self.properties,
        self.fom_solver,
        *_
        ) = assign_properties(prob)
        self.checkpoint_version = getattr(prob, "checkpoint_version", None)   # part of every checkpoint key

        # Track attributes introduced by this class
        self._baseline_attrs = set(vars(self))

        # Load domain and basis
        data = self.domain()
        self.mesh  = data["mesh"]
        self.basis = data["basis"]

        if _hooks.has("after_mesh"):
            _hooks.run("after_mesh", mesh=self.mesh, basis=self.basis, problem=self)

        # Prepare parameter sampling
        self.num_snapshots = num_snapshots
        (
            self.param_list,
            self.param_range,
            self.train_mask,
            self.test_mask
        ) = self.parameters(num_snapshots) if sampling is None else sampling

        # Containers for solutions and timings
        self.fos_solutions = []
        self.fos_time      = []



    def _checkpoint_tools(self):
        """Per-mu checkpoint store in ckpt/ (keys: sha1 of mu bytes + checkpoint_version): path, save, load."""
        cur_dir = os.getcwd()
        # keep directory name short to reduce Windows path length risk
        ckpt_dir = Path(cur_dir) / "ckpt"
        ckpt_dir.mkdir(parents=True, exist_ok=True)

        # ---------- helpers ----------
        def _safe_token(s: str, maxlen: int) -> str:
            """Convert a value into a filesystem-safe text token.
            
            TL;DR
            -----
            Convert a value into a filesystem-safe text token.
            
            Parameters
            ----------
            s : object
                Value supplied as `s` for this helper.
            maxlen : object
                Value supplied as `maxlen` for this helper.
            
            
            """
            s = re.sub(r"\s+", "", s)
            s = re.sub(r"[^0-9A-Za-z,.\-+eE_]", "_", s)
            return s[:maxlen]

        def _problem_tag() -> str:
            """Build a stable text tag for a problem instance.
            
            TL;DR
            -----
            Build a stable text tag for a problem instance.
            
            
            """
            return (
                getattr(self, "PROBLEM_NAME", None)
                or getattr(self, "problem_name", None)
                or self.__class__.__name__
            )

        def _param_signature(param):
            """Returns:
            preview_token (short, human-readable),
            hash10 (stable),
            stored_param (array or string array for saving inside .npz)
            
            TL;DR
            -----
            Returns:.
            """
            try:
                arr = np.asarray(param, dtype=float).ravel()
                b = arr.tobytes()
                preview = ",".join(f"{x:.12g}" for x in arr[:6])
                if arr.size > 6:
                    preview += f",...n{arr.size}"
                stored = arr
            except Exception:
                js = json.dumps(param, sort_keys=True, default=str)
                b = js.encode("utf-8")
                preview = js
                stored = np.array([js], dtype="U")

            checkpoint_version = getattr(self, "checkpoint_version", None)
            if checkpoint_version is not None:
                b = b + b"\0" + str(checkpoint_version).encode("utf-8")
            h10 = hashlib.sha1(b).hexdigest()[:10]
            return preview, h10, stored

        def _ckpt_path(param) -> Path:
            """Build the checkpoint path for a parameter sample.
            
            TL;DR
            -----
            Build the checkpoint path for a parameter sample.
            
            Parameters
            ----------
            param : object
                Value supplied as `param` for this helper.
            
            
            """
            preview, h10, _ = _param_signature(param)
            prob = _safe_token(_problem_tag(), maxlen=20)

            # Keep preview very short; uniqueness comes from hash
            preview = _safe_token(preview, maxlen=30)

            # Option 1: slightly descriptive
            name1 = f"fos_{prob}_p{preview}_h{h10}.npz"
            path1 = ckpt_dir / name1

            # Option 2: hash-only (short path fallback)
            name2 = f"fos_{prob}_h{h10}.npz"
            path2 = ckpt_dir / name2

            # Windows long path guard
            if os.name == "nt":
                # keep headroom below 260
                if len(str(path1)) >= 240:
                    return path2

            return path1

        def _atomic_save_npz(path: Path, payload: dict):
            # IMPORTANT: temp file must end with ".npz" because np.savez appends
            # the extension otherwise. Use a short temp prefix and Windows
            # extended-length paths to avoid failures in long OneDrive folders.
            """Save compressed NumPy data through an atomic file replacement.
            
            TL;DR
            -----
            Save compressed NumPy data through an atomic file replacement.
            
            Parameters
            ----------
            path : object
                Value supplied as `path` for this helper.
            payload : object
                Value supplied as `payload` for this helper.
            
            
            Notes
            -----
            The temporary file is moved into place so incomplete writes are less likely to leave a broken checkpoint.
            """
            path = Path(path)
            path.parent.mkdir(parents=True, exist_ok=True)

            tmp_name = None
            fd = None
            try:
                fd, tmp_name = tempfile.mkstemp(
                    dir=_win_long_path(path.parent),
                    prefix="tmp_",
                    suffix=".npz",
                )
                os.close(fd)
                fd = None

                np.savez_compressed(tmp_name, **payload)
                os.replace(tmp_name, _win_long_path(path))  # atomic on same filesystem

            finally:
                if fd is not None:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
                if tmp_name is not None and os.path.exists(tmp_name):
                    try:
                        os.remove(tmp_name)
                    except OSError:
                        pass

        def _save_solution(path: Path, sol, param, elapsed: float, snap_index: int, side=None):
            """Save a computed solution to the checkpoint store.
            
            TL;DR
            -----
            Save a computed solution to the checkpoint store.
            
            Parameters
            ----------
            path : object
                Value supplied as `path` for this helper.
            sol : object
                Value supplied as `sol` for this helper.
            param : object
                Value supplied as `param` for this helper.
            elapsed : object
                Value supplied as `elapsed` for this helper.
            snap_index : object
                Value supplied as `snap_index` for this helper.
            
            
            """
            _, _, param_store = _param_signature(param)

            payload = {
                "snap_index": np.array([snap_index], dtype=np.int64),
                "solve_time": np.array([elapsed], dtype=float),
                "param": param_store,
            }

            if isinstance(sol, tuple):
                payload["nsol"] = np.array([len(sol)], dtype=np.int32)
                for j, x in enumerate(sol):
                    payload[f"sol{j}"] = np.asarray(x)
            else:
                payload["nsol"] = np.array([1], dtype=np.int32)
                payload["sol0"] = np.asarray(sol)
            payload["ckpt_format"] = np.array([CKPT_FORMAT], dtype=np.int32)   # 2: holds the sample's side results
            for name, rows in (side or {}).items():          # side results of this sample (eigenvalues, GNAT residuals)
                payload[f"side_{name}"] = np.asarray(rows, dtype=float)

            _atomic_save_npz(path, payload)

        def _load_solution(path: Path):
            """Load a computed solution from the checkpoint store.
            
            TL;DR
            -----
            Load a computed solution from the checkpoint store.
            
            Parameters
            ----------
            path : object
                Value supplied as `path` for this helper.
            
            
            """
            with np.load(path, allow_pickle=False) as data:
                nsol = int(data["nsol"][0]) if "nsol" in data.files else 1
                t = float(data["solve_time"][0]) if "solve_time" in data.files else np.nan
                if nsol == 1:
                    sol = data["sol0"]
                else:
                    sol = tuple(data[f"sol{j}"] for j in range(nsol))
                side = {k[5:]: np.array(data[k]) for k in data.files if k.startswith("side_")}
                side["__format__"] = int(data["ckpt_format"][0]) if "ckpt_format" in data.files else 1
            return sol, t, side

        return _ckpt_path, _save_solution, _load_solution

    # results a solver appends to ``cls`` during one solve, besides the solution it returns; they are kept in the
    # checkpoint of that sample and restored in sample order (a resumed or parallel run must not lose or misplace them)
    SIDE_RESULTS = ("eigenvalues_fom", "gnat_residual_snapshots")
    TRAIN_ONLY_SIDE = ("gnat_residual_snapshots",)      # collected for training runs only

    def _side_names(self):
        prob_extra = tuple(getattr(getattr(self.fom_solver, "__self__", None), "side_results", ()) or ())
        return tuple(dict.fromkeys(self.SIDE_RESULTS + prob_extra))

    def _solve_capturing(self, param):
        """fom_solver(param), plus {name: rows this solve appended to cls.<name>}."""
        before = {a: (id(getattr(self, a, None)), len(getattr(self, a, None) or [])) for a in self._side_names()}
        t0 = time.perf_counter()
        sol = self.fom_solver(cls=self, param=param)
        elapsed = time.perf_counter() - t0
        side = {}
        for a, (ident, n0) in before.items():
            cur = getattr(self, a, None)
            if cur is None:
                continue
            start = n0 if (id(cur) == ident and len(cur) >= n0) else 0     # the solver may reset the list (sample 0)
            if len(cur) > start:
                side[a] = list(cur[start:])
        return sol, elapsed, side

    def _has_side_results(self):
        """True once a solve of this problem has produced side results (eigenvalues, GNAT residuals)."""
        return any(getattr(self, a, None) is not None for a in self._side_names())

    def _is_legacy(self, side):
        """A checkpoint written before per-sample side results were stored, for a solver that produces them:
        loading it would silently drop this sample's side results, so it must be solved again."""
        return int(side.pop("__format__", 1)) < CKPT_FORMAT and self._has_side_results()

    def _restore_side(self, side, index):
        """Append a loaded sample's side results to cls, as its own solve would have."""
        train = np.asarray(getattr(self, "train_mask", []), bool)
        for a, rows in (side or {}).items():
            if a in self.TRAIN_ONLY_SIDE and not (index < train.size and train[index]):
                continue
            lst = getattr(self, a, None)
            if lst is None or index == 0:
                lst = []
                setattr(self, a, lst)
            lst.extend(np.asarray(r) if np.ndim(r) else float(r) for r in rows)

    def solve_with_checkpoint(self, param, *, index=0, force=False):
        """One full-order solve through the same checkpoint store as run_simulation.

        Returns ``(solution, seconds, loaded)``: a stored run for this mu (and this checkpoint_version) is
        loaded, not solved. The first load in a process still calls ``fom_solver`` once, as run_simulation
        does, so problem metadata that checkpoints do not hold (assembled operators) is rebuilt.
        """
        ckpt_path, save, load = self._checkpoint_tools()
        path = ckpt_path(param)
        self.cur_itr = index
        if path.exists() and not force:
            try:
                primed_now = not getattr(self, "_ckpt_primed", False)
                if primed_now:                                     # rebuild metadata; appends this sample's side results
                    sol_p, el_p, side_p = self._solve_capturing(param)
                    self._ckpt_primed = True
                sol, t, side = load(path)
                if self._is_legacy(side):                          # older checkpoint without this sample's side results
                    if primed_now:                                 # just solved it: rewrite the checkpoint from that solve
                        save(path, sol_p, param, el_p, snap_index=index, side=side_p)
                        return sol_p, el_p, False
                    raise _LegacyCheckpoint(path.name)
                if not primed_now:
                    self._restore_side(side, index)
                return sol, t, True
            except Exception:
                path.unlink(missing_ok=True)
        sol, elapsed, side = self._solve_capturing(param)
        self._ckpt_primed = True
        save(path, sol, param, elapsed, snap_index=index, side=side)
        return sol, elapsed, False

    def run_simulation(self, *, force: bool = False, before_save=None, show_progress: bool = True) -> None:
        """Run full-order solves and save offline outputs.
        
        TL;DR
        -----
        Run full-order solves and save offline outputs.
        
        Notes
        -----
        Adds:
        - per-sample checkpointing to .npz
        - resume: if checkpoint exists, load it and skip the solve
        - long-path-safe filenames (Windows): hash-first + fallback to hash-only
        - crash-safe writes (atomic replace)
        - corrupt checkpoint handling (recompute + overwrite)
        - optional forced recomputation while retaining crash-safe checkpoints
        - optional before_save callback before publishing the aggregate data
        - per-sample progress, controlled by show_progress
        """

        # reset in-memory containers (important when re-running in notebooks)
        self.fos_solutions = []
        self.fos_time = []

        cur_dir = os.getcwd()
        _ckpt_path, _save_solution, _load_solution = self._checkpoint_tools()
        legacy_upgraded = []
        total = len(self.param_list)

        # ---------- main loop ----------
        for i, param in enumerate(self.param_list):
            if show_progress:
                print(progress_line("FOM", i, total, f"starting sample {i + 1}, params={param}"), flush=True)
            self.cur_itr = i
            loaded = False

            path = _ckpt_path(param)

            if path.exists() and not force:
                try:
                    if i == 0:
                        # Rebuild problem metadata (e.g. affine operator blocks) that is not
                        # stored in per-solution checkpoints; this also appends sample 0's
                        # side results (eigenvalues, GNAT residuals).
                        sol0, el0, side0 = self._solve_capturing(param)
                    sol, t_saved, side = _load_solution(path)
                    if self._is_legacy(side):                    # written before side results were stored
                        if i == 0:
                            sol, t_saved = sol0, el0
                            _save_solution(path, sol0, param, el0, snap_index=i, side=side0)
                            legacy_upgraded.append(i)
                        else:
                            raise _LegacyCheckpoint(path.name)
                    else:
                        if i > 0:
                            self._restore_side(side, i)          # in sample order, for the right sample
                        loaded = True
                    self.fos_time.append(t_saved)
                except _LegacyCheckpoint:
                    sol, elapsed, side = self._solve_capturing(param)    # solve again; the new checkpoint keeps side results
                    self.fos_time.append(elapsed)
                    _save_solution(path, sol, param, elapsed, snap_index=i, side=side)
                    legacy_upgraded.append(i)
                except Exception:
                    # corrupt/partial file -> delete and recompute
                    try:
                        path.unlink(missing_ok=True)
                    except Exception:
                        pass

                    sol, elapsed, side = self._solve_capturing(param)
                    self.fos_time.append(elapsed)
                    _save_solution(path, sol, param, elapsed, snap_index=i, side=side)
            else:
                sol, elapsed, side = self._solve_capturing(param)
                self.fos_time.append(elapsed)
                _save_solution(path, sol, param, elapsed, snap_index=i, side=side)

            # store solution copy (in-memory)
            if isinstance(sol, tuple):
                self.fos_solutions.append(tuple(np.copy(x) for x in sol))
            else:
                self.fos_solutions.append(np.copy(sol))

            if show_progress:
                subset = sample_subset(self.train_mask, self.test_mask, i)
                detail = sample_detail(i, param, loaded, self.fos_time[-1], subset)
                print(progress_line("FOM", i + 1, total, detail), flush=True)

            if _hooks.has("after_snapshot"):
                _hooks.run("after_snapshot", index=i, param=param, solution=self.fos_solutions[-1],
                           seconds=self.fos_time[-1], problem=self)

        if legacy_upgraded:
            print(f"[checkpoints] {len(legacy_upgraded)} stored run(s) from an older version had no per-sample solver "
                  f"results (eigenvalues, GNAT residuals); solved again so none are lost")

        # ---------- convert + build centering reference ----------
        if len(self.fos_solutions) == 0:
            return

        first = self.fos_solutions[0]
        if isinstance(first, tuple):
            self.fos_solutions = np.array(self.fos_solutions, dtype=object)

            train_ids = np.where(self.train_mask)[0]
            ncomp = len(first)
            train_ref = []
            for j in range(ncomp):
                stack_j = np.stack([self.fos_solutions[k][j] for k in train_ids], axis=0)
                train_ref.append(_training_reference_from_snapshots(stack_j, np.ones(len(train_ids), dtype=bool)))
            self.train_ref = tuple(train_ref)
        else:
            self.fos_solutions = np.asarray(self.fos_solutions)
            self.train_ref = _training_reference_from_snapshots(
                self.fos_solutions,
                self.train_mask,
            )

        # ---------- Persist new attributes to disk ----------
        new = set(vars(self)) - self._baseline_attrs
        save_dict = {k: getattr(self, k) for k in new if not k.startswith("_")}
        if before_save is not None:
            before_save()
        rom_data_gen(save_dict, cur_dir)



# -------------------------------------------------------------
# ONLINE ROM EVALUATION
# -------------------------------------------------------------
class rom_simulation:
    """Online ROM evaluation workflow.
    
    TL;DR
    -----
    Online ROM evaluation workflow.
    
    Notes
    -----
    The workflow:
    - loads ROM_data outputs from disk
    - selects test parameters and reference full-order solutions
    - runs ROM solvers and reconstructs full fields
    - computes relative error and time ratio metrics
    - supports hyper-reduced solvers based on DEIM/S-OPT, GNAT, ECSW, and ECM
    
    Attributes
    ----------
    V_sel : ndarray
        Basis matrix used for reconstruction.
    n_sel : int
        Mode count used by the ROM.
    param_list_test : array_like
        Test parameter samples.
    rom_error : list of float
        Relative error values in percent for each test case.
    speed_up : list of float
        Time ratios computed as (full-order time) / (ROM time).
    """

    def __init__(
        self, train_ref=None, test_ref=None, fos_solutions=None,
        train_mask=None, test_mask=None,
        V_sel=None, n_sel=None, N_rom_snap=None
    ):
        """Initialize the online workflow and load ROM_data outputs.
        
        TL;DR
        -----
        Initialize the online workflow and load ROM_data outputs.
        
        Parameters
        ----------
        train_ref : ndarray, optional
            Reference field used for centering during training.
        test_ref : ndarray, optional
            Reference field used for reconstruction on the test set.
        fos_solutions : ndarray, optional
            Full-order snapshots. If None, data are loaded from disk.
        train_mask : array_like of bool, optional
            Training mask. If None, data are loaded from disk.
        test_mask : array_like of bool, optional
            Test mask. If None, data are loaded from disk.
        V_sel : ndarray, optional
            Basis matrix used in reconstruction.
        n_sel : int, optional
            Mode count used by the ROM.
        N_rom_snap : int, optional
            Test case count evaluated in the run. If None, uses all test cases.
        
        Notes
        -----
        The initializer loads ``ROM_data`` from the current working directory.
        """
        # Bind prob methods
        prob = get_problem(PROBLEM)
        (
            self.parameters,
            self.bilinear_forms,
            self.linear_forms,
            self.domain,
            self.properties,
            _,
            self.rom_solver,
            self.hyper_rom_solver_deim,
            self.hyper_rom_solver_ecsw,
            self.hyper_rom_solver_ecm,
        ) = assign_properties(prob)
        # GNAT is optional so existing problem definitions remain compatible.
        self.hyper_rom_solver_gnat = getattr(
            prob,
            "hyper_rom_solver_gnat",
            None,
        )

        # Load ROM data from disk
        cur_dir = os.getcwd()
        rom_dir = os.path.join(cur_dir, "ROM_data")
        load_rom_data(self, rom_dir)

        if train_ref is not None:
            self.train_ref = train_ref

        if test_ref is not None:
            self.test_ref = test_ref
        else:
            self.test_ref = self.train_ref

        if fos_solutions is not None:
            self.fos_solutions = fos_solutions

        if train_mask is not None:
            self.train_mask = train_mask
        
        if test_mask is not None:
            self.test_mask = test_mask

        # Prepare test/training splits
        self.param_list_test = self.param_list[self.test_mask]
        self.fos_test_data   = self.fos_solutions[self.test_mask]
        self.fos_test_time   = np.asarray(self.fos_time)[self.test_mask]
        self.sol_train_ms    = self.fos_solutions[self.train_mask] - self.train_ref

        # Store basis info
        self.V_sel      = V_sel
        self.n_sel      = n_sel
        self.N_rom_snap = N_rom_snap or len(self.param_list_test)

        # Ensure attributes are unwrapped if zero-dimensional
        unwrap_attr(self, 'basis')
        unwrap_attr(self, 'mesh')

    def _online_solution(self, reduced_solution, index):
        if getattr(self, "return_full_state", False):
            return np.asarray(reduced_solution)
        if self.test_ref is None:
            return np.asarray(reduced_solution)
        if len(self.test_ref.shape) == 3:
            return reconstruct_solution(
                reduced_solution,
                self.V_sel,
                self.test_ref[index],
            )
        return reconstruct_solution(reduced_solution, self.V_sel, self.test_ref)

    def run_rom_simulation(self, full_order = True, new_params = None):
        """Run ROM evaluation.
        
        TL;DR
        -----
        Run ROM evaluation.
        
        Notes
        -----
        The method:
        - runs the reduced solver for each parameter
        - reconstructs a full field from reduced coordinates when requested
        - computes relative error in percent on the test set when ``new_params`` is ``None``
        - computes time ratio (full-order time) / (ROM time) when ``new_params`` is ``None``
        
        Parameters
        ----------
        full_order : bool, optional
            If ``True``, store reconstructed full-order fields. Otherwise, store
            reduced coordinates.
        new_params : sequence, optional
            Parameter values for out-of-sample evaluation. When provided, the
            method returns only the computed solutions and skips error and speed-up
            evaluation.
        
        Returns
        -------
        rom_error : list of float
            Relative error values in percent. Returned only when ``new_params`` is
            ``None``.
        speed_up : list of float
            Time ratios for each test case. Returned only when ``new_params`` is
            ``None``.
        rom_solutions : list of ndarray
            Reconstructed full-order solutions or reduced coordinates, depending on
            ``full_order``. Returned when ``new_params`` is provided.
        """
        self.speed_up      = []
        self.rom_error     = []
        self.rom_solutions = []

        if new_params is None:

            for i, param in enumerate(self.param_list_test[:self.N_rom_snap]):
                print(f"Snap {i+1}/{len(self.param_list_test)} params={param}")
                self.cur_itr = i

                t0 = time.perf_counter()
                sol_red_ = self.rom_solver(cls=self, param=param)
                sol_rom = self._online_solution(sol_red_, i)

                dt = time.perf_counter() - t0
                sol_fos = self.fos_test_data[i]

                if sol_rom.shape != sol_fos.shape and sol_rom.ndim == 2 and sol_rom.T.shape == sol_fos.shape:
                    sol_rom = sol_rom.T

                if sol_rom.shape != sol_fos.shape:
                    raise ValueError(f"shape mismatch: fos{sol_fos.shape}, hyper{sol_rom.shape}")

                err = 100 * np.linalg.norm(sol_fos - sol_rom) / np.linalg.norm(sol_fos)
                speed = self.fos_test_time[i] / dt

                self.rom_error.append(err)
                self.speed_up.append(speed)

                if full_order:
                    self.rom_solutions.append(sol_rom.copy())
                else:
                    self.rom_solutions.append(sol_red_.copy())

            return self.rom_error, self.speed_up

        else:

            for i, param in enumerate(new_params):
                print(f"Snap {i+1}/{len(new_params)} params={param}")
                self.cur_itr = i

                sol_red_ = self.rom_solver(cls=self, param=param)
                sol_rom = self._online_solution(sol_red_, i)

                if full_order:
                    self.rom_solutions.append(sol_rom.copy())
                else:
                    self.rom_solutions.append(sol_red_.copy())

            return self.rom_solutions


    def run_hyper_rom_simulation(
        self,
        data: HyperReductionData,
        full_order: bool = True,
        new_params=None,
    ):
        """Run any supported hyper-ROM from a common offline artifact."""
        data = require_hyperreduction_data(data)
        data.apply_to(self)

        if data.method is HyperReductionMethod.GNAT:
            result = self.run_hyper_rom_simulation_gnat(
                data,
                full_order=full_order,
                new_params=new_params,
            )
        elif data.method is HyperReductionMethod.DEIM:
            result = self.run_hyper_rom_simulation_deim(
                data.weights,
                data.interpolation_matrix,
                data.sample_indices,
                full_order=full_order,
                new_params=new_params,
            )
        elif data.method is HyperReductionMethod.ECSW:
            result = self.run_hyper_rom_simulation_ecsw(
                data.weights,
                full_order=full_order,
                new_params=new_params,
            )
        else:
            result = self.run_hyper_rom_simulation_ecm(
                data.weights,
                full_order=full_order,
                new_params=new_params,
            )

        if (
            new_params is None
            and hasattr(self, "hyper_rom_solutions")
        ):
            label = data.method.value.upper()
            if (
                data.method is HyperReductionMethod.DEIM
                and data.metadata.get("selection") == "sopt"
            ):
                label = "S-OPT"
            cache_rom_result(
                self,
                label,
                self.hyper_rom_solutions,
                self.hyper_rom_error,
                self.hyper_speed_up,
            )
        return result

    def run_hyper_rom_simulation_gnat(
        self,
        data: HyperReductionData,
        full_order: bool = True,
        new_params=None,
    ):
        """Run a problem-provided GNAT solver through the sampled-row loop.

        Existing problem definitions are unaffected.  A GNAT-enabled problem
        may define ``hyper_rom_solver_gnat(cls, param)`` and use
        ``cls.hyperreduction_data.gnat_step(...)`` inside its nonlinear solve.
        """
        data = require_hyperreduction_data(data)
        if data.method is not HyperReductionMethod.GNAT:
            raise ValueError("run_hyper_rom_simulation_gnat requires GNAT data.")
        data.apply_to(self)
        solver = getattr(self, "hyper_rom_solver_gnat", None)
        if not callable(solver):
            raise NotImplementedError(
                "This problem does not define hyper_rom_solver_gnat. Use the "
                "GNAT form factories/data.gnat_step, or add that optional "
                "problem method."
            )
        # GNAT and DEIM share only the sampled-row sweep bookkeeping here;
        # ``_solver`` keeps their nonlinear algorithms and artifacts distinct.
        result = self.run_hyper_rom_simulation_deim(
            data.weights,
            data.interpolation_matrix,
            data.sample_indices,
            full_order=full_order,
            new_params=new_params,
            _solver=solver,
        )
        data.apply_to(self)
        return result

    def run_hyper_rom_simulation_ecsw(self, z, full_order = True, new_params = None):
        """Run ECSW hyper-ROM evaluation.
        
        TL;DR
        -----
        Run ECSW hyper-ROM evaluation.
        
        Notes
        -----
        The method:
        - runs the ECSW hyper-reduced solver for each parameter
        - reconstructs a full field from reduced coordinates when requested
        - computes relative error in percent on the test set when ``new_params`` is ``None``
        - computes time ratio (full-order time) / (hyper-ROM time) when ``new_params`` is ``None``
        
        Parameters
        ----------
        z : array_like
            Element weight vector used by the ECSW solver.
        full_order : bool, optional
            If ``True``, store reconstructed full-order fields. Otherwise, store
            reduced coordinates.
        new_params : sequence, optional
            Parameter values for out-of-sample evaluation. When provided, the
            method returns only the computed solutions and skips error and speed-up
            evaluation.
        
        Returns
        -------
        hyper_rom_error : list of float
            Relative error values in percent. Returned only when ``new_params`` is
            ``None``.
        hyper_speed_up : list of float
            Time ratios for each test case. Returned only when ``new_params`` is
            ``None``.
        hyper_rom_solutions : list of ndarray
            Reconstructed full-order solutions or reduced coordinates, depending on
            ``full_order``. Returned when ``new_params`` is provided.
        """
        self.hyper_speed_up      = []
        self.hyper_rom_error     = []
        self.hyper_rom_solutions = []
        _apply_legacy_hyperreduction_data(
            self,
            HyperReductionData.ecsw(z),
        )

        if new_params is None:

            for i, param in enumerate(self.param_list_test[:self.N_rom_snap]):
                print(f"Snap {i+1}/{len(self.param_list_test)} params={param}")
                self.cur_itr = i

                t0 = time.perf_counter()
                sol_red_ = self.hyper_rom_solver_ecsw(cls=self, param=param)
                sol_hyper = self._online_solution(sol_red_, i)

                dt = time.perf_counter() - t0
                sol_fos = self.fos_test_data[i]

                if sol_hyper.shape != sol_fos.shape and sol_hyper.ndim == 2 and sol_hyper.T.shape == sol_fos.shape:
                    sol_hyper = sol_hyper.T

                if sol_hyper.shape != sol_fos.shape:
                    raise ValueError(f"shape mismatch: fos{sol_fos.shape}, hyper{sol_hyper.shape}")

                err = 100 * np.linalg.norm(sol_fos - sol_hyper) / np.linalg.norm(sol_fos)
                speed = self.fos_test_time[i] / dt

                self.hyper_rom_error.append(err)
                self.hyper_speed_up.append(speed)

                if full_order:
                    self.hyper_rom_solutions.append(sol_hyper.copy())
                else:
                    self.hyper_rom_solutions.append(sol_red_.copy())

            return self.hyper_rom_error, self.hyper_speed_up

        else:

            for i, param in enumerate(new_params):
                print(f"Snap {i+1}/{len(new_params)} params={param}")
                self.cur_itr = i

                sol_red_ = self.hyper_rom_solver_ecsw(cls=self, param=param)
                sol_hyper = self._online_solution(sol_red_, i)

                if full_order:
                    self.hyper_rom_solutions.append(sol_hyper.copy())
                else:
                    self.hyper_rom_solutions.append(sol_red_.copy())

            return self.hyper_rom_solutions


    def run_hyper_rom_simulation_ecm(self, z, full_order = True, new_params = None):
        """Run ECM hyper-ROM evaluation.
        
        TL;DR
        -----
        Run ECM hyper-ROM evaluation.
        
        Notes
        -----
        The method:
        - runs the ECM hyper-reduced solver for each parameter
        - reconstructs a full field from reduced coordinates when requested
        - computes relative error in percent on the test set when ``new_params`` is ``None``
        - computes time ratio (full-order time) / (hyper-ROM time) when ``new_params`` is ``None``
        
        Parameters
        ----------
        z : array_like
            Dense ECM Gauss-point weights with shape ``(n_elements, n_q)``.
        full_order : bool, optional
            If ``True``, store reconstructed full-order fields. Otherwise, store
            reduced coordinates.
        new_params : sequence, optional
            Parameter values for out-of-sample evaluation. When provided, the
            method returns only the computed solutions and skips error and speed-up
            evaluation.
        
        Returns
        -------
        hyper_rom_error : list of float
            Relative error values in percent. Returned only when ``new_params`` is
            ``None``.
        hyper_speed_up : list of float
            Time ratios for each test case. Returned only when ``new_params`` is
            ``None``.
        hyper_rom_solutions : list of ndarray
            Reconstructed full-order solutions or reduced coordinates, depending on
            ``full_order``. Returned when ``new_params`` is provided.
        """
        self.hyper_speed_up      = []
        self.hyper_rom_error     = []
        self.hyper_rom_solutions = []
        _apply_legacy_hyperreduction_data(
            self,
            HyperReductionData.ecm(z),
        )

        if new_params is None:

            for i, param in enumerate(self.param_list_test[:self.N_rom_snap]):
                print(f"Snap {i+1}/{len(self.param_list_test)} params={param}")
                self.cur_itr = i

                t0 = time.perf_counter()
                sol_red_ = self.hyper_rom_solver_ecm(cls=self, param=param)
                sol_hyper = self._online_solution(sol_red_, i)

                dt = time.perf_counter() - t0
                sol_fos = self.fos_test_data[i]

                if sol_hyper.shape != sol_fos.shape and sol_hyper.ndim == 2 and sol_hyper.T.shape == sol_fos.shape:
                    sol_hyper = sol_hyper.T

                if sol_hyper.shape != sol_fos.shape:
                    raise ValueError(f"shape mismatch: fos{sol_fos.shape}, hyper{sol_hyper.shape}")

                err = 100 * np.linalg.norm(sol_fos - sol_hyper) / np.linalg.norm(sol_fos)
                speed = self.fos_test_time[i] / dt

                self.hyper_rom_error.append(err)
                self.hyper_speed_up.append(speed)

                if full_order:
                    self.hyper_rom_solutions.append(sol_hyper.copy())
                else:
                    self.hyper_rom_solutions.append(sol_red_.copy())

            return self.hyper_rom_error, self.hyper_speed_up

        else:

            for i, param in enumerate(new_params):
                print(f"Snap {i+1}/{len(new_params)} params={param}")
                self.cur_itr = i

                sol_red_ = self.hyper_rom_solver_ecm(cls=self, param=param)
                sol_hyper = self._online_solution(sol_red_, i)

                if full_order:
                    self.hyper_rom_solutions.append(sol_hyper.copy())
                else:
                    self.hyper_rom_solutions.append(sol_red_.copy())

            return self.hyper_rom_solutions


    def run_hyper_rom_simulation_deim(
        self,
        z,
        deim_mat,
        sampled_rows,
        full_order=True,
        new_params=None,
        _solver=None,
    ):
        """Run DEIM hyper-ROM evaluation.
        
        TL;DR
        -----
        Run DEIM hyper-ROM evaluation.
        
        Notes
        -----
        The method:
        - runs the DEIM hyper-reduced solver for each parameter
        - reconstructs a full field from reduced coordinates when requested
        - computes relative error in percent on the test set when ``new_params`` is ``None``
        - computes time ratio (full-order time) / (hyper-ROM time) when ``new_params`` is ``None``
        
        Parameters
        ----------
        z : array_like
            Weight vector stored on the instance.
        deim_mat : ndarray
            Interpolation matrix used by the DEIM workflow.
        sampled_rows : array_like of int
            Indices of sampled degrees of freedom.
        full_order : bool, optional
            If ``True``, store reconstructed full-order fields. Otherwise, store
            reduced coordinates.
        new_params : sequence, optional
            Parameter values for out-of-sample evaluation. When provided, the
            method returns only the computed solutions and skips error and speed-up
            evaluation.
        
        Returns
        -------
        hyper_rom_error : list of float
            Relative error values in percent. Returned only when ``new_params`` is
            ``None``.
        hyper_speed_up : list of float
            Time ratios for each test case. Returned only when ``new_params`` is
            ``None``.
        hyper_rom_solutions : list of ndarray
            Reconstructed full-order solutions or reduced coordinates, depending on
            ``full_order``. Returned when ``new_params`` is provided.
        """
        self.hyper_speed_up      = []
        self.hyper_rom_error     = []
        self.hyper_rom_solutions = []
        solver = self.hyper_rom_solver_deim if _solver is None else _solver
        _apply_legacy_hyperreduction_data(
            self,
            HyperReductionData.deim(
                z,
                sampled_rows,
                deim_mat,
            ),
        )

        if new_params is None:

            for i, param in enumerate(self.param_list_test[:self.N_rom_snap]):
                print(f"Snap {i+1}/{len(self.param_list_test)} params={param}")
                self.cur_itr = i

                t0 = time.perf_counter()
                sol_red_ = solver(cls=self, param=param)
                sol_hyper = self._online_solution(sol_red_, i)

                dt = time.perf_counter() - t0
                sol_fos = self.fos_test_data[i]

                if sol_hyper.shape != sol_fos.shape and sol_hyper.ndim == 2 and sol_hyper.T.shape == sol_fos.shape:
                    sol_hyper = sol_hyper.T

                if sol_hyper.shape != sol_fos.shape:
                    raise ValueError(f"shape mismatch: fos{sol_fos.shape}, hyper{sol_hyper.shape}")

                err = 100 * np.linalg.norm(sol_fos - sol_hyper) / np.linalg.norm(sol_fos)
                speed = self.fos_test_time[i] / dt

                self.hyper_rom_error.append(err)
                self.hyper_speed_up.append(speed)

                if full_order:
                    self.hyper_rom_solutions.append(sol_hyper.copy())
                else:
                    self.hyper_rom_solutions.append(sol_red_.copy())

            return self.hyper_rom_error, self.hyper_speed_up

        else:

            for i, param in enumerate(new_params):
                print(f"Snap {i+1}/{len(new_params)} params={param}")
                self.cur_itr = i

                sol_red_ = solver(cls=self, param=param)
                sol_hyper = self._online_solution(sol_red_, i)

                if full_order:
                    self.hyper_rom_solutions.append(sol_hyper.copy())
                else:
                    self.hyper_rom_solutions.append(sol_red_.copy())

            return self.hyper_rom_solutions
