"""Unified workflow helpers for DEIM, S-OPT, GNAT, ECSW, and ECM.

TL;DR
-----
Unified workflow helpers for DEIM/S-OPT, GNAT, ECSW, and ECM.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping, Optional

import numpy as np


class HyperReductionMethod(str, Enum):
    """Supported hyper-reduction algorithms.
    
    TL;DR
    -----
    Supported hyper-reduction algorithms.
    """

    DEIM = "deim"
    GNAT = "gnat"
    ECSW = "ecsw"
    ECM = "ecm"


_METHOD_ALIASES = {
    "deim": HyperReductionMethod.DEIM,
    "discrete_empirical_interpolation": HyperReductionMethod.DEIM,
    "gnat": HyperReductionMethod.GNAT,
    "gauss_newton_with_approximated_tensors": HyperReductionMethod.GNAT,
    "ecsw": HyperReductionMethod.ECSW,
    "energy_conserving_sampling_and_weighting": HyperReductionMethod.ECSW,
    "ecm": HyperReductionMethod.ECM,
    "empirical_cubature": HyperReductionMethod.ECM,
    "empirical_cubature_method": HyperReductionMethod.ECM,
}


def normalize_hyperreduction_method(
    method: str | HyperReductionMethod,
) -> HyperReductionMethod:
    """Return a canonical hyper-reduction method identifier.
    
    TL;DR
    -----
    Return a canonical hyper-reduction method identifier.
    """
    if isinstance(method, HyperReductionMethod):
        return method
    key = str(method).strip().lower().replace("-", "_").replace(" ", "_")
    try:
        return _METHOD_ALIASES[key]
    except KeyError as exc:
        supported = ", ".join(item.value for item in HyperReductionMethod)
        raise ValueError(
            f"Unknown hyper-reduction method {method!r}; expected one of {supported}."
        ) from exc


@dataclass
class HyperReductionData:
    """Portable offline result consumed by the online hyper-ROM workflow.
    
    TL;DR
    -----
    Portable offline result consumed by the online hyper-ROM workflow.
    
    ``weights`` stores sample-mesh masks for DEIM/GNAT, element weights for
    ECSW, and dense element-by-quadrature weights for ECM.  DEIM and GNAT also
    carry sampled rows and reconstruction operators.  GNAT uses one shared
    residual/Jacobian-action basis and gappy operator.  For compact GNAT bases,
    ``local_sample_indices`` indexes the basis rows and ``free_dofs`` maps those
    rows to the global ``sample_indices`` used by finite-element assembly.

    Attributes
    ----------
    active_elements : np.ndarray
        Elements touched by the online hyper-reduced assembly (property).
    """

    method: str | HyperReductionMethod
    weights: Any
    sample_indices: Optional[Any] = None
    interpolation_matrix: Optional[Any] = None
    singular_values: Optional[Any] = None
    status: Optional[int] = None
    metadata: Mapping[str, Any] = field(default_factory=dict)
    residual_basis: Optional[Any] = None
    jacobian_basis: Optional[Any] = None
    jacobian_interpolation_matrix: Optional[Any] = None
    local_sample_indices: Optional[Any] = None
    free_dofs: Optional[Any] = None

    def __post_init__(self) -> None:
        self.method = normalize_hyperreduction_method(self.method)
        self.weights = np.asarray(self.weights)
        self.metadata = dict(self.metadata)

        if self.sample_indices is not None:
            if self.method is HyperReductionMethod.GNAT:
                self.sample_indices = _index_array(
                    self.sample_indices,
                    "sample_indices",
                )
            else:
                self.sample_indices = np.asarray(
                    self.sample_indices,
                    dtype=np.intp,
                ).ravel()
        if self.interpolation_matrix is not None:
            self.interpolation_matrix = np.asarray(self.interpolation_matrix)
        if self.singular_values is not None:
            self.singular_values = np.asarray(self.singular_values)
        if self.residual_basis is not None:
            self.residual_basis = np.asarray(self.residual_basis)
        if self.jacobian_basis is not None:
            self.jacobian_basis = np.asarray(self.jacobian_basis)
        if self.jacobian_interpolation_matrix is not None:
            self.jacobian_interpolation_matrix = np.asarray(
                self.jacobian_interpolation_matrix
            )
        if self.local_sample_indices is not None:
            self.local_sample_indices = _index_array(
                self.local_sample_indices,
                "local_sample_indices",
            )
        if self.free_dofs is not None:
            self.free_dofs = _index_array(self.free_dofs, "free_dofs")

        if self.weights.ndim == 0:
            raise ValueError("Hyper-reduction weights must contain at least one value.")
        if self.method is HyperReductionMethod.DEIM:
            if self.weights.ndim != 1:
                raise ValueError("DEIM element weights must be one-dimensional.")
            if self.sample_indices is None or self.interpolation_matrix is None:
                raise ValueError(
                    "DEIM requires sample_indices and interpolation_matrix."
                )
            if self.interpolation_matrix.ndim != 2:
                raise ValueError(
                    "DEIM interpolation_matrix must be two-dimensional."
                )
            if self.interpolation_matrix.shape[1] != self.sample_indices.size:
                raise ValueError(
                    "DEIM interpolation_matrix columns must match sample_indices."
                )
            if self.sample_indices.size and self.sample_indices.min() < 0:
                raise ValueError("DEIM sample_indices must be non-negative.")
            if np.unique(self.sample_indices).size != self.sample_indices.size:
                raise ValueError("DEIM sample_indices must not contain duplicates.")
            if not np.all(np.isfinite(self.interpolation_matrix)):
                raise ValueError(
                    "DEIM interpolation_matrix must contain finite values."
                )
        elif self.method is HyperReductionMethod.GNAT:
            self._validate_gnat()
        elif self.method is HyperReductionMethod.ECSW:
            if self.weights.ndim != 1:
                raise ValueError("ECSW element weights must be one-dimensional.")
        elif self.weights.ndim != 2:
            raise ValueError(
                "ECM weights must have shape (n_elements, n_gauss_points)."
            )

    def _validate_gnat(self) -> None:
        if self.weights.ndim != 1:
            raise ValueError("GNAT sample-mesh weights must be one-dimensional.")
        if self.weights.size == 0 or not np.all(np.isfinite(self.weights)):
            raise ValueError(
                "GNAT sample-mesh weights must be non-empty and finite."
            )
        if not np.any(self.weights != 0):
            raise ValueError("GNAT sample mesh must contain an active element.")
        if self.sample_indices is None or self.interpolation_matrix is None:
            raise ValueError(
                "GNAT requires sample_indices and a residual gappy operator."
            )
        if self.sample_indices.size == 0:
            raise ValueError("GNAT sample_indices must not be empty.")
        if self.residual_basis is None or self.residual_basis.ndim != 2:
            raise ValueError("GNAT requires a two-dimensional residual_basis.")
        if 0 in self.residual_basis.shape:
            raise ValueError("GNAT residual_basis must not have an empty dimension.")
        if self.interpolation_matrix.ndim != 2:
            raise ValueError("GNAT residual gappy operator must be two-dimensional.")
        if self.interpolation_matrix.shape != (
            self.residual_basis.shape[1],
            self.sample_indices.size,
        ):
            raise ValueError(
                "GNAT residual gappy operator must have shape "
                "(n_residual_modes, n_samples)."
            )
        if self.jacobian_basis is not None and not np.array_equal(
            self.jacobian_basis,
            self.residual_basis,
        ):
            raise ValueError(
                "GNAT uses one shared residual/Jacobian-action basis; "
                "jacobian_basis must equal residual_basis."
            )
        self.jacobian_basis = self.residual_basis
        minimum_samples = self.residual_basis.shape[1]
        if self.sample_indices.size < minimum_samples:
            raise ValueError(
                "GNAT requires at least as many samples as residual/Jacobian "
                "basis modes."
            )
        if (
            self.jacobian_interpolation_matrix is not None
            and not np.array_equal(
                self.jacobian_interpolation_matrix,
                self.interpolation_matrix,
            )
        ):
            raise ValueError(
                "GNAT uses one shared residual/Jacobian-action gappy operator."
            )
        self.jacobian_interpolation_matrix = self.interpolation_matrix
        n_snapshot_dofs = self.residual_basis.shape[0]
        if self.free_dofs is not None:
            if self.free_dofs.size != n_snapshot_dofs:
                raise ValueError(
                    "GNAT free_dofs must contain one global index per snapshot DOF."
                )
            if self.local_sample_indices is None:
                lookup = {int(value): i for i, value in enumerate(self.free_dofs)}
                try:
                    self.local_sample_indices = np.asarray(
                        [lookup[int(value)] for value in self.sample_indices],
                        dtype=np.intp,
                    )
                except KeyError as exc:
                    raise ValueError(
                        "Every GNAT sample index must occur in free_dofs."
                    ) from exc
        elif self.local_sample_indices is None:
            self.local_sample_indices = self.sample_indices.copy()

        if self.local_sample_indices.size != self.sample_indices.size:
            raise ValueError(
                "GNAT local_sample_indices must match sample_indices in length."
            )
        if self.local_sample_indices.max() >= n_snapshot_dofs:
            raise ValueError(
                "GNAT local_sample_indices lies outside the residual basis."
            )
        if self.free_dofs is None:
            if not np.array_equal(
                self.local_sample_indices,
                self.sample_indices,
            ):
                raise ValueError(
                    "GNAT local and global sample indices may differ only when "
                    "free_dofs is supplied."
                )
        elif not np.array_equal(
            self.free_dofs[self.local_sample_indices],
            self.sample_indices,
        ):
            raise ValueError(
                "GNAT sample_indices must equal free_dofs[local_sample_indices]."
            )

        arrays = (
            self.interpolation_matrix,
            self.jacobian_interpolation_matrix,
            self.residual_basis,
            self.jacobian_basis,
        )
        if not all(np.all(np.isfinite(array)) for array in arrays):
            raise ValueError("GNAT bases and gappy operators must be finite.")

    @classmethod
    def deim(
        cls,
        weights,
        sample_indices,
        interpolation_matrix,
        **kwargs,
    ) -> "HyperReductionData":
        return cls(
            HyperReductionMethod.DEIM,
            weights,
            sample_indices=sample_indices,
            interpolation_matrix=interpolation_matrix,
            **kwargs,
        )

    @classmethod
    def ecsw(cls, weights, **kwargs) -> "HyperReductionData":
        return cls(HyperReductionMethod.ECSW, weights, **kwargs)

    @classmethod
    def gnat(
        cls,
        weights,
        sample_indices,
        residual_gappy_operator,
        residual_basis,
        *,
        local_sample_indices=None,
        free_dofs=None,
        **kwargs,
    ) -> "HyperReductionData":
        return cls(
            HyperReductionMethod.GNAT,
            weights,
            sample_indices=sample_indices,
            interpolation_matrix=residual_gappy_operator,
            residual_basis=residual_basis,
            local_sample_indices=local_sample_indices,
            free_dofs=free_dofs,
            **kwargs,
        )

    @classmethod
    def ecm(
        cls,
        weights,
        sample_indices=None,
        **kwargs,
    ) -> "HyperReductionData":
        return cls(
            HyperReductionMethod.ECM,
            weights,
            sample_indices=sample_indices,
            **kwargs,
        )

    @property
    def active_elements(self) -> np.ndarray:
        """Return elements touched by the online hyper-reduced assembly.
        
        TL;DR
        -----
        Return elements touched by the online hyper-reduced assembly.
        """
        if self.method is HyperReductionMethod.ECM:
            return np.flatnonzero(np.any(self.weights != 0, axis=1))
        return np.flatnonzero(self.weights != 0)

    def apply_to(self, target: Any) -> Any:
        """Attach canonical and legacy online attributes to a simulation object.
        
        TL;DR
        -----
        Attach canonical and legacy online attributes to a simulation object.
        """
        target.hyperreduction_data = self
        target.hyperreduction_method = self.method.value
        target.hyper_weights = self.weights
        target.hyper_sample_indices = self.sample_indices
        target.hyper_interpolation_matrix = self.interpolation_matrix

        # Compatibility with existing problem definitions.
        target.z = self.weights
        if self.method in {
            HyperReductionMethod.DEIM,
            HyperReductionMethod.GNAT,
        }:
            target.sampled_rows = self.sample_indices
            target.deim_mat = self.interpolation_matrix
        if self.method is HyperReductionMethod.GNAT:
            target.gnat_residual_basis = self.residual_basis
            target.gnat_jacobian_basis = self.jacobian_basis
            target.gnat_residual_operator = self.interpolation_matrix
            target.gnat_jacobian_operator = (
                self.jacobian_interpolation_matrix
            )
            target.gnat_local_sample_indices = self.local_sample_indices
            target.gnat_free_dofs = self.free_dofs
        return target

    def gnat_step(self, sampled_residual, sampled_jacobian_action, *, rcond=None):
        """Return one GNAT Gauss--Newton step from sampled online data."""
        if self.method is not HyperReductionMethod.GNAT:
            raise ValueError("gnat_step is available only for GNAT data.")
        from .gnat import solve_gnat_step

        return solve_gnat_step(
            sampled_residual,
            sampled_jacobian_action,
            self.interpolation_matrix,
            rcond=rcond,
        )


def create_hyperreduced_linear_form(
    form,
    data: HyperReductionData,
    basis,
    reduced_test_basis,
    *,
    free_dofs=None,
    mean=None,
    nthreads: int = 0,
    dtype=np.float64,
):
    """Construct a linear hyper-reduced form from a common artifact.
    
    TL;DR
    -----
    Construct a linear hyper-reduced form from a common artifact.
    """
    data = require_hyperreduction_data(data)

    if data.method is HyperReductionMethod.GNAT:
        from .gnat import LinearFormHYPERROM_gnat

        result = LinearFormHYPERROM_gnat(
            form,
            data.weights,
            basis,
            data.residual_basis,
            data.sample_indices,
            data.interpolation_matrix,
            free_dofs=free_dofs,
            mean=mean,
            nthreads=nthreads,
            dtype=dtype,
        )
    elif data.method is HyperReductionMethod.DEIM:
        from .deim.linear_form_hyperrom_deim import LinearFormHYPERROM_deim

        result = LinearFormHYPERROM_deim(
            form,
            data.weights,
            basis,
            reduced_test_basis,
            data.sample_indices,
            data.interpolation_matrix,
            free_dofs=free_dofs,
            mean=mean,
            nthreads=nthreads,
            dtype=dtype,
        )
    elif data.method is HyperReductionMethod.ECSW:
        from .ecsw.linear_form_hyperrom_ecsw import LinearFormHYPERROM_ecsw

        result = LinearFormHYPERROM_ecsw(
            form,
            data.weights,
            basis,
            reduced_test_basis,
            free_dofs=free_dofs,
            mean=mean,
            nthreads=nthreads,
            dtype=dtype,
        )
    else:
        from .ecm.linear_form_hyperrom_ecm import LinearFormHYPERROM_ecm

        result = LinearFormHYPERROM_ecm(
            form,
            data.weights,
            basis,
            reduced_test_basis,
            free_dofs=free_dofs,
            mean=mean,
            nthreads=nthreads,
            dtype=dtype,
        )

    result.hyperreduction_data = data
    return result


def create_hyperreduced_bilinear_form(
    form,
    data: HyperReductionData,
    basis,
    reduced_test_basis,
    reduced_trial_basis=None,
    *,
    test_basis=None,
    free_dofs=None,
    mean=None,
    nthreads: int = 0,
    dtype=np.float64,
):
    """Construct a bilinear hyper-reduced form from a common artifact.
    
    TL;DR
    -----
    Construct a bilinear hyper-reduced form from a common artifact.
    """
    data = require_hyperreduction_data(data)
    if reduced_trial_basis is None:
        reduced_trial_basis = reduced_test_basis

    common = dict(
        vbasis=test_basis,
        free_dofs=free_dofs,
        mean=mean,
        nthreads=nthreads,
        dtype=dtype,
    )
    if data.method is HyperReductionMethod.GNAT:
        from .gnat import BilinearFormHYPERROM_gnat

        result = BilinearFormHYPERROM_gnat(
            form,
            data.weights,
            basis,
            data.residual_basis,
            reduced_trial_basis,
            data.sample_indices,
            data.interpolation_matrix,
            **common,
        )
    elif data.method is HyperReductionMethod.DEIM:
        from .deim.bilinear_form_hyperrom_deim import BilinearFormHYPERROM_deim

        result = BilinearFormHYPERROM_deim(
            form,
            data.weights,
            basis,
            reduced_test_basis,
            reduced_trial_basis,
            data.sample_indices,
            data.interpolation_matrix,
            **common,
        )
    elif data.method is HyperReductionMethod.ECSW:
        from .ecsw.bilinear_form_hyperrom_ecsw import BilinearFormHYPERROM_ecsw

        result = BilinearFormHYPERROM_ecsw(
            form,
            data.weights,
            basis,
            reduced_test_basis,
            reduced_trial_basis,
            **common,
        )
    else:
        from .ecm.bilinear_form_hyperrom_ecm import BilinearFormHYPERROM_ecm

        result = BilinearFormHYPERROM_ecm(
            form,
            data.weights,
            basis,
            reduced_test_basis,
            reduced_trial_basis,
            **common,
        )

    result.hyperreduction_data = data
    return result


def create_hyperreduced_nonlinear_form(
    form,
    data: HyperReductionData,
    basis,
    reduced_basis,
    *,
    free_dofs=None,
    dtype=np.float64,
):
    """Construct an ECM-weighted reduced ``NonlinearForm``."""
    data = require_hyperreduction_data(data)
    if data.method is not HyperReductionMethod.ECM:
        raise ValueError(
            "NonlinearForm hyper-reduction currently supports ECM only."
        )

    from .ecm.nonlinear_form_hyperrom_ecm import (
        NonlinearFormHYPERROM_ecm,
    )

    result = NonlinearFormHYPERROM_ecm(
        form,
        data.weights,
        basis,
        reduced_basis,
        free_dofs=free_dofs,
        dtype=dtype,
    )
    result.hyperreduction_data = data
    return result


def collect_hyperreduction_snapshots(
    method: str | HyperReductionMethod,
    *args,
    **kwargs,
):
    """Collect element or quadrature snapshots at the granularity a method uses.
    
    TL;DR
    -----
    Collect element or quadrature snapshots at the granularity a method uses.
    """
    method = normalize_hyperreduction_method(method)
    if method is HyperReductionMethod.GNAT:
        from .gnat import collect_gnat_snapshots

        return collect_gnat_snapshots(*args, **kwargs)
    if method is HyperReductionMethod.ECM:
        from .rom_utils import collect_residuals_ecm

        return collect_residuals_ecm(*args, **kwargs)

    from .rom_utils import collect_residuals

    return collect_residuals(*args, **kwargs)


def train_hyperreduction(
    method: str | HyperReductionMethod,
    training_matrix,
    **kwargs,
) -> HyperReductionData:
    """Train DEIM/S-OPT, GNAT, ECSW, or ECM and return one artifact.
    
    TL;DR
    -----
    Train DEIM/S-OPT, GNAT, ECSW, or ECM and return one common artifact.
    """
    method = normalize_hyperreduction_method(method)

    if method is HyperReductionMethod.DEIM:
        from .deim.deim import deim

        basis = kwargs.pop("basis", None)
        mesh = kwargs.pop("mesh", None)
        if basis is not None and mesh is not None:
            raise ValueError("Pass either basis or mesh for DEIM, not both.")
        sampling_space = basis if basis is not None else mesh
        if sampling_space is None:
            raise ValueError("DEIM training requires a scikit-fem basis or mesh.")
        reduced_basis = kwargs.pop("reduced_basis")
        sopt = kwargs.pop("sopt", False)
        selection = kwargs.pop("selection", None)
        model = deim(
            sampling_space,
            training_matrix,
            reduced_basis,
            **kwargs,
        )
        interpolation_matrix, sample_indices = model.select_elems(
            sopt=sopt,
            selection=selection,
        )
        return HyperReductionData.deim(
            model.xi,
            sample_indices,
            interpolation_matrix,
            singular_values=model.singular_values,
            metadata={
                "n_modes": model.n_f_sel,
                "n_samples": sample_indices.size,
                "selection": model.selection,
                "sopt": model.selection == "sopt",
                "oversampling": model.oversampling,
                "interpolation_condition": model.interpolation_condition,
            },
        )

    if method is HyperReductionMethod.GNAT:
        from .gnat import GNAT

        basis = kwargs.pop("basis", None)
        mesh = kwargs.pop("mesh", None)
        if basis is not None and mesh is not None:
            raise ValueError("Pass either basis or mesh for GNAT, not both.")
        sampling_space = basis if basis is not None else mesh
        if sampling_space is None:
            raise ValueError("GNAT training requires a scikit-fem basis or mesh.")
        model = GNAT(sampling_space, training_matrix, **kwargs).fit()
        return HyperReductionData.gnat(
            model.element_weights,
            model.sample_indices,
            model.residual_gappy_operator,
            model.residual_basis,
            local_sample_indices=model.local_sample_indices,
            free_dofs=model.free_dofs,
            singular_values=model.residual_singular_values,
            metadata={
                "n_residual_modes": model.residual_basis.shape[1],
                "n_jacobian_modes": model.jacobian_basis.shape[1],
                "n_samples": model.sample_indices.size,
                "n_sample_elements": int(np.count_nonzero(model.element_weights)),
                "oversampling": model.sample_indices.size
                - model.residual_basis.shape[1],
                "residual_condition": model.residual_condition,
                "jacobian_condition": model.jacobian_condition,
                "normalized_snapshots": model.normalize_snapshots,
            },
        )

    if method is HyperReductionMethod.ECSW:
        from .ecsw.hyperreduce import hyperreduce

        weights, status = hyperreduce(training_matrix, **kwargs)
        return HyperReductionData.ecsw(weights, status=int(status))

    from .ecm.train_ecm import ECM

    n_elements = kwargs.pop("n_elements")
    n_gauss_points = kwargs.pop("n_gauss_points")
    selected_weights, selected_indices, singular_values, dense_weights = ECM(
        training_matrix,
        n_elements,
        n_gauss_points,
        **kwargs,
    )
    return HyperReductionData.ecm(
        dense_weights,
        sample_indices=selected_indices,
        singular_values=singular_values,
        metadata={"selected_weights": selected_weights},
    )


def require_hyperreduction_data(data: Any) -> HyperReductionData:
    """Validate the common artifact at public API boundaries.
    
    TL;DR
    -----
    Validate the common artifact at public API boundaries.
    """
    if not isinstance(data, HyperReductionData):
        raise TypeError(
            "Expected HyperReductionData; create it with "
            "HyperReductionData.deim(...), .gnat(...), .ecsw(...), or .ecm(...)."
        )
    return data


def _apply_legacy_hyperreduction_data(
    target: Any,
    fallback: HyperReductionData,
) -> HyperReductionData:
    """Keep a richer common artifact when a legacy runner receives its arrays."""
    current = getattr(target, "hyperreduction_data", None)
    if (
        isinstance(current, HyperReductionData)
        and (
            current.method is fallback.method
            or (
                current.method is HyperReductionMethod.GNAT
                and fallback.method is HyperReductionMethod.DEIM
            )
        )
        and np.array_equal(current.weights, fallback.weights)
        and _optional_arrays_equal(
            current.sample_indices,
            fallback.sample_indices,
        )
        and _optional_arrays_equal(
            current.interpolation_matrix,
            fallback.interpolation_matrix,
        )
    ):
        current.apply_to(target)
        return current

    fallback.apply_to(target)
    return fallback


def _optional_arrays_equal(left: Any, right: Any) -> bool:
    if left is None or right is None:
        return left is None and right is None
    return bool(np.array_equal(left, right))


def _index_array(values: Any, name: str) -> np.ndarray:
    """Return a non-empty, unique vector of non-negative integer indices."""
    raw = np.asarray(values)
    if raw.size == 0:
        raise ValueError(f"{name} must not be empty.")
    if not np.issubdtype(raw.dtype, np.integer):
        raise ValueError(f"{name} must contain integer indices.")
    indices = raw.astype(np.intp, copy=False).ravel()
    if indices.min() < 0:
        raise ValueError(f"{name} must contain non-negative indices.")
    if np.unique(indices).size != indices.size:
        raise ValueError(f"{name} must not contain duplicate indices.")
    return indices


__all__ = [
    "HyperReductionData",
    "HyperReductionMethod",
    "collect_hyperreduction_snapshots",
    "create_hyperreduced_bilinear_form",
    "create_hyperreduced_linear_form",
    "create_hyperreduced_nonlinear_form",
    "normalize_hyperreduction_method",
    "require_hyperreduction_data",
    "train_hyperreduction",
]
