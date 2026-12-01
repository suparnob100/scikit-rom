"""Shared helpers for reduced finite element assembly.

TL;DR
-----
Shared helpers for reduced finite element assembly.
"""

from __future__ import annotations

from collections.abc import Iterable
from numbers import Number

import numpy as np
from numpy import ndarray


class _AssemblyIndexArray(ndarray):
    """Array metadata that scikit-fem should pass through without interpolation."""


class _AssemblyMetadataDict(dict):
    """Dictionary metadata that scikit-fem should pass through unchanged."""


Number.register(_AssemblyIndexArray)
Number.register(_AssemblyMetadataDict)


def element_indices_parameter(indices: ndarray | None) -> dict[str, ndarray]:
    """Build a scikit-fem form parameter preserving integer-array semantics.
    
    TL;DR
    -----
    Build a scikit-fem form parameter preserving integer-array semantics.
    """
    if indices is None:
        return {}
    value = np.asarray(indices, dtype=np.intp).view(_AssemblyIndexArray)
    return {"elem_indices": value}


def form_parameters(
    kwargs: dict,
    *,
    element_indices: ndarray | None = None,
) -> dict:
    """Prepare mixed field and metadata parameters for scikit-fem forms.
    
    TL;DR
    -----
    Prepare mixed field and metadata parameters for scikit-fem forms.
    """
    prepared = {
        key: _AssemblyMetadataDict(value) if isinstance(value, dict) else value
        for key, value in kwargs.items()
    }
    prepared.update(element_indices_parameter(element_indices))
    return prepared


def cache_basis_split_indices(basis):
    """Cache scikit-fem split indices for fixed sampled bases.

    ``Basis.with_elements`` produces a basis whose active element set is fixed
    for the lifetime of a hyper-reduced form.  The default scalar
    ``split_indices`` recomputes ``np.unique(self.dofs.element_dofs)`` every
    interpolation call; GNAT and DEIM call interpolation many times on the same
    sampled basis, so caching the static result removes avoidable bookkeeping.
    """
    cached = tuple(np.asarray(index, dtype=np.intp) for index in basis.split_indices())

    def split_indices_cached():
        return list(cached)

    basis.split_indices = split_indices_cached
    return basis


def reduced_dof_mapping(
    n_full: int,
    free_dofs: ndarray | None,
    basis_rows: Iterable[int],
) -> ndarray:
    """Map full-order DOFs to rows of one or more reduced bases.
    
    TL;DR
    -----
    Map full-order DOFs to rows of one or more reduced bases.
    """
    rows = tuple(int(row_count) for row_count in basis_rows)
    if not rows:
        raise ValueError("At least one reduced basis is required.")

    if free_dofs is None:
        if any(row_count != n_full for row_count in rows):
            raise ValueError(
                f"Reduced bases must have {n_full} rows when free_dofs is None; "
                f"got {rows}."
            )
        return np.arange(n_full, dtype=np.intp)

    free = np.asarray(free_dofs, dtype=np.intp).ravel()
    if free.size and (free.min() < 0 or free.max() >= n_full):
        raise ValueError("free_dofs contains an index outside the full-order basis.")
    if np.unique(free).size != free.size:
        raise ValueError("free_dofs must not contain duplicate indices.")

    mapping = np.full(n_full, -1, dtype=np.intp)
    if all(row_count == n_full for row_count in rows):
        mapping[free] = free
    elif all(row_count == free.size for row_count in rows):
        mapping[free] = np.arange(free.size, dtype=np.intp)
    else:
        raise ValueError(
            "Reduced bases must all use either full-order rows or compact free-DOF "
            f"rows; got row counts {rows}, N={n_full}, and N_free={free.size}."
        )
    return mapping


def element_dof_clusters(
    element_dofs: ndarray,
    mapping: ndarray,
) -> tuple[tuple[ndarray, ndarray, ndarray], ...]:
    """Group elements by their number of active local DOFs.
    
    TL;DR
    -----
    Group elements by their number of active local DOFs.
    """
    mapped = mapping[np.asarray(element_dofs, dtype=np.intp)]
    active = mapped >= 0
    counts = np.count_nonzero(active, axis=0)
    clusters = []

    for count in np.unique(counts):
        if count == 0:
            continue
        elements = np.flatnonzero(counts == count)
        local_order = np.argsort(active[:, elements], axis=0)[-count:, :].T
        mapped_rows = np.take_along_axis(
            mapped[:, elements].T,
            local_order,
            axis=1,
        )
        clusters.append((elements, local_order, mapped_rows))

    return tuple(clusters)
