"""Compatibility exports for the canonical HDF5 storage helpers.

TL;DR
-----
Compatibility exports for the canonical HDF5 storage helpers.
"""

from ..hdf5_store import (
    H5ArrayListSpec,
    iter_array_list_h5,
    list_keys_h5,
    load_array_h5,
    load_array_list_h5,
    load_metadata_h5,
    save_array_list_h5,
)

__all__ = [
    "H5ArrayListSpec",
    "iter_array_list_h5",
    "list_keys_h5",
    "load_array_h5",
    "load_array_list_h5",
    "load_metadata_h5",
    "save_array_list_h5",
]
