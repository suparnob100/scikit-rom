"""Reduced bilinear form assembly.

TL;DR
-----
Reduced bilinear form assembly.
"""

from typing import Optional

import numpy as np
from numpy import ndarray
from skfem.assembly.basis import Basis
from skfem.assembly.form.bilinear_form import BilinearForm

from ._assembly import element_dof_clusters, form_parameters, reduced_dof_mapping


class BilinearFormROM(BilinearForm):
    """Project element bilinear-form contributions onto reduced bases.
    
    TL;DR
    -----
    Project element bilinear-form contributions onto reduced bases.
    """

    def __init__(
        self,
        form,
        ubasis: Basis,
        lob: ndarray,
        rob: ndarray,
        vbasis: Optional[Basis] = None,
        free_dofs: Optional[ndarray] = None,
        mean: Optional[ndarray] = None,
        nthreads: int = 0,
        dtype: np.dtype = np.float64,
    ):
        super().__init__(form, nthreads=nthreads, dtype=dtype)
        self.lob = np.asarray(lob)
        self.rob = np.asarray(rob)
        self.free_dofs = free_dofs
        self.mean = mean
        self.ubasis = ubasis
        self.vbasis = ubasis if vbasis is None else vbasis

        if self.lob.ndim != 2 or self.rob.ndim != 2:
            raise ValueError("lob and rob must be two-dimensional arrays.")
        if self.lob.shape[1] != self.rob.shape[1]:
            raise ValueError("lob and rob must have the same reduced dimension.")
        if self.ubasis.nelems != self.vbasis.nelems:
            raise ValueError("Trial and test bases must contain the same elements.")

        self.mapping = reduced_dof_mapping(
            ubasis.N,
            free_dofs,
            (self.lob.shape[0], self.rob.shape[0]),
        )
        self.element_dofs = ubasis.element_dofs
        self.free_indices = self.mapping[self.element_dofs]
        self.mask = self.free_indices >= 0
        self.r = self.lob.shape[1]

        all_free = np.all(self.mask, axis=0)
        self.groupA = np.flatnonzero(all_free)
        self.groupB = np.flatnonzero(~all_free)
        self._clusters = element_dof_clusters(self.element_dofs, self.mapping)

    def _get_mapping(self, ubasis: Basis) -> ndarray:
        """Return the full-to-reduced row mapping used by this form."""
        return reduced_dof_mapping(
            ubasis.N,
            self.free_dofs,
            (self.lob.shape[0], self.rob.shape[0]),
        )

    def assemble(self, vbasis: Optional[Basis] = None, **kwargs) -> ndarray:
        """Assemble the dense reduced bilinear form.
        
        TL;DR
        -----
        Assemble the dense reduced bilinear form.
        """
        test_basis = self.vbasis if vbasis is None else vbasis
        element_matrices = self.extract_element_matrices(
            self.ubasis,
            test_basis,
            **kwargs,
        )
        result_dtype = np.result_type(
            self.dtype,
            self.lob.dtype,
            self.rob.dtype,
            element_matrices.dtype,
        )
        reduced = np.zeros((self.r, self.r), dtype=result_dtype)

        for elements, local_order, mapped_rows in self._clusters:
            local = element_matrices[elements]
            local = np.take_along_axis(local, local_order[:, :, None], axis=1)
            local = np.take_along_axis(local, local_order[:, None, :], axis=2)
            test = self.lob[mapped_rows]
            trial = self.rob[mapped_rows]
            reduced += np.einsum(
                "eia,eij,ejb->ab",
                test,
                local,
                trial,
                optimize=True,
            )

        return reduced

    def extract_element_matrices(
        self,
        ubasis: Basis,
        vbasis: Optional[Basis] = None,
        **kwargs,
    ) -> ndarray:
        """Return local matrices using scikit-fem's public elemental API.
        
        TL;DR
        -----
        Return local matrices using scikit-fem's public elemental API.
        """
        test_basis = ubasis if vbasis is None else vbasis
        return self.elemental(
            ubasis,
            test_basis,
            **form_parameters(kwargs),
        ).tolocal().swapaxes(1, 2)
