"""Reduced linear form assembly.

TL;DR
-----
Reduced linear form assembly.
"""

from threading import Thread
from typing import Optional

import numpy as np
from numpy import ndarray
from skfem.assembly.basis import AbstractBasis, Basis
from skfem.assembly.form.form import FormExtraParams
from skfem.assembly.form.linear_form import LinearForm

from ._assembly import element_dof_clusters, form_parameters, reduced_dof_mapping


class LinearFormROM(LinearForm):
    """Project element linear-form contributions onto a reduced basis.
    
    TL;DR
    -----
    Project element linear-form contributions onto a reduced basis.
    """

    def __init__(
        self,
        form,
        ubasis: Basis,
        lob: ndarray,
        free_dofs: Optional[ndarray] = None,
        mean: Optional[ndarray] = None,
        nthreads: int = 0,
        dtype: np.dtype = np.float64,
    ):
        super().__init__(form, nthreads=nthreads, dtype=dtype)
        self.r_basis = np.asarray(lob)
        self.free_dofs = free_dofs
        self.mean = mean
        self.ubasis = ubasis

        if self.r_basis.ndim != 2:
            raise ValueError("lob must be a two-dimensional array.")

        self.mapping = reduced_dof_mapping(
            ubasis.N,
            free_dofs,
            (self.r_basis.shape[0],),
        )
        self.element_dofs = ubasis.element_dofs
        self.free_indices = self.mapping[self.element_dofs]
        self.mask = self.free_indices >= 0
        self.r = self.r_basis.shape[1]

        all_free = np.all(self.mask, axis=0)
        self.groupA = np.flatnonzero(all_free)
        self.groupB = np.flatnonzero(~all_free)
        self._clusters = element_dof_clusters(self.element_dofs, self.mapping)

    def _get_mapping(self, basis: Basis) -> ndarray:
        """Return the full-to-reduced row mapping used by this form."""
        return reduced_dof_mapping(
            basis.N,
            self.free_dofs,
            (self.r_basis.shape[0],),
        )

    def _element_contributions(self, element_vectors: ndarray) -> ndarray:
        result_dtype = np.result_type(
            self.dtype,
            self.r_basis.dtype,
            element_vectors.dtype,
        )
        contributions = np.zeros(
            (self.ubasis.nelems, self.r),
            dtype=result_dtype,
        )

        for elements, local_order, mapped_rows in self._clusters:
            local = np.take_along_axis(
                element_vectors[elements],
                local_order,
                axis=1,
            )
            reduced_basis = self.r_basis[mapped_rows]
            contributions[elements] = np.einsum(
                "eia,ei->ea",
                reduced_basis,
                local,
                optimize=True,
            )

        return contributions

    def assemble(self, **kwargs) -> ndarray:
        """Assemble the reduced load or residual vector.
        
        TL;DR
        -----
        Assemble the reduced load or residual vector.
        """
        element_vectors = self.extract_element_vector(self.ubasis, **kwargs)
        return self._element_contributions(element_vectors).sum(axis=0)

    def hyperreduction(self, **kwargs) -> ndarray:
        """Return per-element reduced contributions in mesh element order.
        
        TL;DR
        -----
        Return one reduced contribution for each mesh element.
        """
        element_vectors = self.extract_element_vector(self.ubasis, **kwargs)
        return self._element_contributions(element_vectors)

    def extract_element_vector(
        self,
        basis: AbstractBasis,
        **kwargs,
    ) -> ndarray:
        """Return local vectors using scikit-fem's public elemental API.
        
        TL;DR
        -----
        Return local vectors using scikit-fem's public elemental API.
        """
        return self.elemental(basis, **form_parameters(kwargs)).tolocal()

    def _kernel_qp(self, v, w, dx) -> ndarray:
        """Return per-element, per-Gauss local vector contributions."""
        val = np.asarray(self.form(*v, w) * dx, dtype=self.dtype)
        if val.ndim != 2:
            raise ValueError(
                "ECM extraction expects a 2D array with shape "
                "(n_elements, n_gauss_points) after multiplication by dx."
            )
        if val.shape == dx.shape:
            return val
        if val.shape == dx.T.shape:
            return val.T
        raise ValueError(
            f"Unexpected ECM linear kernel shape {val.shape}; "
            f"expected {dx.shape} or {dx.T.shape}."
        )

    def _threaded_kernel_qp(self, data, indices, basis_list, wdict, dx):
        for i in indices:
            data[i] = self._kernel_qp(basis_list[i], wdict, dx)

    def extract_element_vector_qp(
        self,
        basis: AbstractBasis,
        **kwargs,
    ) -> ndarray:
        """Return local vectors resolved at quadrature points.
        
        TL;DR
        -----
        Return local vectors resolved at quadrature points.
        """
        dx = basis.dx
        wdict = FormExtraParams(
            {
                **basis.default_parameters(),
                **self._normalize_asm_kwargs(form_parameters(kwargs), basis),
            }
        )
        local_data = np.zeros(
            (basis.Nbfun, basis.nelems, dx.shape[1]),
            dtype=self.dtype,
        )

        if self.nthreads <= 0:
            for i in range(basis.Nbfun):
                local_data[i] = self._kernel_qp(basis.basis[i], wdict, dx)
        else:
            chunks = np.array_split(np.arange(basis.Nbfun), self.nthreads)
            threads = [
                Thread(
                    target=self._threaded_kernel_qp,
                    args=(local_data, chunk, basis.basis, wdict, dx),
                )
                for chunk in chunks
            ]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()

        return np.transpose(local_data, (1, 0, 2))

    def hyperreduction_ecm(self, **kwargs) -> ndarray:
        """Return reduced contributions ordered by element then quadrature point.
        
        TL;DR
        -----
        Return reduced contributions ordered by element then quadrature point.
        """
        element_vectors_q = self.extract_element_vector_qp(self.ubasis, **kwargs)
        n_elements, _, n_q = element_vectors_q.shape
        rows = np.zeros(
            (n_elements, n_q, self.r),
            dtype=np.result_type(
                self.dtype,
                self.r_basis.dtype,
                element_vectors_q.dtype,
            ),
        )

        for elements, local_order, mapped_rows in self._clusters:
            local = np.take_along_axis(
                element_vectors_q[elements],
                local_order[:, :, None],
                axis=1,
            )
            reduced_basis = self.r_basis[mapped_rows]
            rows[elements] = np.einsum(
                "eia,eiq->eqa",
                reduced_basis,
                local,
                optimize=True,
            )

        return rows.reshape(n_elements * n_q, self.r)
