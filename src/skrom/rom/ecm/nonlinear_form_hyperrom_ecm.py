"""ECM hyper-reduction for scikit-fem ``NonlinearForm`` objects.

TL;DR
-----
Weight a nonlinear energy at ECM-selected quadrature points, then project its
autodifferentiated residual and tangent onto the reduced basis.
"""

from __future__ import annotations

import numpy as np

from .._assembly import reduced_dof_mapping
from .helpers import active_ecm_elements, dense_ecm_weights


class NonlinearFormHYPERROM_ecm:
    """ECM-weighted nonlinear residual and consistent tangent assembly."""

    method = "ecm"

    def __init__(
        self,
        form,
        gauss_weight,
        basis,
        reduced_basis,
        *,
        free_dofs=None,
        dtype=np.float64,
    ):
        """Initialize a single-field nonlinear ECM form."""
        from skfem.autodiff import NonlinearForm

        self.form = form
        self.basis = basis
        self.reduced_basis = np.asarray(reduced_basis)
        self.dtype = dtype
        if self.reduced_basis.ndim != 2:
            raise ValueError("reduced_basis must be two-dimensional.")

        mapping = reduced_dof_mapping(
            basis.N,
            free_dofs,
            (self.reduced_basis.shape[0],),
        )
        self.projector = np.zeros(
            (basis.N, self.reduced_basis.shape[1]),
            dtype=self.reduced_basis.dtype,
        )
        active_dofs = mapping >= 0
        self.projector[active_dofs] = self.reduced_basis[
            mapping[active_dofs]
        ]

        self.weights = dense_ecm_weights(
            gauss_weight,
            basis.nelems,
            basis.dx.shape[1],
            dtype=dtype,
        )
        self.active_elements = active_ecm_elements(self.weights)
        self.active_basis = basis.with_elements(self.active_elements)
        self.active_weights = self.weights[self.active_elements]

        original = form.form

        def weighted_energy(u, w):
            return w.cubature_weight * original(u, w)

        self.weighted_form = NonlinearForm(
            weighted_energy,
            hessian=True,
            dtype=dtype,
        )

    def assemble(self, x, **kwargs):
        """Return the ECM-reduced tangent and residual."""
        tangent, correction_rhs = self.weighted_form.assemble(
            self.active_basis,
            x=np.asarray(x),
            cubature_weight=self.active_weights,
            **kwargs,
        )
        residual = -np.asarray(correction_rhs)
        return (
            self.projector.T @ (tangent @ self.projector),
            self.projector.T @ residual,
        )

    def residual(self, x, **kwargs):
        """Return only the ECM-reduced residual."""
        return self.assemble(x, **kwargs)[1]


__all__ = ["NonlinearFormHYPERROM_ecm"]
