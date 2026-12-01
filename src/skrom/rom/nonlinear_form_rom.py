"""Reduced residual snapshots for scikit-fem ``NonlinearForm`` objects.

TL;DR
-----
Project an autodifferentiated first variation at every element and quadrature
point so ECM can train from the same nonlinear energy used by the FOM.
"""

from __future__ import annotations

import numpy as np
from skfem.assembly.form.form import FormExtraParams

from ._assembly import form_parameters, reduced_dof_mapping


class NonlinearFormROM:
    """Extract quadrature-resolved reduced residual contributions."""

    def __init__(self, form, basis, reduced_basis, free_dofs=None):
        """Initialize a single-field nonlinear reduced form."""
        self.form = form
        self.basis = basis
        self.reduced_basis = np.asarray(reduced_basis)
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
        active = mapping >= 0
        self.projector[active] = self.reduced_basis[mapping[active]]

    @staticmethod
    def _jax_field(field):
        from jax import numpy as jnp
        from skfem.autodiff import JaxDiscreteField

        return JaxDiscreteField(
            *tuple(
                jnp.asarray(value) if value is not None else None
                for value in field.astuple
            )
        )

    def hyperreduction_ecm(self, x, **kwargs):
        """Return projected residual contributions by element and Gauss point."""
        from jax import jvp

        basis = self.basis
        state = (self._jax_field(basis.interpolate(np.asarray(x))),)
        defaults = basis.default_parameters()
        parameters = FormExtraParams(
            {
                **{
                    name: self._jax_field(field)
                    for name, field in defaults.items()
                },
                **self.form._normalize_asm_kwargs(
                    form_parameters(kwargs),
                    basis,
                ),
            }
        )

        local = np.empty(
            (basis.Nbfun, basis.nelems, basis.dx.shape[1]),
            dtype=float,
        )
        for index, test_function in enumerate(basis.basis):
            direction = tuple(self._jax_field(field) for field in test_function)
            variation = jvp(
                lambda unknown: self.form.form(*unknown, parameters),
                (state,),
                (direction,),
            )[1]
            local[index] = np.asarray(variation) * basis.dx

        local = np.transpose(local, (1, 0, 2))
        element_projector = self.projector[basis.element_dofs.T]
        contributions = np.einsum(
            "eir,eiq->eqr",
            element_projector,
            local,
            optimize=True,
        )
        return contributions.reshape(
            basis.nelems * basis.dx.shape[1],
            self.reduced_basis.shape[1],
        )


__all__ = ["NonlinearFormROM"]
