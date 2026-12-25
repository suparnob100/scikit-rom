"""Uniform heat source of strength 1."""

from skfem import LinearForm


@LinearForm
def source(v, w):
    return 1.0 * v
