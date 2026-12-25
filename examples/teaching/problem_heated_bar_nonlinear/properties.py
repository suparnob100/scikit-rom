"""Conductivity of the bar. It grows with the temperature u, so the problem is nonlinear."""


def conductivity(u, mu):
    return 1.0 + mu * u


def conductivity_slope(u, mu):
    """Derivative of the conductivity with respect to u."""
    return mu
