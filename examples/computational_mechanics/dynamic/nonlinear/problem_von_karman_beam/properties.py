"""Constants and coefficient functions for Von Karman beam: large-amplitude vibration (written by scikit-rom studio from von_karman_beam.study.json)."""
import numpy as np
from skfem.helpers import *  # noqa: F401,F403

E, NU, RHO, B, KAPPA = 210e9, 0.30, 7800.0, 0.05, 5.0 / 6.0   # steel, width B, shear factor
L = 1.0                                     # span
A0 = 0.03                                   # amplitude given by the impulse (linear estimate)
G = E / (2.0 * (1.0 + NU))


def EA(h):
    return E * B * h


def EI(h):
    return E * B * h**3 / 12.0


def kGA(h):
    return KAPPA * G * B * h


def period(h):
    """Period of the first linear bending mode of the clamped-clamped beam (Euler-Bernoulli)."""
    return 2.0 * np.pi * L**2 / 4.730041**2 / np.sqrt(EI(h) / (RHO * B * h))


def mA(h):
    """rho A in time measured in linear periods (t = period(h) * tau)."""
    return RHO * B * h / period(h)**2


def mI(h):
    """rho I (rotary inertia) in the same time units."""
    return RHO * B * h**3 / 12.0 / period(h)**2
