"""Physical data for the transient viscous Burgers equation."""

import numpy as np


def viscosity(value):
    return float(value)


def initial_condition(coordinates):
    return np.sin(np.pi * np.asarray(coordinates))
