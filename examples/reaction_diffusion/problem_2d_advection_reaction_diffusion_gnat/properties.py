"""Coefficients and initial field for 2-D advection-reaction-diffusion."""

import numpy as np


DIFFUSION = 5.0e-3
REACTION = 1.5
ADVECTION_X = 0.8


def coefficients(transverse_velocity):
    return {
        "diffusion": DIFFUSION,
        "reaction": REACTION,
        "velocity_x": ADVECTION_X,
        "velocity_y": float(transverse_velocity),
    }


def initial_condition(coordinates):
    x, y = np.asarray(coordinates)
    return 0.8 * np.exp(-85.0 * ((x - 0.28) ** 2 + (y - 0.50) ** 2))
