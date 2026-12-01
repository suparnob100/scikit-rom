"""Sobol parameter sampling for the transient Burgers GNAT example."""

import numpy as np
from skrom.rom.rom_utils import generate_sobol


def parameters(N_snap: int = 4):
    """Return independent Sobol training and test viscosity samples."""
    param_ranges = [(0.008, 0.022)]
    params_train = generate_sobol(1, N_snap, param_ranges, seed=0)
    params_test = generate_sobol(1, N_snap, param_ranges, seed=1)
    params = np.vstack((params_train, params_test))

    train_mask = np.zeros(params.shape[0], dtype=bool)
    train_mask[:N_snap] = True
    return params, param_ranges, train_mask, ~train_mask
