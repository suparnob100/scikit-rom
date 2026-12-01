"""Parameter sampling for the beam-buckling example.

TL;DR
-----
Sample Poisson's ratio as the material parameter.
"""

import numpy as np
from skrom.rom.rom_utils import generate_sobol


def parameters(N_snap: int = 4):
    """Return independent Sobol training and test Poisson ratios."""
    param_ranges = [(0.15, 0.45)]
    params_train = generate_sobol(1, N_snap, param_ranges, seed=0)
    params_test = generate_sobol(1, N_snap, param_ranges, seed=1)
    params = np.vstack((params_train, params_test))

    train_mask = np.zeros(params.shape[0], dtype=bool)
    train_mask[:N_snap] = True
    return params, param_ranges, train_mask, ~train_mask
