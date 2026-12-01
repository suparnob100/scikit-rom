"""Parameter samples for 2D transient heat with a Gaussian source (written by scikit-rom studio from transient_heat.study.json)."""
import numpy as np
from skrom.rom.rom_utils import generate_sobol

PARAMETER_NAMES = ['k', 'q']
SAMPLING_KEY = 'eb22cb8396a0'   # which points are run (the studio flags stored runs made with another)


def parameters(N_snap=16):
    """Parameter samples and train / test masks (training samples first, then test samples)."""
    param_ranges = [(0.1, 5.0), (0.0, 5.0)]
    params_train = generate_sobol(len(param_ranges), N_snap, param_ranges, seed=0)
    params_test = generate_sobol(len(param_ranges), N_snap, param_ranges, seed=1)
    params = np.vstack([params_train, params_test])
    train_mask = np.zeros(len(params), dtype=bool)
    train_mask[:N_snap] = True
    test_mask = ~train_mask
    return np.asarray(params, dtype=float), param_ranges, train_mask, test_mask
