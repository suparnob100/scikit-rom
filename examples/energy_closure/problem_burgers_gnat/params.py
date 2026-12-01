"""Parameter samples for 1D viscous Burgers (implicit Euler, GNAT) (written by scikit-rom studio from burgers_gnat.study.json)."""
import numpy as np
from skrom.rom.rom_utils import generate_sobol

PARAMETER_NAMES = ['nu']
SAMPLING_KEY = '09925881ca67'   # which points are run (the studio flags stored runs made with another)


def parameters(N_snap=16):
    """Parameter samples and train / test masks (training samples first, then test samples)."""
    param_ranges = [(0.008, 0.022)]
    params_train = generate_sobol(len(param_ranges), N_snap, param_ranges, seed=0)
    params_test = generate_sobol(len(param_ranges), N_snap, param_ranges, seed=1)
    params = np.vstack([params_train, params_test])
    train_mask = np.zeros(len(params), dtype=bool)
    train_mask[:N_snap] = True
    test_mask = ~train_mask
    return np.asarray(params, dtype=float), param_ranges, train_mask, test_mask
