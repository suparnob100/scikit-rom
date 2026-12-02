"""Parameter samples for Thermal device with a stretched cooling channel (written by scikit-rom studio from affine_device.study.json)."""
import numpy as np
from skrom.rom.rom_utils import generate_lhs

PARAMETER_NAMES = ['d', 'Pe', 'k3']
SAMPLING_KEY = '7ef0d8fcc816'   # which points are run (the studio flags stored runs made with another)


def parameters(N_snap=100):
    """Parameter samples and train / test masks (training samples first, then test samples)."""
    param_ranges = [(0.0, 0.6), (1.0, 20.0), (2.0, 50.0)]
    params_train = generate_lhs(len(param_ranges), N_snap, param_ranges, seed=0)
    params_test = generate_lhs(len(param_ranges), N_snap, param_ranges, seed=1)
    params = np.vstack([params_train, params_test])
    train_mask = np.zeros(len(params), dtype=bool)
    train_mask[:N_snap] = True
    test_mask = ~train_mask
    return np.asarray(params, dtype=float), param_ranges, train_mask, test_mask
