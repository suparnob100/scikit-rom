"""Parameter samples for Clamped 3D beam with Lamé parameters and three face loads (written by scikit-rom studio from beam_lame.study.json)."""
import numpy as np
from skrom.rom.rom_utils import generate_lhs

PARAMETER_NAMES = ['E', 'nu', 'q_top', 'q_left', 'q_right']
SAMPLING_KEY = 'f7f2f70bde90'   # which points are run (the studio flags stored runs made with another)
TRAIN_SHARE = 0.5   # share of the runs that train; the rest are test runs


def parameters(N_runs=200):
    """Parameter samples (N_runs runs: training first, then test) and the training / test masks."""
    param_ranges = [(10.0, 90.0), (0.25, 0.42), (-4.0, 4.0), (-4.0, 4.0), (-4.0, 4.0)]
    # the rest are test runs (a single run, asked for the ranges, is a training run)
    n_train = N_runs if N_runs < 2 else min(N_runs - 1, max(1, round(N_runs * TRAIN_SHARE)))
    n_test = N_runs - n_train
    params_train = np.asarray(generate_lhs(len(param_ranges), n_train, param_ranges, seed=0), dtype=float).reshape(n_train, -1)
    params_test = (np.asarray(generate_lhs(len(param_ranges), n_test, param_ranges, seed=1), dtype=float).reshape(n_test, -1)
                   if n_test else np.empty((0, params_train.shape[1])))
    params = np.vstack([params_train, params_test])
    train_mask = np.zeros(len(params), dtype=bool)
    train_mask[:n_train] = True
    test_mask = ~train_mask
    return np.asarray(params, dtype=float), param_ranges, train_mask, test_mask
