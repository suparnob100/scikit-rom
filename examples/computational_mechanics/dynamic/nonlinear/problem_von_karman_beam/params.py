"""Parameter samples for Von Karman beam: large-amplitude vibration (written by scikit-rom studio from von_karman_beam.study.json)."""
import numpy as np
from skrom.rom.rom_utils import generate_sobol
from skrom.workflow import train_val_test_split

PARAMETER_NAMES = ['h']
SAMPLING_KEY = '3a3e08bc8767'   # which points are run (the studio flags stored runs made with another)
# training 0.6, validation 0.2, test 0.2 of the runs (random split)
SPLIT = {"val_fraction": 0.2, "test_fraction": 0.2, "method": 'random', "seed": 0}


def split_masks(params, param_ranges):
    """Training, validation and test masks of the runs (skrom.workflow.train_val_test_split)."""
    sp = train_val_test_split(np.asarray(params, float).reshape(len(params), -1), **SPLIT,
                              param_range=np.asarray(param_ranges, float))
    return sp.as_tuple()


def parameters(N_runs=64):
    """Parameter samples (N_runs runs in all) and the training / test masks."""
    param_ranges = [(0.01, 0.03)]
    params = np.asarray(generate_sobol(len(param_ranges), N_runs, param_ranges, seed=0), dtype=float)
    train_mask, val_mask, test_mask = split_masks(params, param_ranges)
    # validation runs (val_mask) are in neither mask: the studio reads them with split_masks
    return params, param_ranges, train_mask, test_mask
