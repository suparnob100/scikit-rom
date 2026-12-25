"""Training and test values of mu."""

import numpy as np

MU_RANGE = (0.0, 10.0)


def parameters(n_samples):
    """``n_samples`` equally spaced training values, and 20 random test values not used for training."""
    train = np.linspace(*MU_RANGE, n_samples)
    test = np.random.default_rng(0).uniform(*MU_RANGE, 20)
    params = np.concatenate([train, test])[:, None]
    train_mask = np.arange(len(params)) < n_samples
    return params, [MU_RANGE], train_mask, ~train_mask
