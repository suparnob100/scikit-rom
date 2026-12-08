"""Train / validation / test splits for parameter samples.

TL;DR
-----
Three-way boolean masks over a parameter list, so the number of POD modes,
the hyper-reduction tolerance and other choices are tuned on a validation
set and the test set is touched only once.

Notes
-----
``fom_simulation`` and ``rom_simulation`` keep their two-way
``train_mask`` / ``test_mask``. A validation mask is passed to
``rom_simulation(test_mask=val_mask, ...)`` to evaluate on it, which needs no
change to the existing classes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SPLIT_METHODS = ("random", "stratified", "extrapolation", "ordered")


@dataclass(frozen=True)
class Split:
    """Three disjoint boolean masks over the same parameter list."""

    train: np.ndarray
    val: np.ndarray
    test: np.ndarray
    method: str = "random"

    def __post_init__(self):
        n = len(self.train)
        for name in ("val", "test"):
            if len(getattr(self, name)) != n:
                raise ValueError("train, val and test masks must have the same length")
        overlap = (self.train & self.val) | (self.train & self.test) | (self.val & self.test)
        if overlap.any():
            raise ValueError("train, val and test masks overlap")

    @property
    def counts(self):
        return {"train": int(self.train.sum()), "val": int(self.val.sum()), "test": int(self.test.sum())}

    def summary(self):
        """One line for reports: what each set was used for."""
        c = self.counts
        return (
            f"{c['train']} training samples built the basis, {c['val']} validation samples "
            f"chose its size, and {c['test']} test samples were used once for the final "
            f"error ({self.method} split)."
        )

    def as_tuple(self):
        return self.train, self.val, self.test


def _normalized(params, param_range=None):
    p = np.asarray(params, dtype=float)
    if p.ndim == 1:
        p = p[:, None]
    if param_range is not None:
        rng = np.asarray(param_range, dtype=float).reshape(-1, 2)
        lo, hi = rng[:, 0], rng[:, 1]
    else:
        lo, hi = p.min(axis=0), p.max(axis=0)
    span = np.where(hi > lo, hi - lo, 1.0)
    return (p - lo) / span


def _counts(n, val_fraction, test_fraction):
    if not (0 <= val_fraction < 1 and 0 <= test_fraction < 1 and val_fraction + test_fraction < 1):
        raise ValueError("val_fraction and test_fraction must be in [0, 1) with a sum below 1")
    n_val = int(round(n * val_fraction))
    n_test = int(round(n * test_fraction))
    # a share above zero never rounds to an empty set while a training sample is left: 8 samples at 5 % test
    # would otherwise have no test set at all
    if test_fraction > 0 and n_test == 0 and n - n_val >= 2:
        n_test = 1
    if val_fraction > 0 and n_val == 0 and n - n_test >= 2:
        n_val = 1
    if n - n_val - n_test < 1:
        raise ValueError("the split leaves no training samples")
    return n_val, n_test


def _masks(n, val_idx, test_idx):
    val = np.zeros(n, dtype=bool)
    test = np.zeros(n, dtype=bool)
    val[np.asarray(val_idx, dtype=int)] = True
    test[np.asarray(test_idx, dtype=int)] = True
    return ~(val | test), val, test


def train_val_test_split(
    params,
    val_fraction=0.2,
    test_fraction=0.2,
    *,
    method="random",
    seed=0,
    param_range=None,
    n_strata=4,
):
    """Split parameter samples into train, validation and test masks.

    Parameters
    ----------
    params : array_like, shape (n_samples, n_params)
        Parameter list, for example ``rom_data.param_list``.
    val_fraction, test_fraction : float
        Fractions of all samples assigned to validation and test.
    method : {"random", "stratified", "extrapolation", "ordered"}
        ``random`` draws uniformly. ``stratified`` bins every parameter into
        ``n_strata`` equal intervals and draws from each cell in proportion.
        ``extrapolation`` puts the samples farthest from the centre of the
        box in test, the next ring in validation, so test measures how the ROM
        extrapolates. ``ordered`` keeps the sample order (for example a time or
        load-step parameter): train first, then validation, then test.
    seed : int
        Seed for the random draws.
    param_range : array_like, shape (n_params, 2), optional
        Box used to normalize parameters. Defaults to the sample min and max.
    n_strata : int
        Intervals per parameter for ``stratified``.

    Returns
    -------
    Split
    """
    if method not in SPLIT_METHODS:
        raise ValueError(f"method must be one of {SPLIT_METHODS}")
    p = _normalized(params, param_range)
    n = len(p)
    n_val, n_test = _counts(n, val_fraction, test_fraction)
    rng = np.random.default_rng(seed)

    if method == "random":
        order = rng.permutation(n)
        val_idx, test_idx = order[:n_val], order[n_val:n_val + n_test]
    elif method == "ordered":
        n_train = n - n_val - n_test
        val_idx = np.arange(n_train, n_train + n_val)
        test_idx = np.arange(n_train + n_val, n)
    elif method == "extrapolation":
        # Chebyshev distance from the box centre: the outer shell is test.
        dist = np.max(np.abs(p - 0.5), axis=1) + 1e-9 * rng.random(n)
        order = np.argsort(-dist)
        test_idx, val_idx = order[:n_test], order[n_test:n_test + n_val]
    else:  # stratified
        cells = np.clip((p * n_strata).astype(int), 0, n_strata - 1)
        keys = np.ravel_multi_index(cells.T, (n_strata,) * p.shape[1])
        val_idx, test_idx = [], []
        # Largest-remainder allocation so totals match the requested counts.
        groups = [np.flatnonzero(keys == k) for k in np.unique(keys)]
        for want, out in ((n_test, test_idx), (n_val, val_idx)):
            avail = [np.setdiff1d(g, test_idx + val_idx) for g in groups]
            sizes = np.array([len(a) for a in avail], dtype=float)
            if sizes.sum() == 0 or want == 0:
                continue
            quota = want * sizes / sizes.sum()
            take = np.floor(quota).astype(int)
            for j in np.argsort(-(quota - take))[: want - take.sum()]:
                take[j] += 1
            for a, t in zip(avail, take):
                out.extend(rng.permutation(a)[: min(t, len(a))].tolist())
    return Split(*_masks(n, val_idx, test_idx), method=method)


def split_from_masks(train_mask, test_mask, val_fraction=0.25, *, seed=0, params=None, method="random"):
    """Carve a validation set out of an existing two-way split.

    The examples' ``params.py`` return ``train_mask, test_mask``. This keeps
    their test set untouched and moves ``val_fraction`` of the training
    samples to validation.

    Parameters
    ----------
    train_mask, test_mask : array_like of bool
    val_fraction : float
        Fraction of the *training* samples moved to validation.
    params : array_like, optional
        Needed only for ``method="stratified"`` or ``"extrapolation"``.
    """
    train = np.asarray(train_mask, dtype=bool)
    test = np.asarray(test_mask, dtype=bool)
    idx = np.flatnonzero(train)
    if method != "random" and params is None:
        raise ValueError(f"method={method!r} needs params; pass params=... or use method='random'")
    if method == "random":
        rng = np.random.default_rng(seed)
        n_val = int(round(len(idx) * val_fraction))
        pick = rng.permutation(idx)[:n_val]
    else:
        sub = train_val_test_split(np.asarray(params)[idx], val_fraction, 0.0, method=method, seed=seed)
        pick = idx[sub.val]
    val = np.zeros_like(train)
    val[pick] = True
    return Split(train & ~val, val, test & ~val, method=f"{method} (validation from training)")


def kfold_masks(mask, k=5, *, seed=0):
    """Yield ``(train, val)`` mask pairs for k-fold cross-validation.

    Only samples where ``mask`` is True are folded, so the test set stays out.
    """
    idx = np.flatnonzero(np.asarray(mask, dtype=bool))
    if k < 2 or k > len(idx):
        raise ValueError("k must be between 2 and the number of samples")
    folds = np.array_split(np.random.default_rng(seed).permutation(idx), k)
    n = len(mask)
    for f in folds:
        val = np.zeros(n, dtype=bool)
        val[f] = True
        yield np.asarray(mask, dtype=bool) & ~val, val


__all__ = ["SPLIT_METHODS", "Split", "kfold_masks", "split_from_masks", "train_val_test_split"]
