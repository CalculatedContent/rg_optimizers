"""Historical, xmax-normalized MLE as in real_thamm/mle.py at e4f34b13b1."""

import numpy as np


def _estimate(y, i):
    x = y[i:]
    k = len(x)
    # powerlaw 1.5 uses the ordinary, continuous MLE even with xmax.
    alpha = 1 + k / np.log(x / x[0]).sum()
    # Left empirical CDF at each distinct observation, retaining all ties
    # in the sample size. This is the one-rank convention of powerlaw 1.5.
    idx = np.flatnonzero(np.r_[True, x[1:] != x[:-1]])
    left = (idx + i) / len(y)
    left = (left - left[0]) / (1 - left[0])
    model = 1 - (x[idx] / x[0]) ** (1 - alpha)
    d = np.max(np.abs(model / model[-1] - left))
    if not (np.isfinite(d) and np.isfinite(alpha) and alpha > 1):
        raise ValueError("Unresolved conventional MLE")
    return float(alpha), float(x[0]), k, float(d)


def fit(x):
    """Return alpha, xmin, number of tail observations, and fitted KS distance."""
    y = np.ascontiguousarray(x, dtype=np.float64)
    if y.ndim != 1 or not np.isfinite(y).all() or np.any(y < 0):
        raise ValueError("Expected a nonnegative finite eigenvalue vector")
    if np.any(y[1:] < y[:-1]):
        y = np.sort(y)
    y = y[np.searchsorted(y, 0.0, side="right") :]
    if len(y) < 2 or y[0] == y[-1]:
        raise ValueError("Conventional MLE requires at least two distinct positive eigenvalues")
    starts = np.r_[0, np.flatnonzero(y[1:] != y[:-1]) + 1][:-1]
    return min((_estimate(y, int(i)) for i in starts), key=lambda result: result[-1])
