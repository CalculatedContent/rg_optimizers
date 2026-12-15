"""Thamm conventional statistic, matching continuous powerlaw 1.5 with xmax=max(x).

Optional fast search: cc -O3 -fPIC -shared mle.c -o mle_native.so -lm
Only NumPy is required for the reference implementation.
"""
import ctypes as ct
from pathlib import Path

import numpy as np

_lib = Path(__file__).with_name("mle_native.so")
_index = None
if _lib.exists():
    _index = ct.CDLL(str(_lib.resolve())).mle_index
    _array = np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags="C_CONTIGUOUS")
    _index.argtypes = (_array, _array, ct.c_int)
    _index.restype = ct.c_int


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
    y = y[np.searchsorted(y, 0., side="right"):]
    if len(y) < 2 or y[0] == y[-1]:
        raise ValueError("Conventional MLE requires at least two distinct positive eigenvalues")
    if _index is not None:
        i = _index(y, np.log(y), len(y))
        if i >= 0:
            return _estimate(y, i)
    starts = np.r_[0, np.flatnonzero(y[1:] != y[:-1]) + 1][:-1]
    return min((_estimate(y, int(i)) for i in starts), key=lambda result: result[-1])
