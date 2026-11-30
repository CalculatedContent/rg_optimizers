"""Compare raw and finger-clipped fits using the actual WeightWatcher 0.7.7 CPU routines."""
from functools import lru_cache
from importlib.metadata import version
import logging

import numpy as np
from weightwatcher import WeightWatcher
from weightwatcher.constants import (
    ACCURATE_SVD, CLIP_XMAX, DEFAULT_FINGER_THRESH, DEFAULT_PARAMS, EVALS_THRESH, OVER_TRAINED,
    OVER_TRAINED_THRESH, SVD_METHOD, UNDER_TRAINED, UNDER_TRAINED_THRESH, WW_POWERLAW_PACKAGE,
)
from weightwatcher.RMT_Util import fit_clipped_powerlaw


@lru_cache(maxsize=1)
def _watcher():
    if version("weightwatcher") != "0.7.7":
        raise RuntimeError("Install weightwatcher==0.7.7 to reproduce this analysis")
    return WeightWatcher()


def eigenvalues_from_matrix(weight):
    """Compute the original dense-layer WW ESD, with squared singular values and no trace rescaling."""
    if hasattr(weight, "detach"):
        weight = weight.detach().cpu().numpy()
    weight = np.asarray(weight)
    if weight.ndim != 2 or not np.issubdtype(weight.dtype, np.floating):
        raise ValueError("Expected a real, floating-point two-dimensional weight matrix")
    n, m = sorted(weight.shape, reverse=True)
    # The frozen Shakespeare code copies weights into a float32 dense layer.
    # WW promotes its dense matrix to float64 immediately before the CPU SVD.
    params = dict(DEFAULT_PARAMS, **{SVD_METHOD: ACCURATE_SVD})
    return _watcher().combined_eigenvalues([weight.astype(np.float32, copy=False)], n, m, m, params)[0]


def fit_spectrum(eigenvalues):
    """Return three records in order: off, public_max6, strict_six.

    N is the full eigenvalue count. k_public uses the package-reported convention.
    k_retained counts fitted support after slicing off the actual upper order
    statistics. num_fingers is the package's own reported count.
    """
    x = np.asarray(eigenvalues)
    if x.ndim != 1 or not np.issubdtype(x.dtype, np.number) or np.iscomplexobj(x):
        raise ValueError("Expected a one-dimensional real eigenvalue spectrum")
    x = np.sort(x.astype(np.float64, copy=False))
    if not np.isfinite(x).all() or np.any(x < 0):
        raise ValueError("Expected finite nonnegative eigenvalues")
    eligible = x[x > EVALS_THRESH]
    watcher = _watcher()

    def record(mode, alpha, D, sigma, xmin, xmax, k_public, reported, removed, raw, warning):
        retained = eligible[:len(eligible) - removed]
        if not len(retained) or not np.isclose(retained[-1], xmax, rtol=1e-13, atol=0):
            raise ValueError(f"{mode}: inconsistent upper cutoff and clipped count")
        k = int(np.count_nonzero(retained >= xmin))
        if not np.isfinite([alpha, D, sigma, xmin, xmax, raw]).all() or k < 2:
            raise ValueError(f"{mode}: invalid WW power-law fit")
        if k + removed != k_public:
            raise ValueError(f"{mode}: tail count differs from the published WW convention")
        return dict(mode=mode, N=len(x), n_eligible=len(eligible), alpha=float(alpha), D=float(D),
                    sigma=float(sigma), xmin=float(xmin), xmax=float(xmax),
                    k_public=int(k_public), k_retained=k, actual_removed=int(removed),
                    num_fingers=int(reported), raw_alpha=float(raw), status="success", warning=warning)

    rows = []
    for mode, fix in (("off", False), ("public_max6", CLIP_XMAX)):
        result = watcher.fit_powerlaw(x, fix_fingers=fix, max_fingers=6, plot=False, savefig=False,
                                      pl_package=WW_POWERLAW_PACKAGE)
        alpha, _, xmin, xmax, D, sigma, k, reported, raw, status, warning = result
        if status != "success":
            raise ValueError(f"{mode}: public WW fit failed on a spectrum of {len(eligible)} eligible values")
        # In WW 0.7.7, accepting candidate evals[:-idx] stores num_fingers=idx-1.
        removed = reported + 1 if reported > 0 else 0
        rows.append(record(mode, alpha, D, sigma, xmin, xmax, k, reported, removed,
                           alpha if not fix else raw, warning))

    fit, reported, raw = fit_clipped_powerlaw(eligible, max_fingers=7, min_alpha=2.,
                                              finger_thresh=DEFAULT_FINGER_THRESH,
                                              logger=logging.getLogger("weightwatcher"),
                                              plot=False, pl_package=WW_POWERLAW_PACKAGE)
    removed = len(eligible) - fit.N
    if not 0 <= removed <= 6 or (reported + 1 if reported else 0) != removed:
        raise ValueError("Strict clipping returned an inconsistent upper removal count")
    warning = ""
    if fit.alpha < OVER_TRAINED_THRESH:
        warning = OVER_TRAINED
    elif fit.alpha > UNDER_TRAINED_THRESH:
        warning = UNDER_TRAINED
    row = record("strict_six", fit.alpha, fit.D, fit.sigma, fit.xmin, fit.xmax,
                 np.count_nonzero(x >= fit.xmin), reported, removed, raw.alpha, warning)
    if row["k_retained"] != len(fit.data):
        raise ValueError("Strict fitted tail count disagrees with the official fit object")
    rows.append(row)
    if any(not np.isclose(r["raw_alpha"], rows[0]["alpha"], rtol=1e-12) for r in rows):
        raise ValueError("Clipped and raw fits did not start from the same exponent")
    return rows


def fit_matrix(weight):
    return fit_spectrum(eigenvalues_from_matrix(weight))
