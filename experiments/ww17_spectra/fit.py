"""Fit WeightWatcher's WWFit MLE and Slope MP to one complete spectrum.

Input and cutoffs are in squared singular value units. Keep the raw vector
for archiving. Slope MP requires the complete vector and internally fits
x > max(x_max, 1e-300) * 1e-12. Use the same support for WWFit, which
takes logarithms. Neither fit clips alpha or discards a leading mode.
"""

import numpy as np

from weightwatcher.WW_powerlaw import WWFit
from weightwatcher.WW_sharp_mp import (
    fit_sharp_mp, frobenius_erg, mp_table, sharp_mp_erg,
)


def fit(evals, shape):
    """Return scalar estimates and diagnostics, including failed fits.

    'ok' denotes a finite estimate (and solver convergence for Slope MP).
    'paired' additionally requires posterior k >= 1 and h >= 10, as in
    the paper. Record short tails and bound hits even outside this subset.
    All coverage fractions divide by the original smaller dimension.
    """
    x = np.asarray(evals, dtype=np.float64)
    m, n = sorted(shape)
    if m <= 0 or x.shape != (m,) or not np.all(np.isfinite(x)) or np.any(x < 0):
        raise ValueError("Expected min(shape) finite nonnegative squared singular values")
    x = np.sort(x)
    threshold = max(float(x[-1]), 1e-300) * 1e-12
    y = x[x > threshold]
    r = y.size
    out = dict(
        rank_threshold=threshold, numerical_rank=r, exact_zeros=int((x == 0).sum()),
        near_zeros=m-r-int((x == 0).sum()), nominal_q=m/n, bulk_d=None,
        ww_status="insufficient_rank", ww_small_n=(8 <= r < 20), ww_alpha=None, ww_cutoff=None,
        ww_k=None, ww_coverage=None, ww_ks=None, ww_sigma=None,
        slope_status="insufficient_rank", slope_alpha=None, slope_cutoff=None,
        slope_k=None, slope_h=None, slope_coverage=None, slope_h_coverage=None,
        slope_q=None, slope_mu=None, slope_onset=None, slope_edge=None,
        slope_overlap=None, slope_overlap_count=None, slope_tail_weight=None,
        slope_converged=None, slope_at_bound=None, slope_score=None,
        slope_cdf_rmse=None, slope_bulk_ks=None, slope_tail_ks=None,
        slope_erg_rank=None, slope_erg_gap=None, slope_erg_old_rank=None,
        slope_erg_old_gap=None, paired=False,
    )
    if r == 0:
        return out
    # Scale-free lower-quantile diagnostic over the full spectrum, including zeros.
    lo, mid = np.quantile(x, [0.1, 0.5])
    if mid > 0 and m/n >= 1e-4:
        z, cdf = mp_table(m/n)
        a, b = np.interp([0.1, 0.5], cdf, np.sqrt(z))**2
        out["bulk_d"] = float((lo / mid) * (b / a))
    if y[0] == y[-1]:
        out["ww_status"] = out["slope_status"] = "constant_spectrum"
        return out
    # WWFit's N < 20 path requires at least 8 observations and uses
    # a bias correction. Explicitly mark it when the path is used.
    if r >= 8:
        try:
            w = WWFit(y)
            if np.isfinite([w.alpha, w.D, w.sigma]).all() and w.alpha > 1:
                count = int(np.count_nonzero(y >= w.xmin))
                out.update(ww_status="ok", ww_alpha=float(w.alpha),
                           ww_cutoff=float(w.xmin), ww_k=count, ww_coverage=count/m,
                           ww_ks=float(w.D), ww_sigma=float(w.sigma))
            else:
                out["ww_status"] = "invalid_fit"
        except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
            out["ww_status"] = f"{type(exc).__name__}: {exc}"
    if r < 12:
        return out
    try:
        s = fit_sharp_mp(x, shape, backend="cpu")
    except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
        out["slope_status"] = f"{type(exc).__name__}: {exc}"
        return out

    alpha, q, mu, onset = s["alpha"], s["q"], s["bulk_mean"], s["tail_onset"]
    if not np.isfinite([alpha, q, mu, onset]).all() or alpha <= 1:
        out["slope_status"] = "invalid_fit"
        return out
    edge = float(mu * (1 + np.sqrt(q))**2)
    cutoff = max(onset, edge)
    k = int(s["posterior_k"])
    h = int(np.count_nonzero(y >= cutoff))
    out.update(
        slope_status="ok" if s["converged"] else "nonconverged",
        slope_alpha=alpha, slope_cutoff=cutoff, slope_k=k, slope_h=h,
        slope_coverage=k/m, slope_h_coverage=h/m, slope_q=q, slope_mu=mu,
        slope_onset=onset, slope_edge=edge, slope_overlap=onset < edge,
        slope_overlap_count=int(np.count_nonzero((y >= onset) & (y < edge))),
        slope_tail_weight=s["tail_weight"], slope_converged=s["converged"],
        slope_at_bound=s["alpha_at_bound"], slope_score=s["score"],
        slope_cdf_rmse=s["cdf_rmse"], slope_bulk_ks=s["bulk_weighted_ks"],
        slope_tail_ks=s["tail_ks"] if np.isfinite(s["tail_ks"]) else None,
        paired=out["ww_status"] == "ok" and s["converged"] and k >= 1 and h >= 10,
    )
    if k:
        geo = sharp_mp_erg(x, alpha, onset, k)
        old = frobenius_erg(x, k)
        for dest, src, key in [
            ("slope_erg_rank", geo, "num_ERG_spikes"),
            ("slope_erg_gap", geo, "ERG_gap"),
            ("slope_erg_old_rank", old, "num_ERG_spikes_old"),
            ("slope_erg_old_gap", old, "ERG_gap_old"),
        ]:
            if np.isfinite(src[key]):
                out[dest] = int(src[key])
    return out
