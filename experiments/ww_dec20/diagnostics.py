"""Descriptive, in-sample Pareto discrepancies on identical eigenvalues."""
import numpy as np


def common(evals, result):
    """Compare the two fitted exponents without refitting either.

    Use all eigenvalues at or above c = max(WWFit xmin, Slope MP u).
    Record c and the count even when fewer than ten survive. For each
    continuous conditional Pareto, report two-sided KS, unadjusted A^2
    with CDF clipped at 1e-12 and 1-1e-12, and natural log survival RMSE
    at midpoint ranks. These distances have no calibrated p-values.
    Spectrum entropy uses original eigenvalue mass in nats.
    """
    x = np.asarray(evals, dtype=np.float64)
    out = dict(common_n=None, common_cutoff=None, spectral_entropy=None,
               stable_rank=None, ww_common_ks=None, ww_common_ad=None,
               ww_common_log_rmse=None, slope_common_ks=None,
               slope_common_ad=None, slope_common_log_rmse=None)
    if not x.size or x.max() == 0:
        return out
    mass = x[x > 0] / x.max()
    out["stable_rank"] = float(mass.sum())
    p = mass[mass > 0] / out["stable_rank"]
    out["spectral_entropy"] = float(-np.dot(p, np.log(p)))
    if result["ww_status"] != "ok" or result["slope_status"] != "ok":
        return out

    c = float(max(result["ww_cutoff"], result["slope_cutoff"]))
    y = np.sort(x[x >= c])
    n = y.size
    out.update(common_cutoff=c, common_n=n)
    if n < 10:
        return out
    i = np.arange(1, n + 1, dtype=float)
    log_x = np.log(y / c)
    empirical = np.log((n - i + 0.5) / n)
    for name in ("ww", "slope"):
        log_survival = (1 - result[name + "_alpha"]) * log_x
        cdf = -np.expm1(log_survival)
        ks = max(np.max(i / n - cdf), np.max(cdf - (i - 1) / n))
        f = np.clip(cdf, 1e-12, 1 - 1e-12)
        ad = -n - np.mean((2*i - 1) * (np.log(f) + np.log1p(-f[::-1])))
        rmse = np.sqrt(np.mean((log_survival - empirical)**2))
        out[name + "_common_ks"] = float(ks)
        out[name + "_common_ad"] = float(ad)
        out[name + "_common_log_rmse"] = float(rmse)
    return out
