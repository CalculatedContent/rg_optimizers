"""Fit guard error = floor + A (n / n_min)^(-beta), separately by outcome.

Usage: python audit_fit.py [results.csv] [val_error blind_error ...]
CSV columns: seed, n (examples), and error rates in [0, 1]. Writes JSON to stdout.
Requires NumPy and SciPy. No selection of models or hyperparameters on the test set.
"""
import csv
from itertools import combinations_with_replacement
import json
from math import factorial, prod
import sys
import numpy as np
from scipy.optimize import minimize_scalar

SIZES = (500, 1000, 2000, 4000, 8000)


def fit(n, y):
    """Profile constrained least squares using q=2^(-beta), including both limits.

    The floor and amplitude are nonnegative and the fitted rate at the smallest
    included size cannot exceed one. For each q, check the unconstrained minimum
    and the three edges of this triangle. Refine local minima of the profile.
    """
    n, y = np.asarray(n, float), np.asarray(y, float)
    if not (n.shape == y.shape and np.all(np.diff(n) > 0) and n[0] > 0
            and np.all((0 <= y) & (y <= 1))):
        raise ValueError('Supply sorted positive sizes and matching error rates in [0,1].')
    p = np.log2(n / n[0])
    mean = y.mean()
    centered = y - mean
    null_sse = float(centered @ centered)

    def profile(q):
        z = np.atleast_1d(q)[:, None] ** p
        m = z.mean(axis=1)
        c = z - m[:, None]
        a = (c @ centered) / np.maximum((c*c).sum(1), 1e-30)
        f = mean - a*m
        a0 = np.clip((z @ y) / (z*z).sum(1), 0, 1)
        w = 1-z
        a1 = np.clip((w @ (1-y)) / np.maximum((w*w).sum(1), 1e-30), 0, 1)
        fs = np.stack([np.full_like(m, mean), np.zeros_like(m), 1-a1, f])
        aa = np.stack([np.zeros_like(m), a0, a1, a])
        sse = ((fs[..., None]+aa[..., None]*z-y)**2).sum(-1)
        sse[3, (f < 0) | (a < 0) | (f+a > 1)] = np.inf
        k = sse.argmin(0), np.arange(len(m))
        return sse[k], fs[k], aa[k]

    qgrid = np.linspace(0, 1, 513)
    s = profile(qgrid)[0]
    q = float(qgrid[s.argmin()])
    best = float(s.min())
    hits = np.where((s[1:-1] <= s[:-2]) & (s[1:-1] <= s[2:])
                    & (s[1:-1] < null_sse - 1e-15))[0] + 1
    brackets = [(qgrid[i-1], qgrid[i+1]) for i in hits]
    if s[0] < s[1]:
        brackets.append((0., qgrid[1]))
    if s[-1] < s[-2]:
        brackets.append((qgrid[-2], 1.))
    for interval in brackets:
        opt = minimize_scalar(lambda x: profile(x)[0][0], method='bounded',
                              bounds=interval, options={'xatol': 1e-13})
        if opt.fun < best:
            best, q = float(opt.fun), float(opt.x)
    best, floor, amplitude = (float(col[0]) for col in profile(q))
    if null_sse-best <= 1e-15:
        status, beta, floor, amplitude, best = 'constant', None, float(mean), 0., null_sse
    elif q <= 1e-8:
        status, beta = 'infinite_beta_limit', None
    else:
        status, beta = 'finite', float(-np.log2(q))
    return dict(beta=beta, status=status, floor=floor, amplitude=amplitude,
                n_ref=int(n[0]), floor_zero=bool(floor < 1e-9),
                fitted_rates=(floor+amplitude*q**p).tolist(),
                rmse=float(np.sqrt(best/len(y))),
                r2=None if null_sse <= 1e-15 else float(1-best/null_sse))


def interval(samples):
    if not samples:
        return None
    return np.quantile(samples, [.025, .5, .975], method='inverted_cdf').tolist()


def audit(n, errors):
    """Paired bootstrap enumerates all ordered draws exactly at five seeds.

    All sizes from a seed travel together. The test prompts are held fixed.
    Percentiles are descriptive, especially with five seeds and boundary fits.
    """
    n, errors = np.asarray(n), np.asarray(errors, float)
    count = len(errors)
    if count != 5 or errors.shape != (count, len(n)) or not np.all((errors>=0)&(errors<=1)):
        raise ValueError('Expected five complete seed-by-size rows of error rates.')
    y = errors.mean(axis=0)
    loo = {int(x): fit(np.delete(n, i), np.delete(y, i)) for i,x in enumerate(n)}
    counts = dict(constant=0, infinite_beta_limit=0, finite=0)
    finite_betas, drops = [], []
    zero_count = 0
    # 126 unique multisets, weighted by the number of orderings (3125 total).
    for indices in combinations_with_replacement(range(count), count):
        weights = np.bincount(indices, minlength=count)
        freq = factorial(count) // prod(factorial(int(m)) for m in weights)
        row = weights @ errors/count
        f = fit(n, row)
        counts[f['status']] += freq
        drops.extend([row[0]-row[-1]] * freq)
        if f['status'] == 'finite':
            finite_betas.extend([f['beta']]*freq)
            if f['floor_zero']:
                zero_count += freq
    assert sum(counts.values()) == count**count
    return dict(n=n.tolist(), mean_error=y.tolist(), sd_error=errors.std(0,ddof=1).tolist(),
                fit=fit(n,y), leave_one_size_out=loo,
                bootstrap=dict(draws=count**count, fit_counts=counts,
                               finite_with_floor_zero=zero_count,
                               beta_percentiles_conditional_on_finite=interval(finite_betas),
                               first_minus_last_error_percentiles=interval(drops)))


def main(path='results.csv', *metrics):
    with open(path, newline='') as src:
        rows = list(csv.DictReader(src))
    get = {(int(r['seed']), int(r['n'])):r for r in rows if int(r['n']) in SIZES}
    seeds = sorted(set(s for s,n in get))
    if len(seeds)!=5 or len(get)!=25 or sum(int(r['n']) in SIZES for r in rows)!=25:
        raise ValueError('Expected exactly one observation per seed at each of the five sizes.')
    report = dict(seeds=seeds, bootstrap_percentiles=[2.5, 50, 97.5])
    for col in metrics or ['val_error', 'blind_error']:
        report[col] = audit(SIZES, [[float(get[s,n][col]) for n in SIZES] for s in seeds])
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
    main(*sys.argv[1:])
