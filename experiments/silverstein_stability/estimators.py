"""Factorial sensitivity design, CPU float64. See README for the estimands."""
import time
import numpy as np
from scipy.optimize import least_squares
from ww import WW_silverstein as ww
from ss_forward import forward

VARIANTS = ('joint', 'joint_refined', 'cdf_coarse', 'cdf', 'weighted')
FIXED = ww.DEFAULT_ALPHA_STARTS
LABELS = tuple(f'a{x:g}' for x in FIXED)
SEEDS = ('sharp_mp', 'mle', 'hill20')
# One-at-a-time changes at the release alpha. Baseline is a2.4.
EXTRA = {'mass_low': (.10, 1., 1.5), 'mass_high': (.70, 1., 1.5),
         'scale_low': (.25, .5, 1.5), 'scale_high': (.25, 2., 1.5),
         'onset_low': (.25, 1., 1.1), 'onset_high': (.25, 1., 5.)}
DEFAULT = (.25, 1., 1.5)


def eligibility(y, m, n):
    if y.shape != (m,) or not 0 < m <= n or not np.all(np.isfinite(y)):
        raise ValueError("Inputs must be the complete finite spectrum")
    if m < 20:
        return 'fewer_than_20_modes'
    if y.max() <= 0 or y.min() <= 1e-12 * y.max():
        return 'unresolved_rank'
    return 'eligible'


def seeds(y, n):
    # Keep strict seeds separate. An unavailable Slope-MP fit must not be
    # replaced with an MLE fit in a paired sensitivity comparison.
    result = {}
    for method in SEEDS:
        try:
            if method == 'hill20':
                k = max(8, int(np.ceil(.2 * len(y))))
                raw = 1 + k / np.log(y[-k:] / y[-k-1]).sum()
            else:
                _, raw = ww._data_start(method, y, n, 'cpu')
            result[method] = float(raw) if np.isfinite(raw) and raw > 1 else None
        except (ValueError, FloatingPointError, OverflowError):
            result[method] = None
    return result


def fit(y, n, variant, raw, init=DEFAULT):
    """One bounded solve. y is the sorted spectrum. All costs are within-variant."""
    if variant not in VARIANTS:
        raise ValueError(variant)
    if raw is None:
        return dict(status='no_seed')
    t0 = time.process_time()
    a = np.clip(raw, 1.08, 6.5)
    scale, m = float(np.median(y)), len(y)
    x, c = y / scale, m / n
    u = (np.arange(m) + .5) / m
    win = min(12, max(3, m // 8))
    refined = variant in ('joint_refined', 'cdf', 'weighted')
    joint = variant.startswith('joint')
    weights = 2 / np.sqrt(np.maximum(u * (1 - u), .01)) if variant == 'weighted' else 4.
    mass, sf, ratio = init
    low = np.array([1.08, .001, np.log(max(x[0] * .1, 1e-10)), 0.])
    high = np.array([6.5, .999, np.log(x[-1] * 2), np.log(20.)])
    initial = [a, mass, np.log(sf * x[:int(.75*m)].mean()), np.log(ratio)]
    p0 = np.clip(initial, low + 1e-6, high - 1e-6)

    def predict(p, grid):
        tau, w = ww._population(p, np)
        z, f, valid = forward(tau, w, c, refine_bulk=grid)
        return np.interp(x, z, f, left=0., right=1.), valid

    def residual(p):
        cf, valid = predict(p, refined)
        r = weights * (cf - u)
        if joint:
            r = np.concatenate((r, .25 * np.log(
                np.maximum(cf[win:] - cf[:-win], 1e-9) / (win / m))))
        return r if valid and np.isfinite(r).all() else np.full_like(r, 8.)

    base = dict(raw=float(raw), start=float(a), clipped=bool(raw != a),
                start_mass=mass, start_scale=float(np.exp(p0[2])*scale), start_ratio=ratio)
    try:
        sol = least_squares(residual, p0, bounds=(low, high), diff_step=3e-3,
                            loss='soft_l1', ftol=5e-4, max_nfev=120)
        cf, valid = predict(sol.x, refined)
        # Compare all fits on one common refined grid. Retain the native KS too.
        common, valid_common = (cf, valid) if refined else predict(sol.x, True)
    except (FloatingPointError, OverflowError, ValueError, np.linalg.LinAlgError) as exc:
        return dict(**base, status='solver_error', error=str(exc), cpu_s=time.process_time()-t0)
    alpha, frac, ls, lr = map(float, sol.x)
    k = round(m * frac)
    status = ('unresolved' if not valid or not valid_common or not np.isfinite(sol.cost)
              else 'nonconverged' if not sol.success else 'tiny_tail' if k < 2 else 'ok')
    return dict(**base, status=status, alpha=alpha, k=k, fraction=frac,
                scale=float(scale*np.exp(ls)), ratio=float(np.exp(lr)),
                bound=bool(alpha <= 1.08001 or alpha >= 6.49999),
                native_ks=float(np.max(np.abs(cf-u))+.5/m),
                ks=float(np.max(np.abs(common-u))+.5/m),
                rmse=float(np.mean((common-u)**2)**.5), cost=float(sol.cost),
                nfev=sol.nfev, cpu_s=time.process_time()-t0)


def run_one(item):
    meta, y, variants, extra = item
    y = np.sort(np.asarray(y, dtype=float))
    n = meta['n']
    screen = eligibility(y, meta['m'], n)
    result = dict(meta=meta, screen=screen, extra=extra, rows=[])
    if screen != 'eligible':
        return result
    starts = {**dict(zip(LABELS, FIXED)), **seeds(y, n)}
    if extra:
        starts.update({s: 2.4 for s in EXTRA})
    for variant in variants:
        for label, raw in starts.items():
            row = fit(y, n, variant, raw, EXTRA.get(label, DEFAULT))
            result['rows'].append(dict(variant=variant, label=label, **row))
    return result
