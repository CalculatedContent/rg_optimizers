"""Independent controls for testing population alpha and initialization stability.

The density exponent is alpha. Thus the Pareto survival exponent is alpha - 1.
There are two distinct accuracy experiments. A noiseless high-resolution
reference uses the 40-atom Pareto quadrature in the fitted model. A separate
finite-sample Wishart experiment uses independent, continuous Pareto draws
without quadrature. The white and lognormal cases have no target exponent.
"""
from __future__ import annotations

import numpy as np


def reference_cdf(tau, weights, c, points=8192):
    """Solve the Silverstein boundary equation on a dense, independent grid.

    Use complex arithmetic for the log potential and arithmetic bisection
    for Im(u)^2. This implementation never calls the estimator's forward map.
    Log-spaced real coordinates cover the bulk and extra points resolve
    the narrow bands near isolated population atoms.
    """
    t, w = np.asarray(tau, float), np.asarray(weights, float)
    if (t.ndim != 1 or not len(t) or t.shape != w.shape or
            not np.all(np.isfinite(t) & (t > 0) & np.isfinite(w) & (w > 0))
            or not 0 < c <= 1):
        raise ValueError("Expected positive atoms, positive weights and 0 < c <= 1")
    w = w / w.sum()
    a = np.geomspace(t.min() * 1e-9, t.max() * 4, points)
    local = t[:, None] * (1 + np.sqrt(c * w[:, None]) * np.linspace(-1.5, 1.5, 65))
    a = np.unique(np.r_[a, local[local > 0]])
    # Unknown r = (Im(u)/Re(u))**2, which avoids scale loss near a=0.
    ratio = t[None, :] / a[:, None]
    d2 = (1 - ratio) ** 2
    num = c * w * ratio**2
    lo = np.zeros_like(a)
    # At r = sum(num), sum(num/(d2+r)) <= 1, bracketing every root.
    hi = num.sum(axis=1)
    active = (num / np.maximum(d2, 1e-200)).sum(axis=1) > 1
    b = np.zeros_like(a)
    d2, num = d2[active], num[active]
    lo, hi = lo[active], hi[active]
    for _ in range(50):
        mid = (lo + hi) / 2
        above = (num / (d2 + mid[:, None])).sum(axis=1) > 1
        lo = np.where(above, mid, lo)
        hi = np.where(above, hi, mid)
    b[active] = a[active] * np.sqrt((lo + hi) / 2)
    u = a + 1j * b
    delta = u[:, None] - t
    z = (u + c * (w * t * u[:, None] / delta).sum(axis=1)).real
    prob = 1 + ((-z / u).imag - (1 - c) * np.angle(u)
                - c * (w * np.angle(delta)).sum(axis=1)) / (np.pi * c)
    valid = np.isfinite(z) & np.isfinite(prob) & (z > 0)
    idx = np.flatnonzero(valid)[np.argsort(z[valid])]
    if (not len(idx) or prob[idx[0]] > 1e-4 or prob[idx[-1]] < .9999 or
            np.min(np.diff(prob[idx])) < -1e-6):
        raise ArithmeticError("Reference CDF does not resolve the sample law")
    return z[idx], np.maximum.accumulate(np.clip(prob[idx], 0, 1))


def reference_spectrum(m, n, alpha, fraction=.30, onset=1.5, points=8192):
    """Midpoint quantiles of the deterministic sample law, matching 40 atoms."""
    q = (np.arange(40) + .5) / 40
    t = np.r_[1., onset * (1 - q) ** (-1 / (alpha - 1))]
    w = np.r_[1 - fraction, np.full(40, fraction / 40)]
    z, prob = reference_cdf(t, w, m / n, points)
    return np.interp((np.arange(m) + .5) / m, prob, z)


def sample_spectrum(m, n, law, seed, alpha=None, fraction=.30, onset=1.5):
    """Return squared singular values of diag(sqrt(tau)) @ Gaussian / sqrt(n)."""
    rng = np.random.default_rng(seed)
    tau = np.ones(m)
    if law == "pareto":
        mask = rng.random(m) < fraction
        tau[mask] = onset * (1. + rng.pareto(alpha - 1, int(mask.sum())))
    elif law == "lognormal":
        tau = np.exp(rng.normal(size=m))
    elif law != "white":
        raise ValueError(f"Unknown population {law}")
    x = np.sqrt(tau[:, None] / n) * rng.standard_normal((m, n))
    return np.linalg.svd(x, compute_uv=False)[::-1] ** 2


def iter_cases(dataset, cache):
    """Yield 15 matched, 120 finite-sample and 24 negative control cases.

    For a small smoke test, the first four items cover all four families.
    The fixed seed index derives from case parameters, never generation order.
    """
    if dataset != "synthetic":
        raise ValueError(f"Expected synthetic, got {dataset!r}")
    alphas = (2., 1.6, 2.5, 3.5, 4.5)
    factors = (4, 1, 16)
    for alpha in alphas:
        for factor in factors:
            m, n = 512, 512 * factor
            label = f"a{alpha:g}-m{m}-n{n}"
            yield dict(case=f"synthetic-matched-{label}", dataset=dataset,
                       model="matched", family="discrete_pareto", block=label,
                       m=m, n=n, source="40 Pareto atoms, dense Silverstein CDF",
                       truth=alpha, fraction=.30, onset=1.5), reference_spectrum(m, n, alpha)
            for m in (128, 384):
                n = m * factor
                for rep in range(4):
                    for law_id, law in enumerate(("pareto", "white", "lognormal")):
                        # Two replicates of each negative control per shape.
                        if law != "pareto" and (alpha != alphas[0] or rep >= 2):
                            continue
                        target = alpha if law == "pareto" else None
                        tag = 0 if target is None else round(target * 10)
                        seed = int(np.random.SeedSequence(
                            [20261216, law_id, m, n, tag, rep]
                        ).generate_state(1)[0])
                        label = f"m{m}-n{n}-r{rep}"
                        if target is not None:
                            label = f"a{alpha:g}-{label}"
                        details = dict(case=f"synthetic-{law}-{label}", dataset=dataset,
                                       model="sampled" if target is not None else "null",
                                       family=law, block=label, m=m, n=n, seed=seed,
                                       source=f"Gaussian sample covariance, {law} population",
                                       truth=target, replicate=rep)
                        if target is not None:
                            details.update(fraction=.30, onset=1.5)
                        yield details, sample_spectrum(m, n, law, seed, target)
