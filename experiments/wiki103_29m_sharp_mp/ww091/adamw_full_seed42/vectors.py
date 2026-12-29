"""Appendix F.4 vector diagnostics. Inputs are rows in descending singular-value order."""

from functools import lru_cache
from operator import index

import numpy as np

DRAWS = 4096


def simple_stats(v):
    """Scale-invariant statistics for each row. WW entropy uses 100 magnitude bins."""
    from weightwatcher.weightwatcher import _mode_entropy

    v = np.asarray(v, dtype=np.float64)
    d = v.shape[1]
    p = v**2
    z = p.sum(axis=1)
    if not np.all(np.isfinite(z) & (z > 0)):
        raise ValueError("Nonfinite or zero singular vector")
    p /= z[:, None]
    ipr = np.sum(p * p, axis=1)
    peak = p.max(axis=1)
    h = -np.sum(p * np.log(np.maximum(p, 1e-300)), axis=1)
    return {
        "entropy": h / np.log(d) if d > 1 else np.full(len(v), np.nan),
        "ww_participation": 1 / ipr**0.25,
        "ww_localization": np.sqrt(p).sum(axis=1) / np.sqrt(peak),
        "ipr": ipr,
        "pr": 1 / ipr,
        "pr_normalized": 1 / (d * ipr),
        "max_mass": peak,
        "ww_entropy": np.array([_mode_entropy(row) for row in v]),
    }


def _batch(d):
    # Cap the scratch arrays for vocabulary-sized layers. Draws follow the same RNG stream.
    return min(128, max(1, 524288 // d))


def _combine(parts):
    return {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}


@lru_cache(maxsize=64)
def null_thresholds(d, draws=DRAWS):
    rng = np.random.default_rng(np.random.SeedSequence([81731, int(d), draws]))
    size = _batch(d)
    stats = _combine(
        [
            simple_stats(rng.standard_normal((min(size, draws - i), d)))
            for i in range(0, draws, size)
        ]
    )
    return {
        k: np.quantile(v, [0.05, 0.95]).tolist() if np.isfinite(v).all() else [None, None]
        for k, v in stats.items()
    }


def label_stats(stats, d):
    q = null_thresholds(d)
    flags = {}
    for key in ("entropy", "ww_participation", "ww_localization", "ipr", "max_mass", "ww_entropy"):
        name = key[3:] if key in ("ww_participation", "ww_localization") else key
        lo, hi = q[key]
        flags[name + "_low"] = stats[key] < (lo if lo is not None else np.nan)
        flags[name + "_high"] = stats[key] > (hi if hi is not None else np.nan)
    flags["localized_any"] = (
        flags["entropy_low"]
        | flags["participation_low"]
        | flags["localization_low"]
        | flags["max_mass_high"]
    )
    return flags, q


def group_stats(lam, stats, flags, mask):
    valid = mask & np.isfinite(stats["entropy"])
    n, energy = int(valid.sum()), float(lam[valid].sum())
    out = {"n_modes": int(mask.sum()), "n_vectors": n, "energy": energy}
    for key, v in stats.items():
        out[key + "_mean"] = float(v[valid].mean()) if n else None
        out[key + "_var"] = float(v[valid].var()) if n else None
    for key, flag in flags.items():
        count = int((flag & valid).sum())
        out[key + "_count"] = count
        out[key + "_pct"] = 100 * count / n if n else None
        out[key + "_energy_pct"] = 100 * float(lam[valid & flag].sum()) / energy if energy else None
    return out


def profiles(uT, vh, eigenvalues, selections):
    """Return per-mode rows, per-selection summaries, and dimension-specific null quantiles."""
    lam = np.asarray(eigenvalues, dtype=np.float64)
    if (
        lam.ndim != 1
        or not lam.size
        or not np.isfinite(lam).all()
        or (lam < 0).any()
        or (np.diff(lam) > 0).any()
    ):
        raise ValueError("Expected nonnegative descending eigenvalues")
    m = len(lam)
    kept = {}
    for method, ids in selections.items():
        ids = [index(i) for i in ids]
        if len(set(ids)) != len(ids) or any(i < 0 or i >= m for i in ids):
            raise ValueError(f"Invalid mode indices for {method}")
        kept[method] = np.isin(np.arange(m), ids)
    modes, summaries, thresholds = [], [], {}
    for side, vectors in (("u", uT), ("v", vh)):
        vectors = np.asarray(vectors)
        if (
            vectors.ndim != 2
            or vectors.shape[0] != m
            or vectors.shape[1] < m
            or np.iscomplexobj(vectors)
        ):
            raise ValueError(f"Expected {m} real {side} vectors in rows")
        d = vectors.shape[1]
        size = _batch(d)
        stats = _combine([simple_stats(vectors[i : i + size]) for i in range(0, m, size)])
        valid = (lam > lam[0] * 1e-14) & np.isfinite(stats["entropy"])
        for values in stats.values():
            values[~valid] = np.nan
        flags, thresholds[str(d)] = label_stats(stats, d)
        for i, x in enumerate(lam):
            modes.append(
                dict(
                    side=side,
                    dimension=d,
                    mode=i,
                    eigenvalue=float(x),
                    valid=bool(valid[i]),
                    **{k: float(v[i]) if valid[i] else None for k, v in stats.items()},
                    **{k: bool(v[i]) if valid[i] else None for k, v in flags.items()},
                    **{k + "_retained": bool(v[i]) for k, v in kept.items()},
                )
            )
        for method, keep in kept.items():
            for group, mask in (
                ("all", np.ones(m, bool)),
                ("retained", keep),
                ("discarded", ~keep),
            ):
                summaries.append(
                    dict(
                        method=method,
                        side=side,
                        dimension=d,
                        group=group,
                        **group_stats(lam, stats, flags, mask),
                    )
                )
    return modes, summaries, thresholds
