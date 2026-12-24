"""Replicate the 20 historical averaging rules in assemble.py's wide table."""
import numpy as np
import pandas as pd

RULES = {
    "Tail k/N": "alpha_k_over_N",
    "Confidence + tail": "alpha_C_k_over_M",
    "Inverse KS": "alpha_inverse_ks",
    "Effective rank": "rank_alpha",
    "ERWAM": "alpha_erwam",
    "Arithmetic": "mean_alpha",
    "Tail k/M": "alpha_k_over_M",
    "Root tail": "alpha_root_tail",
    "Regularized KS": "alpha_C",
    "Confidence x k/N": "alpha_C_k_over_N",
    "Confidence x sqrt k": "alpha_T",
    "Precision proxy": "alpha_precision",
    "Relative rank": "alpha_relative_rank",
    "Root rank": "alpha_root_rank",
    "Confidence x rank": "alpha_C_rank",
    "RG geometric": "alpha_geometric",
    "Shifted geometric": "alpha_shifted_geometric",
    "Harmonic": "alpha_harmonic",
    "Shifted harmonic": "alpha_shifted_harmonic",
    "Tail geometric": "alpha_tail_geometric",
}

# Shakespeare_rank_weights.csv, in descending rank order, using the same
# pandas CSV parser as in the earlier comparison. See add_rules.md.
FROZEN = np.array([
    0.0094683999803461,
    0.001,
    0.001,
    0.0332594506682274,
    0.0623708392822823,
    0.0198883810177042,
    0.0402777517682041,
    0.0187166238508652,
    0.001,
    0.0541700804766173,
    0.0565333623586663,
    0.0438728369425279,
    0.0124778078884776,
    0.0271819422353556,
    0.0103522643465703,
    0.0462827986187272,
    0.0641499013779291,
    0.0191583435411755,
    0.001,
    0.001,
    0.04209389308539,
    0.0111562434261811,
    0.0200623825202949,
    0.0487402321888591,
    0.0116164719666793,
    0.001,
    0.0046506276302087,
    0.0396757970440626,
    0.0587584280589058,
    0.019461448621543,
    0.0240344384341582,
    0.0404651761602107,
    0.0238811121552929,
    0.0412206268927734,
    0.0498562943164714,
    0.0401660431452914,
])
assert len(FROZEN) == 36 and (FROZEN > 0).all() and np.isclose(FROZEN.sum(), 1)


def supplement(df, s, t):
    """Add the remaining 15 rules to t for one projection set, in place.

    df includes failed fits. s is its ordered valid subset. t is indexed by
    (uid, estimator) and includes groups with zero successful fits.
    """
    group = t.index.get_indexer(pd.MultiIndex.from_frame(df[["uid", "estimator"]]))
    assert (group >= 0).all()
    r = df.er.to_numpy(float)
    assert np.isfinite(r).all() and (r > 0).all()
    role = pd.factorize(df.role, sort=True)[0]
    order = np.lexsort((df.block.to_numpy(), role, -r, group))
    ids = group[order]
    size = np.bincount(ids, minlength=len(t))
    assert np.array_equal(size, t.total.to_numpy())

    # Assign rank mass on the complete roster before masking failed fits.
    pos = np.arange(len(df)) - np.repeat(size.cumsum() - size, size)
    knots = np.linspace(0, 1, len(FROZEN) + 1)
    cdf = np.r_[0., FROZEN.cumsum()]
    mass = np.interp((pos + 1) / size[ids], knots, cdf) - np.interp(pos / size[ids], knots, cdf)
    assert np.allclose(np.bincount(ids, weights=mass, minlength=len(t)), 1.)

    valid = df.valid.to_numpy(bool)
    assert s.index.equals(df.index[valid])
    keep = valid[order]
    ids = ids[keep]
    ix = (valid.cumsum() - 1)[order[keep]]
    a, k, m, n, d, r = (s[c].to_numpy(float)[ix] for c in ("alpha", "k", "M", "N", "D", "er"))
    assert (m > 0).all() and (n >= m).all() and (d >= 0).all()

    def bins(v):
        return np.bincount(ids, weights=v, minlength=len(t))

    def avg(w, v=a):
        den = bins(w)
        return np.divide(bins(w * v), den, out=np.full(len(t), np.nan), where=den > 0)

    tail = k / n
    c = 1 / (d + .02)
    one = np.ones_like(a)
    # Limit as epsilon -> 0 of normalized 1/(D + epsilon).
    inverse = np.divide(1., d, out=np.zeros_like(d), where=d > 0)
    if (d == 0).any():
        inverse = np.where(bins(d == 0)[ids] > 0, d == 0, inverse)

    t["alpha_C_k_over_M"] = avg(k / m * c)
    t["alpha_inverse_ks"] = avg(inverse)
    t["alpha_erwam"] = avg(mass[keep])
    t["alpha_k_over_M"] = avg(k / m)
    t["alpha_root_tail"] = avg(np.sqrt(tail))
    t["alpha_C_k_over_N"] = avg(c * tail)
    t["alpha_precision"] = avg(k / (a - 1)**2)
    t["alpha_relative_rank"] = avg(r / m)
    t["alpha_root_rank"] = avg(np.sqrt(r))
    t["alpha_C_rank"] = avg(c * r)
    t["alpha_geometric"] = np.exp(avg(one, np.log(a)))
    t["alpha_shifted_geometric"] = 1 + np.exp(avg(one, np.log(a - 1)))
    t["alpha_harmonic"] = 1 / avg(one, 1 / a)
    t["alpha_shifted_harmonic"] = 1 + 1 / avg(one, 1 / (a - 1))
    t["alpha_tail_geometric"] = np.exp(avg(tail, np.log(a)))
    for col in RULES.values():
        assert np.array_equal(np.isfinite(t[col]), t.valid > 0), col
    return t
