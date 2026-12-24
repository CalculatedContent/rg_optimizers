"""Projection-wise WeightWatcher means and within-model rank correlations.

Call build(m) with one row per checkpoint, projection and estimator.
The input should contain a single training trajectory per model, with separate
model names for different seeds, recipes or stages. Initialization is retained
for plotting but excluded from correlations. No perplexities are used in the
weighting. Alpha values below 2 are retained. Nonfinite or failed fits and
invalid WeightWatcher sentinel values are excluded before normalization.

Arithmetic, geometric (RG multiplicative) and harmonic use equal weights.
Tail uses k/M, tail_count uses k, inv_ks uses 1/D, direct_er uses Gram effective rank, and
erwam uses frozen positional weights after sorting by descending Gram
effective rank. Sort and transfer separately within K, Q, KQ and all
transformer-block projections, before masking any failed fits.

mass is the fraction of pre-mask weight covered by valid fits, or NaN if a
fit-dependent weight is unavailable. For fitting methods always consult
n_valid/n_total as well. A correlation requires five nonzero training steps,
a finite mean and PPL, and variation in both. Time-adjacent observations
are dependent, so these correlations are descriptive.
"""
from functools import lru_cache
import numpy as np
import pandas as pd

# Shakespeare_rank_weights.csv sha256 93122ff186cb3c8d93a51e032e55cb2711f4a76b233109ec3bb93f3228461135
FROZEN = np.array([
    0.009468399980346157, 0.0010000000000000009, 0.0010000000000000044,
    0.03325945066822744, 0.06237083928228231, 0.019888381017704203,
    0.0402777517682041, 0.01871662385086522, 0.0010000000000000078,
    0.05417008047661737, 0.056533362358666364, 0.04387283694252793,
    0.012477807888477658, 0.027181942235355628, 0.010352264346570321,
    0.04628279861872729, 0.06414990137792916, 0.019158343541175533,
    0.0010000000000000286, 0.0010000000000000009, 0.042093893085390036,
    0.011156243426181132, 0.020062382520294957, 0.04874023218885919,
    0.011616471966679375, 0.0010000000000000009, 0.004650627630208796,
    0.039675797044062606, 0.05875842805890582, 0.019461448621543066,
    0.024034438434158263, 0.04046517616021074, 0.023881112155292948,
    0.04122062689277345, 0.04985629431647143, 0.04016604314529144,
])
FROZEN.setflags(write=False)
METHODS = ("arithmetic", "harmonic", "geometric", "tail", "tail_count", "inv_ks", "direct_er", "erwam")
SCOPES = ("K", "Q", "KQ", "all")
KEY = ["model", "step", "revision", "estimator"]
COLUMNS = KEY + ["block", "role", "ppl", "alpha", "k", "M", "ks", "effective_rank", "fit_ok"]
MEANS = ["model", "step", "revision", "ppl", "estimator", "scope", "method",
         "mean_alpha", "n_valid", "n_total", "mass"]
CORRS = ["model", "estimator", "scope", "method", "n", "rho", "n_complete", "rho_complete",
         "n_mass90", "rho_mass90"]


@lru_cache(maxsize=None)
def transfer(n):
    """Integrate the 36 equal-width percentile bins into n equal-width bins."""
    if n < 1:
        raise ValueError("A nonempty projection scope is required")
    # In a grid with 36*n cells, every old bin spans n cells and each
    # new bin spans 36. Each cell receives 1/n of its old bin's weight.
    w = FROZEN.copy() if n == len(FROZEN) else np.repeat(FROZEN, n).reshape(n, -1).sum(1) / n
    if w.min() <= 0 or abs(w.sum() - 1) > 1e-12:
        raise ArithmeticError("Invalid transfer of effective rank weights")
    w.setflags(write=False)
    return w


def _calculate(rows, prefix, alpha, ok, tail, tail_count, inv_ks, er):
    n = len(alpha)
    z = alpha[ok]
    count = len(z)
    mass = count/n
    simple = (z.mean(), 1.0/np.mean(1.0/z), np.exp(np.mean(np.log(z)))) if count else (np.nan,)*3
    for method, result in zip(METHODS[:3], simple):
        rows.append((*prefix, method, result, count, n, mass))

    for method, w in zip(METHODS[3:], (tail, tail_count, inv_ks, er, transfer(n))):
        known = np.isfinite(w) & (w > 0)
        valid = ok & known
        count = int(valid.sum())
        if count:
            result = np.average(alpha[valid], weights=w[valid])
        else:
            result = np.nan
        mass = w[valid].sum()/w.sum() if known.all() else np.nan
        rows.append((*prefix, method, result, count, n, mass))


def _rho(r):
    """Spearman's average-rank convention, including PPL ties."""
    n = len(r)
    if n < 5 or r.mean_alpha.nunique() < 2 or r.ppl.nunique() < 2:
        return n, np.nan
    return n, r.mean_alpha.rank().corr(r.ppl.rank())


def correlations(means):
    rows = []
    for key, g in means.groupby(CORRS[:4], sort=False, observed=True):
        r = g[(g.step > 0) & np.isfinite(g.mean_alpha) & np.isfinite(g.ppl)]
        primary = _rho(r)
        full = r[r.n_valid == r.n_total]
        high = r[r.mass >= 0.9 - 1e-12]
        rows.append((*key, *primary, *(primary if len(full) == len(r) else _rho(full)),
                     *(primary if len(high) == len(r) else _rho(high))))
    return pd.DataFrame(rows, columns=CORRS)


def build(m):
    """Return (checkpoint means, correlations) as long-form pandas tables."""
    if m.empty:
        return pd.DataFrame(columns=MEANS), pd.DataFrame(columns=CORRS)
    t = m[COLUMNS].copy()
    if t[KEY + ["block", "role"]].isna().any().any():
        raise ValueError("Missing model, checkpoint, projection or estimator key")
    if t.duplicated(KEY + ["block", "role"]).any():
        raise ValueError("Duplicate projection in the same checkpoint and estimator")
    for col in ("step", "ppl", "effective_rank", "M"):
        t[col] = pd.to_numeric(t[col], errors="raise")
        if not np.isfinite(t[col]).all() or (col != "step" and t[col].min() <= 0):
            raise ValueError("Missing or invalid " + col)
    for col in ("alpha", "k", "ks"):
        t[col] = pd.to_numeric(t[col], errors="coerce").astype(float)
    ok = t.fit_ok.astype(str).str.strip().str.lower().map(
        {"true": True, "1": True, "1.0": True, "false": False, "0": False, "0.0": False})
    if ok.isna().any():
        raise ValueError("fit_ok must be an explicit boolean")
    t["ok"] = ok & (t.alpha > 1) & np.isfinite(t.alpha)
    if t.groupby(["model", "revision"], observed=True).ppl.nunique().gt(1).any():
        raise ValueError("Conflicting perplexities for one checkpoint")
    if t.drop_duplicates(["model", "step", "revision"]).duplicated(["model", "step"]).any():
        raise ValueError("Choose one primary revision per model and step")
    t["tail"] = (t.k/t.M).where(t.ok & (t.k > 0) & (t.k <= t.M))
    t["tail_count"] = t.k.where(t["tail"].notna())
    t["inv_ks"] = 1.0/t.ks.where(t.ok & (t.ks > 0))
    t = t.sort_values(KEY + ["effective_rank", "block", "role"],
                      ascending=[True]*4 + [False, True, True])
    rows = []
    for (model, step, revision, est), g in t.groupby(KEY, sort=False, observed=True):
        roles = g.role.to_numpy()
        k, q = roles == "K", roles == "Q"
        if not k.any() or not q.any():
            raise ValueError(f"Missing K or Q projections in {model} at {step}")
        arrays = [g[c].to_numpy() for c in ("alpha", "ok", "tail", "tail_count", "inv_ks", "effective_rank")]
        prefix = (model, step, revision, g.ppl.iloc[0], est)
        for scope, select in zip(SCOPES, (k, q, k | q, slice(None))):
            _calculate(rows, (*prefix, scope), *(ar[select] for ar in arrays))
    means = pd.DataFrame(rows, columns=MEANS)
    return means, correlations(means)
