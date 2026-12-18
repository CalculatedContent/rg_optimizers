"""Original matrix generators and design, with deterministic IDs.

The code below preserves random calls and linear algebra of rg_optimizers
a682eef17e80d18b588f72bfc911511d62647526 (estimator_paper_cpu) and
1dacda9272ea56f8a1d3524efa6c0dc6cd5cfff7 (estimator_paper_followup).
"""
import hashlib
from itertools import product
import numpy as np
from scipy.linalg import eigh
from scipy.special import betaincinv
from weightwatcher.WW_sharp_mp import mp_table

ALPHAS = (1.8, 2., 2.5)
EXT = (1.5, 2.2, 3., 4.)
PI = .25
CAP = 10.
H = 8.
CASES = ("baseline", "distorted_bulk", "smooth_crossover", "truncated_tail")
MODELS = ("direct_esd", "covariance")
N = 5820


def design():
    """Return disjoint original IDs in a stable pseudo-random processing order."""
    cells = []
    for m, q, case, alpha in product([64, 256, 1024], [1, 4], ["overlap", "separated"], ALPHAS):
        cells.extend(("scaling", m, m*q, case, alpha, i) for i in range(50))
    for m, n in [(128,160), (256,384), (1024,8192), (2048,2048), (4096,4096), (512,1024)]:
        case = "separated" if m == 512 else "overlap"
        cells.extend(("scaling", m, n, case, alpha, i) for alpha, i in product(EXT, range(20)))
    for m, q, case, alpha in product([64, 256], [1, 4], ["overlap", "separated"], ALPHAS):
        cells.extend(("ablation", m, m*q, case, alpha, i) for i in range(30))
    for m, n in [(64,64), (128,256)]:
        for case in ("wishart_mixture", "covariance", "lognormal_covariance"):
            for alpha in ((None,) if case == "lognormal_covariance" else ALPHAS):
                cells.extend(("mechanisms", m, n, case, alpha, i) for i in range(30))
    for m, q, model, case, alpha in product([64,256,1024], [1,4], MODELS, CASES, ALPHAS):
        cells.extend((model, m, m*q, case, alpha, i) for i in range(10 if m == 1024 else 20))
    assert len(set(cells)) == len(cells) == N
    return sorted(cells, key=lambda c: hashlib.sha256(repr(c).encode()).digest())


def rng_for(*key):
    s = int.from_bytes(hashlib.sha256(repr((20261214,)+key).encode()).digest()[:8], "little")
    return np.random.default_rng(s)


def mp_draw(rng, k, q):
    z, F = mp_table(q)
    return np.interp(rng.random(k), F, z)


def spectrum(W,need_vectors=True):
    # Gram eigenpairs are efficient for large rectangular matrices. Fall back
    # to actual SVD if the squared hard edge loses numerical positivity.
    g=W@W.T
    if need_vectors:
        x,U=eigh(g,check_finite=False);x=x[::-1].copy();U=U[:,::-1].copy()
    else:x=eigh(g,eigvals_only=True,check_finite=False)[::-1].copy();U=None
    if x[-1]<=max(x[0]*1e-14,0.):
        if need_vectors:U,s,_=np.linalg.svd(W,full_matrices=False);x=s*s
        else:x=np.linalg.svd(W,compute_uv=False)**2
    return x,U
def tail_quantile(u, alpha, onset, case):
    """Inverse CDF. The smooth case matches grid.tail_values(..., 'soft', ...)."""
    if case == "smooth_crossover":
        beta = (alpha - 1) / H
        # Work from the survival probability to preserve large observations.
        v = betaincinv(beta, 1 - beta, 1 - u)
        return onset * ((1 - v) / v) ** (1 / H)
    if case == "truncated_tail":
        u = u * (1 - CAP ** (1 - alpha))
    return onset * np.exp(-np.log1p(-u) / (alpha - 1))


def draw(model, m, n, alpha, rep, split, case):
    # Deliberately exclude case to match all random inputs within each split.
    seed = ("robustness-v1", model, m, n, float(alpha), rep, split)
    rng = rng_for(*seed)
    if model == "direct_esd":
        mask = np.arange(m) >= m - round(PI * m)
        bulk = mp_draw(rng, int((~mask).sum()), m / n)
        onset = .25 * (1 + np.sqrt(m / n)) ** 2
    else:
        mask = rng.random(m) < PI
        bulk = np.ones(int((~mask).sum()))
        onset = 2.
    scale = rng.choice([.5, 1.5], size=bulk.size)
    tau = np.empty(m)
    tau[~mask] = bulk * scale if case == "distorted_bulk" else bulk
    u = np.maximum(rng.random(mask.sum()), np.finfo(float).eps)
    tau[mask] = tail_quantile(u, alpha, onset, case)
    if model == "direct_esd":
        ids = np.argsort(tau)[::-1]
        return dict(x=tau[ids], labels=mask[ids]), onset
    w = rng.standard_normal((m, n)) * np.sqrt(tau[:, None] / n)
    x, vectors = spectrum(w, need_vectors=(split == "train"))
    data = dict(x=x, population=tau, mask=mask)
    if vectors is not None:
        data["projector"] = (vectors[mask, :] ** 2).sum(axis=0)
    return data, onset


def make(key):
    panel, m, n, case, a, rep = key
    test = None
    edge = None
    onset = None
    model = "direct_esd"
    if panel in MODELS:
        model = panel
        panel = "robustness"
        train, onset = draw(model, m, n, a, rep, "train", case)
        test, _ = draw(model, m, n, a, rep, "test", case)
        test = test["x"]
        name = f"{model}_{m}_{n}_{a}_{rep}_{case}"
        if model == "direct_esd" and case != "smooth_crossover":
            edge = (1 + np.sqrt(m/n))**2 * (1.5 if case == "distorted_bulk" else 1.)
    else:
        name = str(key)
        rng = rng_for("conference-holdout-v1", *key)
        k = m//4
        if panel in ("scaling", "ablation") or case == "wishart_mixture":
            r = m-k
            if case == "wishart_mixture":
                # The finite Wishart bulk is unbounded.
                bulk = np.linalg.svd(rng.normal(size=(r,n))/np.sqrt(n), compute_uv=False)**2
                onset = .35*(1+np.sqrt(r/n))**2
            else:
                edge = (1+np.sqrt(m/n))**2
                onset = edge*(1.35 if case == "separated" else .25)
                bulk = mp_draw(rng, r, m/n)
            values = np.r_[bulk, onset*(1+rng.pareto(a-1,k))]
            order = np.argsort(values)[::-1]
            train = dict(x=values[order], labels=order>=r)
        else:
            model = "covariance"
            W = rng.normal(size=(m,n))/np.sqrt(n)
            if case == "covariance":
                onset = 2.
                tau = np.r_[np.ones(m-k), 2*(1+rng.pareto(a-1,k))]
                W = np.sqrt(tau)[:,None]*W
            elif case == "lognormal_covariance":
                W = np.exp(rng.normal(0,.6,m))[:,None]*W
            else:
                raise ValueError(case)
            U, s, V = np.linalg.svd(W, full_matrices=False)
            train = dict(x=s*s)
    x = train["x"]
    info = dict(panel=panel, matrix_id=name, model=model, case=case, m=m, n=n, rep=rep,
                truth=a, t0=onset, edge0=edge, u0=max(edge,onset) if edge else None,
                spectrum_sha256=hashlib.sha256(x.tobytes()).hexdigest(),
                holdout_sha256=hashlib.sha256(test.tobytes()).hexdigest() if test is not None else None)
    return info, x, train.get("labels"), test, train.get("projector"), train.get("mask")
