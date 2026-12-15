"""Frozen finite-spectrum benchmarks. Only x and matrix shape enter fit()."""
import argparse
from hashlib import sha256
from itertools import product
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "power_law_fit"))
from pilot import ww_reference
from weightwatcher.WW_powerlaw import WWFit
from weightwatcher.WW_sharp_mp import fit_sharp_mp, mp_table

METHODS = ("WWFit", "KS10", "CutoffMLE", "SlopeMP")
ALPHAS = (1.8, 2., 2.2, 3., 4.)
FRACTIONS = (.125, .25, .5)
REGIMES = ("single", "distorted", "ar1")
REPS = 16
SHAPES = ((128, 1), (128, 4), (512, 1), (512, 4))
RHO = .85


def rng(*keys):
    seed = int.from_bytes(sha256(repr(("paired-v1", *keys)).encode()).digest()[:8], "big")
    return np.random.default_rng(seed)


def cutoff_mle(x, r):
    u = max(r["tail_onset"], r["bulk_mean"] * (1 + np.sqrt(r["q"]))**2)
    tail = x[x >= u]
    if len(tail) < 10:
        return np.nan, len(tail), u
    return 1 + len(tail) / np.log(tail / u).sum(), len(tail), u


def fit(x, shape):
    """A short selected set is recorded even if the joint exponent is estimable."""
    def row(method, value, k, threshold, status="ok", **extra):
        if status == "ok" and (not np.isfinite(value) or value <= 1):
            status = "invalid"
        return dict(method=method, estimate=value if status == "ok" else np.nan,
                    raw_estimate=value, k=int(k), threshold=threshold, status=status, **extra)
    w = WWFit(x)
    yield row("WWFit", w.alpha, len(w.data), w.xmin)
    b = ww_reference(x)
    yield row("KS10", b["alpha"] or np.nan, b["k"], x[b["k"]-1] if b["k"] else np.nan)
    try:
        r = fit_sharp_mp(x, shape, backend="cpu")
    except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
        for name in ("SlopeMP", "CutoffMLE"):
            yield row(name, np.nan, 0, np.nan, "error", reason=str(exc))
        return
    status = "ok" if r["converged"] else "nonconverged"
    yield row("SlopeMP", r["alpha"], len(r["posterior_indices"]), r["tail_onset"], status,
              q_fit=r["q"], bulk_mean=r["bulk_mean"], tail_weight=r["tail_weight"],
              at_bound=r["alpha_at_bound"])
    a, k, u = cutoff_mle(x, r)
    yield row("CutoffMLE", a, k, u, "short" if k < 10 and status == "ok" else status)


def plant(bulk, log_uniform, alpha, t):
    # The *density* exponent is alpha. Uniform log spacings have Exp(1) law.
    tail = t * np.exp(log_uniform / (alpha - 1))
    return np.sort(np.concatenate((bulk, tail)))[::-1]


def synthetic(m, Q, frac, reps):
    n, k = m*Q, int(m*frac)
    z, F = mp_table(1/Q)
    for rep, side in product(range(reps), "AB"):
        seed = (100_000 * m + 1000 * Q + 100 * FRACTIONS.index(frac) + rep)
        gen = rng("direct", seed, side)
        bulk = np.interp(gen.random(m-k), F, z)
        distorted = bulk * gen.choice([.5, 1.5], m-k)
        noise = rng("ar", seed, side).normal(size=(m-k, n)) / np.sqrt(n)
        # A stationary Gaussian AR(1) over rows, E[XX^T]_{ij} = rho^|i-j|.
        for j in range(1, m-k):
            noise[j] = RHO * noise[j-1] + np.sqrt(1-RHO**2) * noise[j]
        correlated = np.linalg.eigvalsh(noise @ noise.T)
        e = rng("tail", seed, side).exponential(size=k)
        meta = dict(m=m, Q=Q, seed=seed, side=side, rep=rep, layer="sim", fraction=frac)
        for regime, residual, edge in (("single", bulk, z[-1]), ("distorted", distorted, z[-1]),
                                       ("ar1", correlated, correlated.max())):
            for (arm, ratio), a in product((("near", .25), ("far", 1.6)), ALPHAS):
                t = ratio * edge
                yield dict(meta, regime=regime, arm=arm, alpha=a, onset=t,
                           bulk_above=int((residual >= t).sum())), plant(residual, e, a, t)
        if frac == FRACTIONS[0]:
            w = rng("control", seed, side).normal(size=(m,n)) / np.sqrt(n)
            scales = np.exp(rng("scale", seed, side).normal(0,.6,m))
            for regime, mat in (("gaussian", w), ("lognormal", scales[:, None]*w)):
                yield dict(meta, regime=regime, arm="raw", alpha=np.nan, fraction=np.nan), \
                    np.linalg.eigvalsh(mat @ mat.T)[::-1]


def shakespeare(path, selected_seed=None):
    with np.load(path, allow_pickle=False) as d:
        for i, seed in enumerate(d["seed"]):
            if selected_seed is not None and seed != selected_seed:
                continue
            layer = str(d["layer"][i])
            for side, opt in zip("AB", ("sgdm", "adamw")):
                x = d[opt][i]
                meta = dict(m=128, Q=1, seed=int(seed), layer=layer, rep=0, side=side,
                            checkpoint_sha256=str(d[opt+"_sha"][i]), optimizer=opt)
                yield dict(meta, regime="original", arm="raw", alpha=np.nan, fraction=np.nan), x
                for frac in FRACTIONS:
                    k = int(128 * frac)
                    residual = x[k:]
                    t = residual[0]
                    e = rng("graft", int(seed), layer, side, frac).exponential(size=k)
                    for a in ALPHAS:
                        yield dict(meta, regime="shakespeare", arm="graft", fraction=frac,
                                   alpha=a, onset=t), plant(residual, e, a, t)


def run(samples, out):
    out.mkdir(exist_ok=True, parents=True)
    rows, spectra = [], {}
    for meta, x in samples:
        if x.shape != (meta["m"],) or not (np.isfinite(x).all() and (x > 0).all()):
            raise ValueError(meta)
        spec_id = sha256(np.asarray(x, "<f8").tobytes()).hexdigest()
        if spec_id in spectra:
            raise ValueError("Duplicated spectrum")
        spectra[spec_id] = x
        for result in fit(x, (meta["m"], meta["m"] * meta["Q"])):
            rows.append(dict(meta, spec_id=spec_id, **result))
        if len(spectra) % 100 == 0:
            print("spectra fitted", len(spectra), flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "fits.csv", index=False)
    np.savez_compressed(out / "spectra.npz", **spectra)
    print(frame.groupby(["method", "status"]).size(), flush=True)
    if set(frame.loc[frame.status.eq("ok"), "method"]) != set(METHODS):
        raise RuntimeError("A method returned no valid fits")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--real", type=Path)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--m", type=int, choices=[128, 512], default=128)
    parser.add_argument("--Q", type=int, choices=[1, 4], default=1)
    parser.add_argument("--frac", type=float, choices=FRACTIONS, default=.25)
    parser.add_argument("--reps", type=int, default=REPS)
    a = parser.parse_args()
    run(shakespeare(a.real, a.seed) if a.real else synthetic(a.m, a.Q, a.frac, a.reps), a.out)
