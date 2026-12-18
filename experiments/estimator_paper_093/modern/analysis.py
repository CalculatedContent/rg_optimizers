"""Metric definitions from 828c3bb5c0c876b88aced93019ec807213276300
experiments/wiki103_29m_sharp_mp/ww091/adamw_full_seed42/analysis.py.
CPU fit calls resolve to checked 0.9.3 modules (rerun.py)."""

import csv
import gzip
import hashlib
import json
import math
import os
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

import mle
import numpy as np
from weightwatcher.constants import EVALS_THRESH
from weightwatcher.WW_powerlaw import pl_fit
from weightwatcher.WW_sharp_mp import (
    fit_sharp_mp,
    frobenius_erg,
    selected_tail_ks,
    sharp_mp_erg,
)
from weightwatcher.WW_silverstein import fit_silverstein

METHODS = ("WWFit", "Slope_MP", "Silverstein", "Thamm_MLE")
def clean(v):
    if isinstance(v, dict):
        return {str(k): clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return list(map(clean, v))
    if hasattr(v, "tolist"):
        return clean(v.tolist())
    if isinstance(v, float) and not math.isfinite(v):
        return None
    return v


def write(path, v):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(clean(v), allow_nan=False, sort_keys=True) + "\n")
    tmp.replace(path)


def read(p):
    return json.loads(p.read_text())


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def table(p, rows):
    if not rows:
        return
    tmp = p.with_suffix(".tmp")
    with (gzip.open if p.name.endswith(".gz") else open)(tmp, "wt", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        for r in rows:
            w.writerow(clean(r))
    tmp.replace(p)


def esfingerprint(x):
    return hashlib.sha256(np.sort(x).astype("<f8").tobytes()).hexdigest()


def resolved(a):
    return isinstance(a, (int, float)) and np.isfinite(a) and a > 0


def fit(x, shape, name, observed):
    """Input x ascending. Indices and all stored spectra use descending order."""
    res = {
        "method": name,
        "alpha_kind": "population" if name == "Silverstein" else "sample",
        "test_status": "ok",
        "fit_status": "ok",
        "bound": False,
    }
    ids = []
    z = {}
    try:
        if name == "WWFit":
            y = x[x > EVALS_THRESH]
            if len(y) < 8:
                raise ValueError("WWFit has fewer than 8 resolved values")
            f = pl_fit(data=y, pl_package="ww")
            a, t = f.alpha, f.xmin
            k = int(np.sum(x >= t))
            onset = t
            res.update(native_D=f.D, sigma=f.sigma, ww_input=len(y))
        elif name == "Thamm_MLE":
            a, t, k, d = mle.fit(x)
            onset = t
            res.update(native_D=d)
        elif name == "Slope_MP":
            z = fit_sharp_mp(x, shape, backend="cpu")
            a = z["alpha"]
            onset = z["tail_onset"]
            edge = z["bulk_mean"] * (1 + np.sqrt(z["q"])) ** 2
            t = max(onset, edge)
            k = int(len(x) - np.searchsorted(x, t))
            ids = z["posterior_indices"]
            res.update(native_D=z["tail_ks"], mp_edge=edge)
        elif name == "Silverstein":
            z = fit_silverstein(x, shape, backend="cpu")
            a = z["population_alpha"]
            onset = z["population_onset"]
            k = int(z["k"])
            t = z["empirical_cutoff"]
            res.update(native_D=z["cdf_ks"])
        else:
            raise KeyError(name)
        if name != "Slope_MP":
            ids = list(range(k))
        res.update(
            alpha=a,
            k_test=k,
            k_keep=len(ids),
            test_cutoff=t,
            onset=onset,
            bound=z.get("alpha_at_bound", False),
            short_tail=k < 10,
        )
        if observed:
            res.update({"fit_" + key: v for key, v in z.items() if np.isscalar(v)})
        if not z.get("converged", True) or not np.isfinite(a) or a <= 1:
            res.update(test_status="invalid_fit", fit_status="invalid_fit")
            return res, []
        if observed and ids:
            ek = x[::-1][ids].sum() / x.sum()
            old = frobenius_erg(x, len(ids))
            new = sharp_mp_erg(x, a, onset, len(ids))
            res.update(
                keep_fraction=len(ids) / len(x),
                energy_keep=ek,
                relative_F_error=np.sqrt(max(0.0, 1 - ek)),
                contiguous=ids == list(range(len(ids))),
                erg_rank_old=old["num_ERG_spikes_old"],
                erg_gap_old=old["ERG_gap_old"],
                erg_rank_new=new["num_ERG_spikes"],
                erg_gap_new=new["ERG_gap"],
            )
            if name == "Silverstein":
                res["erg_gap_new_empirical"] = sharp_mp_erg(x, a, t, len(ids))["ERG_gap"]
        if k < 2 or not np.isfinite(t) or t <= 0:
            res.update(test_status="invalid_test_tail")
        else:
            tail = x[-k:][::-1]
            ks = selected_tail_ks(tail, a)
            if not np.isfinite(ks):
                res.update(test_status="invalid_ks")
            elif name in ("Slope_MP", "Silverstein") and k < 10:
                res.update(test_status="short_tail")
            res["ks"] = ks
            if observed:
                y = np.log((np.arange(k) + 0.5) / k)
                mse = np.mean((y - (1 - a) * np.log(tail / t)) ** 2)
                res.update(
                    loglog_rmse=np.sqrt(mse),
                    loglog_r2=1 - mse / np.var(y),
                    energy_test=tail.sum() / x.sum(),
                    test_fraction=k / len(x),
                    decades=np.log10(tail[0] / t),
                )
        return res, ids
    except (ValueError, FloatingPointError, np.linalg.LinAlgError, OverflowError) as err:
        res.update(
            test_status="fit_failed", fit_status="failed", error=f"{type(err).__name__} {err}"[:240]
        )
        if hasattr(err, "diagnostics"):
            res.update({"fit_" + key: v for key, v in err.diagnostics.items() if np.isscalar(v)})
            res["bound"] = bool(err.diagnostics.get("alpha_at_bound", False))
        return res, []


def metrics(job):
    name, shape, x = job
    x = np.sort(np.array(x, dtype=np.float64))
    if (
        len(shape) != 2
        or len(x) != min(shape)
        or x.ndim != 1
        or not np.isfinite(x).all()
        or x[0] < 0
    ):
        raise ValueError(f"Invalid spectrum for {name}")
    rows = []
    sel = {}
    for m in METHODS:
        r, ids = fit(x, shape, m, True)
        if r["fit_status"] == "ok":
            sel[m] = ids
        rows.append(r)
    return name, clean(rows), sel

