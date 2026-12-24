"""Paired, complete WeightWatcher outputs on one tensor or projection at a time.

Run independent processes, not thread pools. WW's permutation uses global NumPy
state. The scoped instrumentation below is restored before the next matrix.
"""
import json
import math
import os
import threading
import traceback
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import weightwatcher as ww
from weightwatcher import RMT_Util as rmt
from weightwatcher import WW_sharp_mp as sharp
from weightwatcher import weightwatcher as core

WW_SHA = "8fcfe6d1b358b790921ea4e2d8050686bf1963d6"
PACKAGES = {"mle": "ww", "slope_mp": "sharp_mp"}
OPTIONS = dict(vectors=True, randomize=True, traps=True, ERG=True, detX=True,
               mp_fit=True, plot=False, savefig=False, svd_method="accurate",
               pl_backend="cpu", min_evals=8, max_evals=15000, max_N=200000,
               fix_fingers=False, xmax=None)
_LOCK = threading.RLock()


def _clean(x):
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [_clean(v) for v in x]
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def _dump(path, value):
    path.write_text(json.dumps(_clean(value), allow_nan=False, sort_keys=True) + "\n")


@contextmanager
def _record(arrays, joint):
    """Capture native solver output without re-fitting or replacing either solver.

    WW 0.9.4's MP grid recomputes the identical KDE for every trial sigma.
    Memoize *only* byte-identical sklearn inputs within this matrix. Set
    WW_MEMO_KDE=0 to use uninstrumented sklearn for a parity check.
    """
    original_wwfit = core.pl_fit
    original_joint = sharp.fit_sharp_mp
    original_kde = rmt.KernelDensity
    cache = {}

    def legacy(*args, **kwargs):
        fit = original_wwfit(*args, **kwargs)
        for attr in ("xmins", "alphas", "sigmas", "Ds", "Js", "data"):
            if hasattr(fit, attr):
                arrays["mle_" + attr] = np.asarray(getattr(fit, attr)).copy()
        return fit

    def slope(*args, **kwargs):
        fit = original_joint(*args, **kwargs)
        joint.update(fit)
        return fit

    class MemoKDE:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def fit(self, a):
            self.a = a
            return self

        def score_samples(self, x):
            a = self.a
            key = (tuple(sorted(self.kwargs.items())), a.dtype.str, a.shape,
                   a.tobytes(), x.dtype.str, x.shape, x.tobytes())
            if key not in cache:
                cache[key] = original_kde(**self.kwargs).fit(a).score_samples(x)
            return cache[key].copy()

    kde = original_kde if os.environ.get("WW_MEMO_KDE") == "0" else MemoKDE
    state = np.random.get_state()
    try:
        with patch.object(core, "pl_fit", legacy), patch.object(sharp, "fit_sharp_mp", slope), \
                patch.object(rmt, "KernelDensity", kde):
            yield
    finally:
        np.random.set_state(state)


class _Recorder(ww.WeightWatcher):
    """Retain native WW tables and observed/random spectra discarded by analyze."""
    def apply_esd(self, ww_layer, *args, **kwargs):
        layer = super().apply_esd(ww_layer, *args, **kwargs)
        self.observed = layer.evals.copy()
        return layer

    def apply_analyze_eigenvectors(self, ww_layer, *args, **kwargs):
        self.modes = super().apply_analyze_eigenvectors(ww_layer, *args, **kwargs)
        return self.modes

    def random_eigenvalues(self, Wmats, n_comp, num_replicas=1, params=None):
        ev = super().random_eigenvalues(Wmats, n_comp, num_replicas, params)
        if num_replicas == 1:
            self.random_reference = ev.copy()
        return ev

    def apply_random_esd(self, ww_layer, *args, **kwargs):
        layer = super().apply_random_esd(ww_layer, *args, **kwargs)
        self.randomized = layer.rand_evals.copy()
        return layer


def _add_entropy(row, modes, mask, label):
    """Raw entropy is WW discrete amplitude histogram entropy in nats, 100 bins."""
    for side in ("u", "v"):
        field = side + "_vec_entropy"
        arr = modes.loc[mask, field].to_numpy()
        if not len(arr):
            continue
        row[f"{label}_mean_{field}_norm"] = float(arr.mean() / math.log(100))
        if label != "tail":  # WW already supplies tail_mean for the xmin region
            row[f"{label}_mean_{field}"] = float(arr.mean())
            row[f"{label}_var_{field}"] = float(arr.var())
        for p, value in zip((5, 25, 50, 75, 95), np.percentile(arr, [5, 25, 50, 75, 95])):
            row[f"{label}_p{p:02d}_{field}"] = float(value)


def _collect(tag, rec, row, arrays, joint, modes, shape):
    n = min(shape)
    vec = rec.modes.sort_values("mode", kind="stable").reset_index(drop=True)
    if not np.array_equal(vec["mode"].values, np.arange(n)):
        raise ValueError("missing or duplicate singular-vector ranks")
    if not ((vec.u_length == shape[0]) & (vec.v_length == shape[1])).all():
        raise ValueError("unexpected singular vector orientation")
    # mode=0 is the leading singular value. WW sorts the ESD in ascending order.
    if not np.allclose(vec.eigenvalue, rec.observed[::-1], rtol=1e-4,
                       atol=1e-12 * float(rec.observed.max())):
        raise ValueError("SVD factorization and observed spectrum disagree")
    for key in ("observed", "randomized", "random_reference"):
        values = getattr(rec, key)
        if key in arrays and not np.array_equal(arrays[key], values):
            raise ValueError(f"{key} ESD differs across estimators")
        arrays[key] = values
    if modes is None:
        modes = vec.drop(columns=["region", "xmin"]).copy()
        modes["ww_eigenvalue"] = rec.observed[::-1]
        for side in ("u", "v"):
            modes[f"{side}_vec_entropy_norm"] = vec[f"{side}_vec_entropy"] / math.log(100)
    elif not vec.drop(columns=["region", "xmin"]).equals(modes[vec.columns.drop(["region", "xmin"])]):
        raise ValueError("non-identical WW mode records for paired estimators")
    modes[tag + "_region"] = vec.region
    modes[tag + "_xmin"] = vec.xmin

    def finite(*names):
        return all(row.get(k) is not None and np.isfinite(row[k]) for k in names)

    row["fit_ok"] = (row.get("status") == "success" and finite("alpha", "xmin", "D")
                     and np.ptp(rec.observed) > 0
                     and row["alpha"] > 1 and row["xmin"] > 0 and row["num_pl_spikes"] > 0)
    row["traps_ok"] = (finite("num_traps", "rand_num_spikes", "rand_bulk_max")
                       and 0 <= row["num_traps"] == row["rand_num_spikes"] <= len(rec.randomized)
                       and row["rand_bulk_max"] > 0)
    if row["traps_ok"]:
        # WW counts the upper spikes after the TW correction, not all λ > rand_bulk_max.
        arrays["trap_eigenvalues"] = rec.randomized[::-1][:int(row["num_traps"])]
    row["mp_ok"] = finite("num_spikes", "sigma_mp") and row["num_spikes"] >= 0 and row["sigma_mp"] > 0
    row["random_ok"] = finite("rand_distance", "ww_softrank", "ww_maxdist")
    row["erg_ok"] = row["fit_ok"] and finite("ERG_gap", "num_ERG_spikes")
    row["vectors_ok"] = n == row["num_vector_modes"] and np.isfinite(
        vec[["u_vec_entropy", "v_vec_entropy", "u_loc_ratio", "v_loc_ratio",
             "u_part_ratio", "v_part_ratio"]].to_numpy()).all()
    row["analysis_complete"] = (row["traps_ok"] and row["vectors_ok"] and row["mp_ok"]
                                and row["random_ok"] and n == row["num_evals"]
                                and "ERG_gap" in row and "status" in row)
    if not row["analysis_complete"]:
        row["analysis_error"] = "Missing or invalid WW diagnostics: " + ", ".join(
            key for key in ("traps_ok", "vectors_ok", "mp_ok", "random_ok") if not row[key])
    if row["fit_ok"]:
        cutoff = vec.region.eq("tail")
        if int(cutoff.sum()) != row["num_tail_vector_modes"]:
            raise ValueError("WW fitted tail and vector counts differ")
        _add_entropy(row, vec, cutoff, "tail")
        # For Slope-MP, thresholding at xmin and posterior selection differ.
        # Keep both so WW's unmodified summaries and the fitted PL set are auditable.
        selected = (vec["mode"].isin(joint["posterior_indices"]) if tag == "slope_mp" else cutoff)
        if int(selected.sum()) != row["num_pl_spikes"]:
            raise ValueError("fitted power-law count does not match selected modes")
        modes[tag + "_selected"] = selected
        _add_entropy(row, vec, selected, "selected")
    else:
        modes[tag + "_selected"] = None
    return modes


def analyze_matrix(name, w, out, seed):
    """Return {mle: row, slope_mp: row}; missing estimates retain explicit flags.

    analysis_complete means WW ran and diagnostics were captured. fit_ok and
    erg_ok are independent scientific validity flags. A no-crossing result is
    null, never zero. Native sentinels stay in CSV and JSON for traceability.
    """
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if ww.__version__ != "0.9.4":
        raise RuntimeError(f"expected pinned WeightWatcher 0.9.4, got {ww.__version__}")
    w = np.ascontiguousarray(w)
    if w.ndim != 2 or not np.isfinite(w).all():
        raise ValueError("expected one finite 2-D weight matrix")
    seed = int(seed) % 2**32
    # Isolate projections from architecture-specific parser heuristics.
    model = {"measurement.weight": torch.from_numpy(w)}
    arrays, joint, result, summaries = {}, {}, {}, {}
    modes = None
    with _LOCK, _record(arrays, joint):
        for tag, package in PACKAGES.items():
            rec = None
            row = {}
            try:
                rec = _Recorder(model=model, log_level="ERROR")
                np.random.seed(seed)
                details = rec.analyze(pl_package=package, **OPTIONS)
                details.to_csv(out / (tag + ".csv"), index=False, na_rep="NaN")
                if len(details) != 1:
                    raise ValueError(f"expected 1 row from WW, got {len(details)}")
                row = details.to_dict("records")[0]
                summaries[tag] = rec.get_summary()
                modes = _collect(tag, rec, row, arrays, joint, modes, w.shape)
            except Exception as exc:
                (out / (tag + "_error.txt")).write_text(traceback.format_exc())
                # Keep direct captures even if a cross-implementation or cross-fit
                # consistency check prevented a joined mode table.
                if hasattr(rec, "modes"):
                    rec.modes.to_csv(out / (tag + "_raw_modes.csv.gz"), index=False, na_rep="NaN")
                for key in ("observed", "randomized", "random_reference"):
                    if hasattr(rec, key):
                        arrays[tag + "_" + key] = getattr(rec, key)
                row.update(analysis_complete=False, analysis_error=f"{type(exc).__name__}: {exc}")
                for flag in ("fit_ok", "traps_ok", "random_ok", "vectors_ok", "erg_ok", "mp_ok"):
                    row.setdefault(flag, False)
            result[tag] = _clean(dict(row, source_matrix=name, permutation_seed=seed, pl_package=package))
    if modes is not None:
        modes.to_csv(out / "modes.csv.gz", index=False, na_rep="NaN",
                     compression={"method": "gzip", "compresslevel": 2, "mtime": 0})
    np.savez_compressed(out / "spectra.npz", **arrays)
    _dump(out / "metrics.json", result)
    _dump(out / "diagnostics.json", dict(weightwatcher=ww.__version__, source_sha=WW_SHA,
                                         options=OPTIONS, summary=summaries, slope_mp=joint))
    return result
