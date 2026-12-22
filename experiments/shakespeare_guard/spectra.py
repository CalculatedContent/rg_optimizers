"""Whole-block WeightWatcher analysis for the four-block Shakespeare nanoGPT.

Install CalculatedContent/WeightWatcher at WW_COMMIT. Split the fused QKV
matrix along output rows. Keep its 4 heads together for spectral fitting.
The tied token embedding/output matrix is counted once.
"""
import logging
from contextlib import contextmanager
import os
import numpy as np
import weightwatcher as ww

WW_COMMIT = "8fcfe6d1b358b790921ea4e2d8050686bf1963d6"


def _array(x):
    if hasattr(x, "detach"):
        x = x.detach().cpu().float().numpy()
    return np.ascontiguousarray(x, dtype=np.float32)


def matrices(state):
    """Yield (block, role) -> 2-D input in a fixed permutation order."""
    token = _array(state["transformer.wte.weight"])
    if "lm_head.weight" in state and not np.array_equal(token, _array(state["lm_head.weight"])):
        raise ValueError("The supplied model does not tie its output and token weights.")
    out = {(-1, "WTE"): token, (-1, "WPE"): _array(state["transformer.wpe.weight"])}
    if token.shape != (65, 128) or out[-1, "WPE"].shape != (64, 128):
        raise ValueError("Unexpected embedding dimensions.")
    for block in range(4):
        prefix = f"transformer.h.{block}."
        qkv = _array(state[prefix + "attn.c_attn.weight"])
        if qkv.shape != (384, 128):
            raise ValueError(f"Unexpected fused QKV for block {block}: {qkv.shape}")
        for role, value in zip("QKV", np.split(qkv, 3, axis=0)):
            out[block, role] = value
        for role, key, shape in [("O", "attn.c_proj", (128, 128)),
                                 ("FC1", "mlp.c_fc", (512, 128)),
                                 ("FC2", "mlp.c_proj", (128, 512))]:
            value = _array(state[prefix + key + ".weight"])
            if value.shape != shape:
                raise ValueError(f"Unexpected {role} shape in block {block}: {value.shape}")
            out[block, role] = value
    if not all(np.isfinite(x).all() for x in out.values()):
        raise ValueError("Nonfinite model weights.")
    return out




@contextmanager
def _cached_kde(enabled):
    """Optionally memoize the repeated, identical sklearn density evaluation.

    WW 0.9.4's resid_mp estimates the same empirical density at every trial
    sigma. The most recent sklearn result is reusable only for byte-identical
    input and query, matching dtype, shape and estimator arguments. The MP
    solver, permutations and estimator are unchanged. One process per arm.
    """
    if not enabled:
        yield
        return
    import weightwatcher.RMT_Util as rmt
    original = rmt.KernelDensity
    previous = [None, None]

    def key(x):
        return (x.dtype.str, x.shape, x.tobytes())

    class ReuseKDE:
        def __init__(self, **kw):
            self.kw = kw

        def fit(self, x):
            self.x = x
            return self

        def score_samples(self, points):
            signature = (tuple(sorted(self.kw.items())), key(self.x), key(points))
            if signature != previous[0]:
                scores = original(**self.kw).fit(self.x).score_samples(points)
                previous[:] = [signature, scores]
            return previous[1].copy()

    try:
        rmt.KernelDensity = ReuseKDE
        yield
    finally:
        rmt.KernelDensity = original


def _analyze(batch, package, traps):
    """Use the unmodified public API and match results by layer name."""
    if not batch:
        return {}
    watcher = ww.WeightWatcher(model=batch, log_level=logging.ERROR)
    table = watcher.analyze(pl_package=package, traps=traps, svd_method="accurate",
                            plot=False, savefig=False, min_evals=8)
    if len(batch) != len(table) or set(table["name"]) != {key[:-7] for key in batch}:
        raise RuntimeError(f"WeightWatcher layer mismatch for {package}: {table['name'].tolist()}")
    return table.set_index("name").to_dict(orient="index")


def _valid(row):
    return (row.get("status") == "success" and
            np.isfinite(row["alpha"]) and row["alpha"] > 1 and
            np.isfinite(row["D"]) and row["D"] >= 0)


def measure(state, base, seed, arm, step):
    """Return 26 rows for a base model, 52 for a nonzero training step.

    NumPy's permutation stream is paired across arms and steps per seed.
    Restoring that stream prevents diagnostics from changing training draws.
    WeightWatcher's normal small-matrix pooling applies only to embeddings.
    Invalid or absent fits are NaN, never a negative alpha or zero traps.
    """
    if ww.__version__ != "0.9.4":
        raise RuntimeError(f"Expected WW 0.9.4 at {WW_COMMIT}, got {ww.__version__}.")
    current = matrices(state)
    ref = matrices(base) if step else current
    rng_state = np.random.get_state()
    trap_seed = 100000 + int(seed)
    rows = []
    for kind in (["W", "dW"] if step else ["W"]):
        values = {f"L{b}_{r}": (b, r, w if kind == "W" else w - ref[b, r])
                  for (b, r), w in current.items()}
        batch = {name + ".weight": w for name, (_, _, w) in values.items() if np.any(w)}
        try:
            np.random.seed(trap_seed)
            with _cached_kde(os.environ.get("WW_CACHE_KDE") == "1"):
                slope = _analyze(batch, "sharp_mp", True)
            mle = _analyze(batch, "ww", False)
        finally:
            np.random.set_state(rng_state)
        for name, (block, role, w) in values.items():
            s, m = slope.get(name, {}), mle.get(name, {})
            s_ok, m_ok = _valid(s), _valid(m)
            count = s.get("num_traps", -1)
            t_ok = np.isfinite(count) and count >= 0
            rows.append(dict(
                seed=int(seed), arm=arm, step=int(step), kind=kind, block=block, role=role,
                alpha_slope=s["alpha"] if s_ok else np.nan,
                alpha_mle=m["alpha"] if m_ok else np.nan,
                traps=int(count) if t_ok else np.nan, stable_rank=s.get("stable_rank", np.nan),
                slope_status="success" if s_ok else ("failed" if s else "zero_matrix"),
                mle_status="success" if m_ok else ("failed" if m else "zero_matrix"),
                trap_status="success" if t_ok else ("failed" if s else "zero_matrix"),
                k_slope=s["num_pl_spikes"] if s_ok else np.nan,
                k_mle=m["num_pl_spikes"] if m_ok else np.nan,
                D_slope=s["D"] if s_ok else np.nan, D_mle=m["D"] if m_ok else np.nan,
                xmin_slope=s["xmin"] if s_ok else np.nan, xmin_mle=m["xmin"] if m_ok else np.nan,
                slope_bound=s.get("sharp_mp_alpha_at_bound", False),
                slope_converged=s.get("sharp_mp_converged", False),
                slope_error=s.get("sharp_mp_error", "zero_matrix" if not s else ""),
                slope_warning=s.get("warning", ""), mle_warning=m.get("warning", ""),
                matrix_rank=s.get("matrix_rank", 0), M=min(w.shape), N=max(w.shape),
                frobenius=float(np.linalg.norm(w)),
                trap_seed=trap_seed, trap_draws=(5 if min(w.shape) < 100 else 1) if s else 0,
                rand_bulk_max=s.get("rand_bulk_max", np.nan) if t_ok else np.nan,
                ww_version=ww.__version__, ww_commit=WW_COMMIT,
            ))
    return rows
