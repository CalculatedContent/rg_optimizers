"""Runner-only acceleration for the pinned #413 float64 CPU path.

Compile grid/dyadic/bisect.cpp as wwsteps.so beside this file with
g++ -std=c++17 -O3 -march=native -fno-math-errno -ffp-contract=off -shared -fPIC.
Only the bisection loop is replaced. Grid scoring, cutoff selection, the
objective and all optimizer iterations are the unmodified WeightWatcher code.
"""
import ctypes as ct
import fcntl
import hashlib
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
from weightwatcher import WW_silverstein as ss


class _CPU:
    def __init__(self):
        self.lax = self
        self.step = ct.CDLL(str(Path(__file__).with_name("wwsteps.so"))).steps
        self.step.restype = None
        self.step.argtypes = [ct.c_int] * 3 + [ct.c_double] + [ct.c_void_p] * 5

    def fori_loop(self, start, end, fn, bounds):
        pars = dict(zip(fn.__code__.co_freevars, (v.cell_contents for v in fn.__closure__)))
        tau, w, dn = (np.ascontiguousarray(pars[k], dtype=np.float64)
                      for k in ("tau", "w", "dn"))
        if start != 0 or end != 52 or dn.shape != (len(bounds[0]), len(tau)) or w.shape != tau.shape:
            raise RuntimeError("Unexpected WW bisection interface")
        # _forward discards the inactive rows after the solve.
        c = pars["c"]
        active = c * np.sum(w / np.maximum(dn * dn, pars["tiny"]), axis=1) > 1
        lo, hi = bounds
        arrays = (tau, w, dn[active], lo[active], hi[active])
        self.step(len(arrays[-1]), len(tau), end, c, *(a.ctypes.data for a in arrays))
        lo[active], hi[active] = arrays[-2:]
        return lo, hi

    def associative_scan(self, f, a):
        return f.accumulate(a)


def _verify(forward, fast):
    # Include nulls, both extreme exponents, both grid modes, and a narrow band.
    for i, (c, a) in enumerate(((1., 1.1), (1/3, 2.5), (384/50304, 6.5))):
        for j in range(5):
            dense = j != 0
            if not dense:
                tau, weights = ss._population(np.array([a, .25, .02, .1]), np)
            elif j in (1, 2):
                tau = np.r_[1., 6. * np.exp(ss._LOG_QUANTILES / (a - 1.))]
                weights = np.r_[.75, .25 * ss._MASSES]
            elif j == 3:
                tau, weights = np.array([1., 6.]), np.array([.75, .25])
            else:
                tau = weights = np.ones(1)
            kw = dict(refine_bulk=True, bulk_points=2048 if dense else None,
                      active_only=j >= 2)
            expected = forward(tau, weights, c, np, **kw)
            got = fast(tau, weights, c, np, **kw)
            if not all(np.array_equal(u, v) for u, v in zip(expected, got)):
                raise RuntimeError(f"Float64 forward parity failed at {i}, {j}")


def _disk_bank(build, directory):
    # GitHub jobs may have several workers and process waves. Never cache
    # spectra or fitted parameters. Files are local to the current job.
    directory.mkdir(parents=True, exist_ok=True)
    @lru_cache(maxsize=4)
    def bank(aspect):
        path = directory / (float(aspect).hex() + ".npz")
        with path.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not path.is_file():
                rows = build(aspect)
                if len(rows) != 532:
                    raise RuntimeError("Unexpected number of AD grid models")
                temp = path.with_suffix(".tmp.npz")
                meta = np.array([(a or 0., f, r, m) for _, a, f, r, m, _, _ in rows])
                stop = np.cumsum([len(row[-1]) for row in rows])
                np.savez(temp, meta=meta, stop=stop, model=[row[0] for row in rows],
                         z=np.concatenate([row[-2] for row in rows]),
                         cdf=np.concatenate([row[-1] for row in rows]))
                os.replace(temp, path)
                return rows
            with np.load(path, allow_pickle=False) as data:
                meta, stop, model, z, cdf = (data[k] for k in ("meta", "stop", "model", "z", "cdf"))
            if not (len(meta) == len(model) == len(stop) == 532 and stop[-1] == len(z) == len(cdf)):
                raise RuntimeError("Incomplete local AD bank")
            return tuple((str(label), float(a) or None, float(f), float(r), m, z[i:j], cdf[i:j])
                         for label, (a, f, r, m), i, j in zip(model, meta, [0, *stop[:-1]], stop))
    return bank


def install():
    if getattr(ss, "_paper413_cpu", False):
        return
    if hashlib.sha256(Path(ss.__file__).read_bytes()).hexdigest() != "52f9d24cf4fdd6067cfd0714fb08ff3a65d4241e4cb8251572fc63ff2bbeb44d":
        raise RuntimeError("Expected merged #413 WW_silverstein.py")
    cpu = _CPU()
    forward = ss._forward

    def accelerated(tau, w, c, xp, jax=None, *, active_only=False, **kwargs):
        if xp is not np or jax is not None or tau.dtype != np.float64 or w.dtype != np.float64:
            return forward(tau, w, c, xp, jax, active_only=active_only, **kwargs)
        return forward(tau, w, c, xp, cpu, active_only=False, **kwargs)

    _verify(forward, accelerated)
    ss._forward = accelerated
    directory = Path(os.environ.get("RUNNER_TEMP", str(Path.cwd()))) / ("ad413-cpu-" + np.__version__)
    ss._ad_bank = _disk_bank(ss._ad_bank.__wrapped__, directory)
    ss._paper413_cpu = True
    print("Verified #413 float64 CPU bisection on 15 reference cases", flush=True)
