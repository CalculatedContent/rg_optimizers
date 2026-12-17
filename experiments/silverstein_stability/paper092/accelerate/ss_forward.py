"""CPU forward grid for the Silverstein benchmark.

Adapted for WeightWatcher/WW_silverstein.py at 90d987e51d66305f2406dfaa947b1c97749a81cc.
The C++ extension computes the boundary and z. The grid, log
potential, sorting and probability checks retain the NumPy expressions.
"""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import os
import platform
import subprocess
import tempfile

import numpy as np


@lru_cache(maxsize=1)
def build():
    """Compile and load once before forking the process pool."""
    src = Path(__file__).with_suffix(".cpp")
    flags = ["-std=c++17", "-shared", "-fPIC", "-O3", "-march=native",
             "-fno-math-errno", "-ffp-contract=off"]
    if platform.machine() in ("x86_64", "amd64"):
        flags.append("-mprefer-vector-width=512")
    with tempfile.TemporaryDirectory() as d:
        filename = str(Path(d)/"boundary.so")
        subprocess.run([os.environ.get("CXX", "g++"), *flags, str(src),
                        "-o", filename], check=True)
        fn = ct.CDLL(filename).solve_boundary
    array = ct.c_void_p
    fn.argtypes = [ct.c_int, array, array, ct.c_double, ct.c_double,
                   ct.c_int, array, array, array]
    fn.restype = None
    return fn


# Cache the fixed float64 base grid, and avoid rebuilding the same small arrays.
_STEPS = np.arange(110, dtype=float)
_OFFSETS = np.array([-1., -.75, -.5, -.25, .25, .5, .75, 1.])
_NEAR = np.array([.96, 1., 1.04])


@lru_cache(maxsize=4)
def _dense(size):
    return np.exp(np.linspace(-3.5, 4., size))


def forward(tau, w, c, refine_bulk=False, bulk_points=None):
    tau = np.ascontiguousarray(tau, dtype=float)
    w = np.ascontiguousarray(w, dtype=float)
    if tau.ndim != 1 or not tau.size or w.shape != tau.shape:
        raise ValueError("Expected equally sized one-dimensional tau and w")
    w = w / w.sum()
    tmax = tau.max()
    tmin = tau.min()
    low = max(tmin*1.e-7, 1.e-12)
    high = tmax*(2+2*np.sqrt(c))
    if refine_bulk and c >= 0.1:
        extra = tmin*_dense(bulk_points or 8*len(tau))
    elif c >= 0.1:
        extra = np.repeat(tau,8)
    else:
        offsets = _OFFSETS
        extra = (tau[:,None]*(1+np.sqrt(c)*offsets)).ravel()
        if refine_bulk and bulk_points is not None:
            extra = np.concatenate((extra, tmin*_dense(bulk_points or len(extra))))
    # Match np.linspace(s, e, 110) including its explicit final sample.
    s, e = np.log(low), np.log(high)
    log_knots = _STEPS * ((e-s)/109.)
    log_knots += s
    log_knots[-1] = e
    a = np.concatenate((np.exp(log_knots), (tau[:, None]*_NEAR).ravel(), extra))
    a.sort()
    repeat = None
    if not refine_bulk and c >= .1:
        indices = np.flatnonzero(np.r_[True,a[1:] != a[:-1]])
        repeat = np.diff(np.append(indices,len(a)))
        a = a[indices]
    b = np.empty_like(a)
    z = np.empty_like(a)
    top = tmax * np.sqrt(c*np.sum(w*(tau/tmax)**2))
    # All arrays are live, one-dimensional C-contiguous float64 buffers.
    build()(len(tau), tau.ctypes.data, w.ctypes.data, c, top, len(a),
            a.ctypes.data, b.ctypes.data, z.ctypes.data)
    d = a[:, None] - tau[None, :]
    vscale = np.maximum(a, b)
    vden = (a / vscale)**2 + (b / vscale)**2
    vz_im = (b / vscale) * (z / vscale) / vden
    arg_v = np.arctan2(b, -a)
    np.arctan2(b[:, None], d, out=d)
    d -= np.arctan2(b, a)[:, None]
    d *= w
    J_im = -vz_im - arg_v + c * d.sum(axis=1)
    F = -(J_im + (1 - c) * np.pi) / (np.pi * c)
    good = (z > 0) & np.isfinite(z) & np.isfinite(F)
    z = np.where(good, z, 0.)
    F = np.where(good, np.clip(F, 0., 1.), 0.)
    if repeat is not None:
        z, F, good = np.repeat(z, repeat), np.repeat(F, repeat), np.repeat(good, repeat)
    order = np.argsort(z)
    z, F = z[order], np.maximum.accumulate(F[order])
    valid = (np.sum(good) >= 5) & (F[0] <= .03) & (F[-1] >= .97)
    return z, F, valid
