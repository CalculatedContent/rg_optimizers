"""CPU forward grid for the Silverstein benchmark.

Adapted from WeightWatcher/WW_silverstein.py at aee2597abd31c3f1838c61f71e4488ab82f74910.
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
    array = np.ctypeslib.ndpointer(np.float64, ndim=1, flags="C_CONTIGUOUS")
    fn.argtypes = [ct.c_int, array, array, ct.c_double, ct.c_double,
                   ct.c_int, array, array, array]
    fn.restype = None
    return fn


def forward(tau, w, c, refine_bulk=False):
    tau = np.ascontiguousarray(tau, dtype=float)
    w = np.ascontiguousarray(w, dtype=float)
    if tau.ndim != 1 or not tau.size or w.shape != tau.shape:
        raise ValueError("Expected equally sized one-dimensional tau and w")
    w = w / np.sum(w)
    tmax = np.max(tau)
    tmin = np.min(tau)
    low = max(tmin*1.e-7, 1.e-12)
    high = tmax*(2+2*np.sqrt(c))
    if refine_bulk and c >= 0.1:
        extra = tmin*np.exp(np.linspace(-3.5,4.,8*len(tau)))
    elif c >= 0.1:
        extra = np.repeat(tau,8)
    else:
        offsets = np.array([-1., -.75, -.5, -.25, .25, .5, .75, 1.])
        extra = (tau[:,None]*(1+np.sqrt(c)*offsets)).ravel()
    a = np.sort(np.concatenate((
        np.exp(np.linspace(np.log(low), np.log(high), 110)),
        (tau[:, None]*np.array([.96, 1., 1.04])).ravel(), extra)))
    repeat = None
    if not refine_bulk and c >= .1:
        indices = np.flatnonzero(np.r_[True,a[1:] != a[:-1]])
        repeat = np.diff(np.append(indices,len(a)))
        a = a[indices]
    b = np.empty_like(a)
    z = np.empty_like(a)
    top = tmax * np.sqrt(c*np.sum(w*(tau/tmax)**2))
    build()(len(tau), tau, w, c, top, len(a), a, b, z)
    d = a[:, None] - tau[None, :]
    vscale = np.maximum(a, b)
    vden = (a / vscale)**2 + (b / vscale)**2
    vz_im = (b / vscale) * (z / vscale) / vden
    arg_v = np.arctan2(b, -a)
    arg_ratio = np.arctan2(b[:, None], d) - np.arctan2(b, a)[:, None]
    J_im = -vz_im - arg_v + c * np.sum(w * arg_ratio, axis=1)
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
