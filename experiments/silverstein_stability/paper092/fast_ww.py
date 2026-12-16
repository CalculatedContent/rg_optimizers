"""Use the exact CDF refit protocol with a faster CPU-only forward kernel.

Call bind(module) to return a private copy of the module's fit_silverstein
using this kernel. Or call install(module) in the worker initializer to switch
its existing functions to this backend. Both forms validate the source hash
and test forward parity in the current CPU/NumPy environment before use.
"""
from hashlib import sha256
from pathlib import Path
from types import FunctionType

import numpy as np

if __package__:
    from .ss_forward import build, forward
else:
    from ss_forward import build, forward

EXPECTED = "369a42b747708ab3659006cbe9878fa13ba7c7769cd057ca7caab4005700fe9b"


def _accelerated(reference):
    def dispatch(tau, w, c, xp, jax=None, *, refine_bulk=False):
        if (xp is np and jax is None and tau.dtype == w.dtype == np.float64
                and tau.shape == w.shape == (41,)):
            return forward(tau, w, c, refine_bulk=refine_bulk)
        return reference(tau, w, c, xp, jax, refine_bulk=refine_bulk)
    return dispatch


def check(ww):
    if sha256(Path(ww.__file__).read_bytes()).hexdigest() != EXPECTED:
        raise RuntimeError("Unrecognized WW_silverstein.py. Revalidate the kernel first.")
    build()
    reference = getattr(ww, "_unaccelerated_forward", ww._forward)
    for c, a in [(1., 1.2), (1., 4.), (.25, 1.5), (.375, 2.4), (.0625, 6.)]:
        tau, w = ww._population(np.array([a, .25, .1, np.log(1.5)]), np)
        for refined in (True, False):
            result = forward(tau, w, c, refined)
            expected = reference(tau, w, c, np, refine_bulk=refined)
            for x, y in zip(result, expected):
                np.testing.assert_array_equal(x, y)
    return reference


def install(ww):
    """Process-local change. Call once before forking, or in a spawn initializer."""
    if not hasattr(ww, "_unaccelerated_forward"):
        ww._unaccelerated_forward = check(ww)
        ww._forward = _accelerated(ww._unaccelerated_forward)


def bind(ww):
    """Bind the unchanged CPU fitter to a private globals dict with the fast kernel."""
    namespace = dict(vars(ww), _forward=_accelerated(check(ww)))
    for name in ("_evaluate", "_fit_one", "fit_silverstein"):
        fn = getattr(ww, name)
        copied = FunctionType(fn.__code__, namespace, name, fn.__defaults__, fn.__closure__)
        copied.__kwdefaults__ = fn.__kwdefaults__
        namespace[name] = copied
    return namespace["fit_silverstein"]
