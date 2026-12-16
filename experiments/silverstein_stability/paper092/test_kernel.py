"""On each runner, compare forward calculations and a complete 8-start fit.

Usage: python accelerate/test_kernel.py path/to/weightwatcher
"""
import sys
from pathlib import Path
import time

import numpy as np

if __package__:
    from .profile_refits import load_ww
    from . import fast_ww
else:
    from profile_refits import load_ww
    import fast_ww


def validate(package):
    ww = load_ww(package)
    original = ww._forward
    private_fit = fast_ww.bind(ww)
    assert ww._forward is original
    rng = np.random.default_rng(488)
    x = np.linalg.eigvalsh(np.cov(rng.normal(size=(60, 120))))
    kw = dict(objective="cdf", alpha_init="multistart", backend="cpu")
    start = time.process_time()
    ref = ww.fit_silverstein(x, (60, 120), **kw)
    t1 = time.process_time()
    local = private_fit(x, (60, 120), **kw)
    t2 = time.process_time()
    fast_ww.install(ww)
    fast_ww.install(ww)
    installed = ww.fit_silverstein(x, (60, 120), **kw)
    for candidate in (local, installed):
        assert set(candidate) == set(ref)
        for key in ref:
            np.testing.assert_array_equal(candidate[key], ref[key], err_msg=key)
    print(f"Exact forward and eight-start refit parity. Native CPU {t1-start:.4f}s; "
          f"accelerated CPU {t2-t1:.4f}s; alpha {ref['alpha']}; k {ref['k']}; "
          f"valid starts {ref['n_valid_starts']}/{ref['n_starts']}")


if __name__ == '__main__':
    validate(Path(sys.argv[1]))
