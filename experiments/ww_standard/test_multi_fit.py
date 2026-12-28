"""Exercise the actual multi-power-law path, including single-estimator failures."""
import random
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
import weightwatcher as ww
from weightwatcher.WW_sharp_mp import mp_table

import campaign as c


def matrices():
    # Same two spectra as WeightWatcher 0.9.5 tests/test_joint_multi_fit.py.
    z, cdf = mp_table(.25)
    bulk = np.interp((np.arange(18) + .5) / 18, cdf, z)
    values = np.r_[bulk, bulk[-1] * np.linspace(1.01, 1.25, 6)]
    full = torch.zeros(24, 96, dtype=torch.float64)
    full[:, :24] = torch.diag(torch.from_numpy(np.sqrt(values)))
    deficient = torch.zeros(24, 24, dtype=torch.float64)
    deficient[:10, :10] = torch.diag(torch.linspace(.1, 3., 10, dtype=torch.float64).sqrt())
    return full, deficient


def single(weight, seed, package):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    layer = torch.nn.Linear(weight.size(1), weight.size(0), bias=False, device="meta")
    layer.weight = torch.nn.Parameter(weight.clone(), requires_grad=False)
    return ww.WeightWatcher(model=torch.nn.Sequential(layer)).analyze(
        pl_package=package, ERG=True, traps=True, svd_method="accurate",
        plot=False, savefig=False, fix_fingers=False, min_evals=1,
        max_evals=100000, max_N=100000)


class MultiFit(unittest.TestCase):
    def test_shared_spectrum_matches_separate_calls(self):
        self.assertEqual(ww.__version__, "0.9.5")
        analyze = ww.WeightWatcher.analyze
        observed = []

        def count(watcher, **options):
            self.assertEqual(options["pl_package"], ["ww", "sharp_mp"])
            self.assertTrue(options["all_prefixes"])
            self.assertEqual(options["svd_method"], "fast")
            with patch.object(watcher, "apply_esd", wraps=watcher.apply_esd) as esd, \
                    patch.object(watcher, "combined_eigenvalues", wraps=watcher.combined_eigenvalues) as svd:
                result = analyze(watcher, **options)
                observed.append((esd.call_count, svd.call_count))
                return result

        for i, weight in enumerate(matrices()):
            with self.subTest(matrix=i):
                original = weight.clone()
                with patch.object(ww.WeightWatcher, "analyze", count):
                    rows = c.fit(weight, i, "K")
                self.assertTrue(torch.equal(weight, original))
                self.assertEqual(rows.ww_estimator.tolist(), ["MLE", "Slope-MP"])
                self.assertEqual(rows.status.tolist(), ["success", "failed" if i else "success"])
                self.assertEqual(rows.ww_error.ne("").tolist(), [False, bool(i)])
                self.assertTrue(rows.num_traps.ge(0).all())
                # WW's PyTorch adapter reads weights through torch_T_to_np (float32).
                # Use those same values in the independent float64 rank calculation.
                s2 = torch.linalg.svdvals(original.float().double()).square()
                p = s2[s2 > 0] / s2.sum()
                direct = torch.exp(-torch.dot(p, p.log())).item()
                np.testing.assert_allclose(rows.gram_effective_rank, direct, rtol=1e-10)
                for label, package in c.EST.items():
                    row = rows.loc[rows.ww_estimator == label].reset_index(drop=True)
                    ref = single(original, int(row.ww_seed.iloc[0]), package)
                    self.assertFalse(set(ref) - set(row), f"Missing {label} fields: {set(ref) - set(row)}")
                    pd.testing.assert_frame_equal(row[list(ref)], ref.reset_index(drop=True),
                                                  check_dtype=False, rtol=1e-9, atol=1e-11)
        self.assertEqual(observed, [(1, 1), (1, 1)])
