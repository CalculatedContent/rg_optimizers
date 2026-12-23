"""Verify full paired rows against two ordinary WeightWatcher calls."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
import weightwatcher as ww

from ladder.metrics import OPTIONS, PACKAGES, _clean, analyze_matrix


class MetricTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        rng = np.random.default_rng(3)
        self.w = (.01 * rng.standard_normal((144, 128)) +
                  .006 * rng.standard_normal((144, 16)) @ rng.standard_normal((16, 128))).astype("f4")

    def test_native_parity_and_membership(self):
        rows = analyze_matrix("projection", self.w, self.out, 42)
        self.assertEqual(json.loads((self.out / "metrics.json").read_text()), rows)
        vec = pd.read_csv(self.out / "modes.csv.gz")
        with np.load(self.out / "spectra.npz", allow_pickle=False) as spectra:
            np.testing.assert_allclose(spectra["observed"][::-1], vec.ww_eigenvalue)
            self.assertEqual(len(spectra["mle_xmins"]), len(spectra["mle_Ds"]))
            self.assertEqual(len(spectra["trap_eigenvalues"]), rows["mle"]["num_traps"])
        np.testing.assert_allclose(vec.u_vec_entropy_norm, vec.u_vec_entropy / np.log(100))
        self.assertEqual(rows["mle"]["rand_distance"], rows["slope_mp"]["rand_distance"])
        for tag, package in PACKAGES.items():
            row = rows[tag]
            self.assertTrue(row["analysis_complete"], row.get("analysis_error"))
            self.assertTrue(row["fit_ok"])
            watcher = ww.WeightWatcher(model={"measurement.weight": torch.from_numpy(self.w)},
                                       log_level="ERROR")
            np.random.seed(42)
            native = watcher.analyze(pl_package=package, **OPTIONS)
            self.assertEqual(_clean(native.iloc[0].to_dict()), {key: row[key] for key in native})
            self.assertEqual(list(native), list(pd.read_csv(self.out / f"{tag}.csv")))
            selected = vec[vec[tag + "_selected"]]
            self.assertEqual(len(selected), row["num_pl_spikes"])
            self.assertEqual((vec[tag + "_region"] == "tail").sum(), row["num_tail_vector_modes"])
            for side in ("u", "v"):
                self.assertAlmostEqual(selected[side + "_vec_entropy"].mean(),
                                       row["selected_mean_" + side + "_vec_entropy"])

    def test_no_tail(self):
        rows = analyze_matrix("degenerate", np.ones((32, 128), dtype="f4"), self.out, 7)
        for tag, row in rows.items():
            self.assertFalse(row["fit_ok"])
            self.assertFalse(row["erg_ok"])
            self.assertTrue(row["vectors_ok"])
            self.assertTrue((self.out / f"{tag}.csv").exists())

    def test_failed_validation_preserves_captures(self):
        with patch("ladder.metrics._collect", side_effect=ValueError("test failure")):
            rows = analyze_matrix("projection", self.w, self.out, 1)
        with np.load(self.out / "spectra.npz", allow_pickle=False) as spectra:
            for tag, row in rows.items():
                self.assertFalse(row["analysis_complete"])
                self.assertIn("test failure", row["analysis_error"])
                self.assertEqual(len(spectra[tag + "_observed"]), min(self.w.shape))
                self.assertTrue((self.out / f"{tag}_raw_modes.csv.gz").exists())


if __name__ == "__main__":
    unittest.main()
