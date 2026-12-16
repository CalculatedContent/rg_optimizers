"""Small CPU regression tests for the Modern-29M appendix analysis."""

import csv
import gzip
import logging
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import analysis as a
import numpy as np
import torch

import vectors
from appendix_report import make_report


class AnalysisTests(unittest.TestCase):
    def test_validation_selection_and_pruned_best(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for step, val, test in [(0, 1, 1), (10, 25, 40), (20, 25, 10)]:
                row = {"step": step, "validation_ppl": val, "test_ppl": test}
                torch.save({"model": {}, "metrics": row}, root / f"step-{step}.pt")
            a.write(
                root / "spectral_records/step-30.json",
                {"summary": {"step": 30, "validation_ppl": 24}},
            )
            choice, *_ = a.inventory(root)
            self.assertEqual(tuple(choice["best_recorded"]), (24, 30))
            self.assertEqual(tuple(choice["best_saved"]), (25, 10))
            a.write(root / "metrics-10.json", {"step": 10, "validation_ppl": 23})
            with self.assertRaisesRegex(RuntimeError, "Conflicting metrics"):
                a.inventory(root)

    def test_ww_cpu_fits(self):
        x = np.random.default_rng(41).pareto(1.5, 128) + 0.5
        _, rows, keep = a.metrics(("L0_K", (128, 384), x))
        self.assertEqual(set(keep), set(a.METHODS))
        for r in rows:
            self.assertEqual(r["test_status"], "ok", r)
            self.assertEqual(r["k_keep"], len(keep[r["method"]]))
            self.assertTrue(0 <= r["ks"] <= 1)
            self.assertGreaterEqual(r["loglog_rmse"], 0)
        with self.assertRaises(ValueError):
            a.metrics(("incomplete", (128, 384), x[:-1]))

    def test_slope_test_support_differs_from_retained_set(self):
        fit = {
            "alpha": 2.0,
            "tail_onset": 4.0,
            "q": 1.0,
            "bulk_mean": 2.0,
            "tail_ks": 0.1,
            "posterior_indices": [0, 2, 3],
        }
        x = np.arange(1.0, 21.0)
        with patch.object(a, "fit_sharp_mp", return_value=fit):
            r, ids = a.fit(x, (20, 20), "Slope_MP", True)
        self.assertEqual((r["test_cutoff"], r["k_test"], r["k_keep"]), (8.0, 13, 3))
        self.assertEqual(ids, [0, 2, 3])
        self.assertAlmostEqual(r["energy_keep"], (20 + 18 + 17) / x.sum())
        residual = np.log((np.arange(13) + 0.5) / 13) + np.log(x[:6:-1] / 8)
        self.assertAlmostEqual(r["loglog_rmse"], np.linalg.norm(residual) / np.sqrt(13))

    def test_bootstrap_boundary_and_failed_refits(self):
        obs = {"test_status": "ok", "ks": 0.5}
        for hits, failed, decision in [(17, 0, "fail"), (18, 0, "pass"), (17, 1, "unresolved")]:
            sims = [
                {
                    "rep": i,
                    "ks": 0.5 if i < hits else 0.1,
                    "test_status": "ok" if i < 360 - failed else "failed",
                }
                for i in range(360)
            ]
            r = a.bounds(obs, sims, 360)
            self.assertEqual(r["decision"], decision)
            self.assertEqual(
                (r["p_lower"], r["p_upper"]), ((1 + hits) / 361, (1 + hits + failed) / 361)
            )
            self.assertEqual(r["p_value"] is None, bool(failed))
        with self.assertRaises(RuntimeError):
            a.bounds(obs, sims[:-1], 360)

    def test_paired_draws_and_cache_resume(self):
        arr = {"L0_Q": ((32, 32), np.arange(1.0, 33.0))}
        rows = [
            {
                "matrix": "L0_Q",
                "step": 10,
                "method": m,
                "alpha": 2.0,
                "test_cutoff": 10.0,
                "test_status": "ok",
                "ks": 0.25,
            }
            for m in a.METHODS
        ]
        with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(1) as pool:
            out = Path(tmp)
            args = (pool, rows, arr, out / "cache", out, 3)

            def fake_fit(x, shape, method, observed):
                return {"method": method, "test_status": "ok", "ks": 0.25}, []

            with patch.object(a, "fit", side_effect=fake_fit) as fit:
                a.boot(*args)
                self.assertEqual(fit.call_count, 3 * len(a.METHODS))
                fit.reset_mock()
                a.boot(*args)
                fit.assert_not_called()
            with gzip.open(out / "refits.csv.gz", "rt") as f:
                samples = list(csv.DictReader(f))
            for i in range(3):
                draw = [r for r in samples if int(r["rep"]) == i]
                self.assertEqual({r["method"] for r in draw}, set(a.METHODS))
                self.assertEqual(len({r["sample_sha256"] for r in draw}), 1)

    def test_vector_orientation_and_null_modes(self):
        small_null = vectors.null_thresholds
        with patch.object(vectors, "null_thresholds", side_effect=lambda d: small_null(d, 32)):
            modes, stats, thresholds = vectors.profiles(
                np.eye(3), np.eye(3, 4), [9.0, 4.0, 0.0], {"Slope_MP": [0, 2]}
            )
        self.assertEqual(set(thresholds), {"3", "4"})
        self.assertEqual(len(modes), 6)
        self.assertEqual(sum(m["valid"] for m in modes), 4)
        for r in stats:
            if r["group"] == "retained":
                self.assertEqual((r["n_modes"], r["n_vectors"]), (2, 1))
                self.assertAlmostEqual(r["entropy_mean"], 0.0)
                self.assertAlmostEqual(r["pr_mean"], 1.0)
                self.assertAlmostEqual(r["ww_localization_mean"], 1.0)

    def test_matched_report_excludes_embedding_and_short_tails(self):
        rows = [
            {
                "matrix": name,
                "step": 10,
                "method": m,
                "alpha": 2.0,
                "ks": 0.1,
                "loglog_rmse": 0.2,
                "k_test": 12,
                "test_status": "ok",
                "decision": "pass",
            }
            for name in ("L0_K", "L0_Q", "EMBED")
            for m in a.METHODS
        ]
        next(r for r in rows if r["matrix"] == "L0_K" and r["method"] == "WWFit")["test_status"] = (
            "short_tail"
        )
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            with patch.object(logging.getLogger("fontTools"), "level", logging.WARNING):
                make_report(out, rows)
            with (out / "matched.csv").open() as f:
                matched = {
                    r["baseline"]: int(r["matched"])
                    for r in csv.DictReader(f)
                    if r["group"] == "backbone" and r["method"] == "Silverstein"
                }
            self.assertEqual(matched, {"WWFit": 1, "Thamm_MLE": 2})
            self.assertTrue((out / "attention.pdf").read_bytes().startswith(b"%PDF"))
            self.assertIn("Silverstein", (out / "appendix.tex").read_text())


if __name__ == "__main__":
    unittest.main()
