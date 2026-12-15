import unittest

import numpy as np

from scipy.special import betainc

from run_robustness import CAP, CASES, H, MODELS, draw, tail_quantile
from run import grid


class TestRobustness(unittest.TestCase):
    def test_quantiles(self):
        u = np.linspace(0.0001, 0.9999, 301)
        t = 2.
        for case, family in zip(CASES, ("sharp", "sharp", "soft", "finite")):
            for a in (1.8, 2., 2.5):
                x = tail_quantile(u, a, t, case)
                if family == "soft":
                    # The direct CDF rounds its beta argument to 1 in the upper tail.
                    beta = (a - 1) / H
                    cdf = 1 - betainc(beta, 1 - beta, 1 / (1 + (x / t)**H))
                else:
                    cdf, _ = grid.tail_values(x, family, a, t, CAP * t)
                np.testing.assert_allclose(cdf, u, atol=1e-10)
                if family == "finite":
                    self.assertLess(x.max(), CAP * t)
                if family == "soft":
                    self.assertLess(x.min(), t)

    def test_pairing(self):
        for model in MODELS:
            def sample(case, split="train"):
                return draw(model, 64, 128, 2., 1, split, case)[0]
            base = sample("baseline")
            np.testing.assert_array_equal(base["x"], sample("baseline")["x"])
            self.assertFalse(np.array_equal(base["x"], sample("baseline", "test")["x"]))
            if model == "covariance":
                self.assertAlmostEqual(base["projector"].sum(), base["mask"].sum())
            for case in CASES:
                data = sample(case)
                self.assertTrue(np.all(np.diff(data["x"]) <= 0))
                self.assertTrue(np.all(data["x"] > 0))
                same_part = case == "distorted_bulk"
                if model == "covariance":
                    np.testing.assert_array_equal(data["mask"], base["mask"])
                    idx = (data["mask"] == same_part)
                    np.testing.assert_array_equal(data["population"][idx], base["population"][idx])
                else:
                    np.testing.assert_array_equal(data["x"][data["labels"] == same_part],
                                                  base["x"][base["labels"] == same_part])


if __name__ == "__main__":
    unittest.main()
