import unittest
import numpy as np
import pandas as pd
from experiment import ALPHAS, METHODS, cutoff_mle, fit, plant, synthetic
from report import gaps


class Tests(unittest.TestCase):
    def test_retained_and_planted(self):
        np.testing.assert_allclose(plant(np.array([.2, .4]), np.log([2., 4.]), 3., 1.),
                                   [2., np.sqrt(2), .4, .2])

    def test_cutoff_floor_and_known_likelihood(self):
        r = dict(tail_onset=.5, bulk_mean=.25, q=1.)
        x = np.exp(np.linspace(.1, 1.9, 10))
        self.assertEqual(cutoff_mle(x, r), (2., 10, 1.))
        self.assertTrue(np.isnan(cutoff_mle(x[1:], r)[0]))

    def test_pairing(self):
        d = list(synthetic(128, 1, .25, 1))
        self.assertEqual(len(d), 60)
        other = list(synthetic(128, 1, .25, 1))
        for (meta, x), (_, y) in zip(d, other):
            np.testing.assert_array_equal(x, y)
            if meta["arm"] == "far":
                self.assertEqual(meta["bulk_above"], 0)
        self.assertFalse(np.array_equal(d[0][1], d[30][1]))
        np.testing.assert_allclose(d[5][1][32:], d[6][1][32:])
        self.assertEqual({m["alpha"] for m, _ in d}, set(ALPHAS))

    def test_direction_and_unknowns(self):
        df = pd.DataFrame([dict(**a, k=100, method="oracle", estimate=a["alpha"], spec_id=i)
                           for i, (a, x) in enumerate(synthetic(128, 1, .125, 1))])
        p = gaps(df)
        self.assertEqual(len(p), 60)
        self.assertTrue(p.error.eq(0).all())
        self.assertTrue((p[p.pair == "3:4"].gap == 1).all())
        df.loc[df.side == "B", "estimate"] = np.nan
        self.assertTrue(gaps(df).gap.isna().all())

    def test_production_fits(self):
        meta, x = next(synthetic(128, 1, .25, 1))
        fits = list(fit(x, (128, 128)))
        self.assertEqual({r["method"] for r in fits}, set(METHODS))
        for r in fits:
            if r["method"] != "CutoffMLE":
                self.assertEqual(r["status"], "ok")
                self.assertTrue(np.isfinite(r["estimate"]))


if __name__ == "__main__":
    unittest.main()
