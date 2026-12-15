"""Regression checks for the conventional Thamm bootstrap estimator."""
import unittest
from unittest.mock import patch

import numpy as np

if __package__:
    from . import mle
else:
    import mle


class TestMLE(unittest.TestCase):
    def test_powerlaw_15(self):
        # Reference values from powerlaw 1.5 Fit(x, xmax=max(x), verbose=False).
        # Exercise resampled observations including repeated xmin and xmax.
        cases = [
            ([.01, .1, .3, .3, .3, .45, .52, .52, .55, .56, .7, .8,
              1.3, 2.2, 3.1, 8.7, 50.],
             (1.796118812642308, .3, 15, .09408710134788023)),
            ([1., 2., 3., 5., 5., 7., 9., 10., 12., 14., 15., 16., 22., 22.],
             (4.196168159619576, 12., 6, .33333333333333337)),
            ([.01, .05, .05, .05, .08, .13, .15, .16, .24, .31, .32, .39, .49,
              .50, .54, .66, .68, .81, .95, 1.2, 1.5, 2., 3., 5.4, 13.],
             (2.0141538803267505, .49, 13, .102955694752497)),
        ]
        for x, expected in cases:
            for data in (x, [0.] + x[::-1]):
                np.testing.assert_allclose(mle.fit(data), expected, rtol=1e-12)

    def test_matches_exhaustive_search(self):
        rng = np.random.default_rng(1340)
        for size in (10, 64, 128, 300, 1000):
            x = np.sort(rng.lognormal(size=size))
            for sample in (x, rng.choice(x, size=size)):
                actual = mle.fit(sample)
                with patch.object(mle, "_index", None):
                    expected = mle.fit(sample)
                np.testing.assert_allclose(actual, expected, rtol=1e-12)

    def test_invalid(self):
        for data in ([], [0., 0.], [1., 1.], [np.nan, 1.], [1., -1.],
                     [np.inf, 2.], [[1., 2.]]):
            with self.assertRaises(ValueError):
                mle.fit(data)


if __name__ == "__main__":
    unittest.main()
