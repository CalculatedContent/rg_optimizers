# Does a common denominator correct the proposed-window bias?

The parent study found that allowing each candidate to set the length h of its own scoring window favored large tail fractions. The normalized conditional term is the ordinary Anderson–Darling statistic divided by h. To test the effect of that denominator, multiply that term by h/n. This gives both the full and conditional terms the same denominator n. The conditional window still varies across candidates.

We reran the reduced Silverstein search on the 96 Pareto control pairs, 32 no-Pareto control pairs and eight final Muon K/Q spectra. The unscaled baseline reproduced the earlier winners for all 136 matrices. Each additional winner passed a separate NumPy score check. The two scaled variants score the largest k modes or the k−1 modes strictly exceeding the k-th largest observation.

| Criterion | Mean absolute onset error | Median absolute onset error | Mean absolute rank error | Selected ≥ 64 modes | Held-out KS |
|---|---:|---:|---:|---:|---:|
| Full AD, same support | 19.00% | 18.55% | 6.91 | 4/96 | 0.02471 |
| All k, unscaled | 47.93% | 38.94% | 77.53 | 70/96 | 0.03013 |
| All k, scaled by k/n | 33.93% | 25.22% | 49.59 | 44/96 | 0.02811 |
| Above k-th, scaled by (k−1)/n | 33.94% | 23.11% | 47.03 | 43/96 | 0.02764 |

The common denominator reduced mean onset error by 29.2% relative to the unscaled all-k objective. It still selected at least half the spectrum in 45.8% of controls where every true rank was at most 32. Muon L1 K remained at α = 6.5 and rank 127 for both rescalings. This adjustment alone cannot justify scoring candidates over different supports.

Run `python dyadic/coverage/scaled.py` from the grid directory after [the primary replay](README.md). See [per-case results](out/scaled.csv) and [summaries](out/scaled_summary.csv).
