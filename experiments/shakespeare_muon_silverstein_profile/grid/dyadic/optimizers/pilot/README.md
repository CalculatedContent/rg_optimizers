# Matched optimizer pilot

The pilot logged 960 attempts from 32 trained spectra and 32 paired overlap controls, five starting vectors and three solvers. We verified identical starting coordinates in all 319 initialized triplets. One Slope-MP start failed before optimization on the midpoint control `mid:overlap:9`. The other four starts on that matrix remained available. In a separate comparison, all 250 overlapping TRF records matched the start study on fit status and on available α, population onset, rank, cost and tail KS.

## Solver stability on trained matrices

In 19 of 160 matrix–start combinations, at least one solver accepted a fit and another refused it. Of the 120 combinations where all solvers accepted a fit, 17 had α spreads of at least one, and the empirical xmin changed by at least a factor of two in 24. The median α spread was only 0.011. These exceptions matter when analyzing individual matrices.

For six I-JEPA matrices, the solvers agreed to within one unit of α in all 27 complete triplets. Yet 11 of these 27 had a twofold or larger change in sample cutoff. In the eight original Muon matrices, the three solvers accepted a fit in only 13 of 40 combinations. Five of these 13 had an α spread of at least one. The [per-group results](by_group.csv) use dependent measurements on deliberately selected matrices.

## Which fit should we keep?

For each synthetic overlap matrix, pool up to 15 accepted fits and choose the minimum of one specified training metric. Break ties by objective cost, start name and solver name. Each metric then predicts one solution per independent matrix. The [selection table](selection.csv) scores the predictions against the known generating parameters and the fresh partner. Both designs have α = 2, tail rank 6, population onset 1.2 and 128 modes. One design fixes the population tail at quantile midpoints, and the other draws its tail randomly. A joint hit requires onset error ≤25%, |Δα| ≤0.25, and absolute rank error ≤4.

| Training metric | Onset hits / 32 | Joint hits / 32 | Mean absolute onset error |
|---|---:|---:|---:|
| Full AD | 22 | 6 | 27.7% |
| Full KS | 23 | 5 | 52.2% |
| Upper-tenth KS | 26 | 5 | 32.3% |
| WW optimization cost | 19 | 2 | 38.1% |
| Four-window Joint AD | 23 | 8 | 29.9% |
| Six-window Joint AD | 25 | 13 | 38.3% |

Six-window selection recovered all three quantities most often. It succeeded on just 4 of 16 random-tail cases. Full AD minimized mean cutoff error. Upper-tenth KS placed the most cutoffs within the 25% tolerance. These different rankings reflect how much each criterion penalizes rare large errors and whether it rewards recovering the exponent and rank alongside the onset. All comparisons here are exploratory.

Run `python dyadic/optimizers/by_group.py` and `python dyadic/optimizers/selection.py` after the pilot report to regenerate the two supplemental tables.
