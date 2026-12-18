# Silverstein benefits from a grid start when the bulk overlaps the tail

The common reduced grid gives Silverstein a useful **starting point** even when the grid minimum estimates the onset poorly. On 47 random-tail spectra where the six-window seed led to a resolved fit, continuing to the WeightWatcher CDF optimum reduced mean absolute population-onset error from 32.54% to 12.59%. The corresponding mean held-out AD per observation fell from 0.002570 to 0.000988. Both values use the same 47 cases, not a comparison between different grids. See [refinement.csv](out/refinement.csv).

## The result depends on the recovery target

All rows use the same 48 random-tail matrix pairs. Each start uses the WW CDF objective. The stock default tries several nearby starts. The other rows use one center each. Errors and mean held-out scores use resolved fits. A missing fit earns no hit. A cutoff hit requires a population onset within 25% of truth. A joint hit also requires exponent error at most 0.25 and implied rank error at most four.

| Center | Resolved | Mean onset error | α MAE | Rank MAE | Cutoff hits | Joint hits | Mean held-out KS |
|---|---:|---:|---:|---:|---:|---:|---:|
| Default | 47 | 17.58% | 0.667 | 5.60 | 40 | 15 | 0.02429 |
| Slope-MP | 47 | 16.55% | 0.597 | 5.64 | 41 | 15 | 0.02432 |
| WWFit | 48 | 16.62% | 0.814 | 8.02 | 42 | 16 | 0.02488 |
| Full AD grid | 48 | 15.42% | 0.728 | 8.65 | 43 | 16 | 0.02422 |
| Six-window grid | 47 | 12.59% | 0.626 | 5.66 | 44 | 17 | 0.02423 |
| Four-window grid | 48 | 13.32% | 0.686 | 6.44 | 45 | 19 | 0.02418 |

The six-window center lowered mean cutoff error by 28.4% relative to the default on the same 47 resolved pairs. A paired, design-stratified bootstrap gave a difference of −4.99 percentage points, with a descriptive 95% interval of −8.91 to −1.71. The independent midpoint suite did not reproduce that advantage. Mean error there was 11.42% versus 11.39%. The four-window center reached 10.01%. The four-window center also recovered all three targets simultaneously on 50 of 96 positive controls, versus 41 for the default. We evaluated multiple rules on these simulations, so a fresh set of controls should precede a change to the production default. See [contrasts.csv](out/contrasts.csv) and [recovery.csv](out/recovery.csv).

## CDF agreement can hide parameter ambiguity

In the random-tail overlap design, α = 2, population tail rank = 6 and true onset = 1.2. Default and six-window starts both resolved 15 of 16 matrices. Their mean cutoff errors were 37.07% and 21.26%, respectively. Yet their mean held-out KS distances were almost identical at 0.02223 and 0.02210. Only one six-window solution recovered all three parameters. The four-window center recovered three. In the separated design all three methods recovered 12 of 16. Regenerate [designs.csv](out/designs.csv) from the compressed control table with `python dyadic/starts/designs.py`.

On the 32 negative controls, the solver still returned an exponent 20 times for the default and six-window start, 18 times for the four-window start and 24 times after pooling. A successful numerical solve provides no test for the existence of a power law. Compare against non-Pareto alternatives before interpreting an exponent.

## Two Muon-control final layers

**K1.** The default, WWFit, full AD and six-window starts reached the refusal boundary. The Slope-MP and four-window centers returned α = 1.126 and 1.173 with just three implied modes each. Their estimated population onsets were 7.49 and 10.38. The apparent agreement in α comes from two weakly supported returns.

**K2.** The Slope-MP center returned α = 1.340 and four modes. The full-AD center returned 6.499957 and 125 modes. This second solution sits 0.000043 from the upper bound and passes the library's 0.00001 refusal tolerance. Population onsets changed from 6.54 to 5.75, yet empirical cutoffs changed from 24.586 to 0.005635. A nearly stable population onset need not imply a stable sample cutoff or compressed rank.
