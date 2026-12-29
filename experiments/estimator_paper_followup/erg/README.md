# Why the trace-log can test a joint fit

SETOL gives a trace-log condition on the retained spectrum. Its value depends
on the unit of eigenvalue scale. Changing that unit from g to c g shifts the
trace by −k log(c). The condition alone leaves the normalization open. We use
the geometric mean of the fitted Pareto law, g = t exp[1/(α−1)], as a
statistical choice. A first-principles RG derivation remains open.

For a fixed empirical tail and cutoff, the negative Pareto log-likelihood
score divided by k equals the mean of log(λ/g). MLE sets it to zero.
Slope MP uses CDF and survival-slope residuals. Silverstein fits a population
law through its sample spectral distribution. Neither enforces the empirical
Pareto score. Their agreement with the crossing can therefore be measured.
The shared eigenvalues still couple the diagnostics, and the crossing does
not establish which modes preserve performance. The Silverstein scale uses
population units, so the observed sample residual is a diagnostic only.

Run `python audit.py /path/to/fits.csv output` with the extracted
[localization report](https://github.com/CalculatedContent/rg_optimizers/actions/runs/49372940140/artifacts/16800078807).
The audit checks the input digest, pairs all three methods and both scales,
and exports the 15 omitted triples separately. It reads the stored residual
on the selected modes, which can differ from the top-k prefix used for the
first-negative crossing. It also checks the likelihood and rescaling identities
on an independent illustrative tail.

| Estimator | Median absolute trace per selected mode | Within 1e-9 of zero | Median absolute rank gap, arithmetic → geometric |
|---|---:|---:|---:|
| MLE/KS | 1.19e-16 | 880/880 | 45.5 → 1 |
| Slope MP | 0.03578 | 0/880 | 46 → 2 |
| Silverstein | 0.17497 | 0/880 | 20 → 12 |

These are descriptive comparisons on the same 880 checkpoint-layer pairs.
