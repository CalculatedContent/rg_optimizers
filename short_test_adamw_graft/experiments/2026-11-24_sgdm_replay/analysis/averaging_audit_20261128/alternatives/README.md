# Alternative summaries of the Shakespeare matrix fits

This is an exploratory sensitivity audit of **existing** fitted spectra. It does
not change the primary estimator, rerun training, refit spectra, or select a
formula according to its distance from alpha = 2 or its correlation with accuracy.

The audit evaluates 11 finite, explicitly specified summary functions on all
three archived optimizer cohorts, five seeds per cohort, and 41 checkpoints per
seed. It verifies all 15 raw result files against the source archive's Git blob
and SHA256 manifest, and recomputes the original estimator from its 18 unique
matrix fits. The largest difference from the original primary values is
`1.7763568394002505e-15`.

## Findings

All values below are equal-seed means ± 95% Student-t confidence half-widths over
five seeds. They do not represent variation between the 18 matrices within a
single model.

| SGDM summary | 2,000 updates | 8,000 updates | 20,000 updates |
|---|---:|---:|---:|
| Original confidence arithmetic mean | 2.204 ± 0.074 | 1.974 ± 0.046 | 2.214 ± 0.087 |
| Equal-matrix arithmetic mean | 2.336 ± 0.214 | 2.405 ± 0.064 | 2.944 ± 0.246 |
| Equal-matrix median | 1.929 ± 0.075 | 1.872 ± 0.116 | 2.403 ± 0.420 |
| Confidence-weighted median | 1.894 ± 0.038 | 1.706 ± 0.132 | 1.668 ± 0.251 |
| Tail-count arithmetic mean | 2.032 ± 0.067 | 1.849 ± 0.059 | 1.909 ± 0.071 |
| Confidence-weighted geometric mean | 2.112 ± 0.054 | 1.866 ± 0.055 | 1.986 ± 0.075 |
| Confidence-weighted 10% trimmed mean | 2.151 ± 0.044 | 1.778 ± 0.069 | 1.946 ± 0.101 |
| Equal-family confidence means | 2.266 ± 0.056 | 2.093 ± 0.044 | 2.357 ± 0.079 |
| Fixed family-count allocation | 2.257 ± 0.078 | 2.033 ± 0.057 | 2.374 ± 0.096 |
| Confidence weights frozen at 2k | 2.204 ± 0.074 | 2.226 ± 0.101 | 2.678 ± 0.259 |
| Harmonic-excess diagnostic | 1.897 ± 0.046 | 1.702 ± 0.056 | 1.669 ± 0.058 |

The geometric and trimmed means reduce the influence of the upper-alpha tail and
give values near 2 at 20k. They are below 2 at 8k. Their 8k-to-20k increases still
occur in all five seeds: +0.120 ± 0.071 and +0.167 ± 0.107, respectively. Thus the
choice of summary changes both the numerical level and the amount of late drift;
it does not establish that the late matrix changes are absent.

The weighted median answers a different question: half the confidence-weighted
mass lies on either side of a typical alpha around 1.7. At 20k, 68.1% of the
original normalized confidence weight belongs to alpha values below 2, although
only 40 of the 90 layer-seed fits lie below 2. The arithmetic average also responds
to the remaining higher-alpha values. The divergence between weighted and
unweighted medians is evidence of heterogeneity and nonuniform influence, not
evidence that either median is the uniquely correct whole-model exponent.

Freezing the original confidence weights at 2k **increases** SGDM's late average
and drift: 2.226 to 2.678 between 8k and 20k. A simple claim that evolving
confidence weights alone manufacture the increase is therefore unsupported.
The exact symmetric decomposition of changing fits and changing weights belongs
to the companion decomposition audit.

## Apply alternatives to the controls too

| 20k summary | SGDM | Native AdamW | Modified AdamW |
|---|---:|---:|---:|
| Original confidence arithmetic mean | 2.214 ± 0.087 | 3.247 ± 0.394 | 3.131 ± 0.375 |
| Confidence-weighted geometric mean | 1.986 ± 0.075 | 2.808 ± 0.305 | 2.711 ± 0.336 |
| Confidence-weighted 10% trimmed mean | 1.946 ± 0.101 | 3.008 ± 0.316 | 2.926 ± 0.307 |
| Confidence-weighted median | 1.668 ± 0.251 | 2.976 ± 0.181 | 2.951 ± 0.356 |
| Harmonic-excess diagnostic | 1.669 ± 0.058 | 1.970 ± 0.136 | 1.919 ± 0.272 |

The harmonic-excess diagnostic makes native AdamW close to 2 while putting SGDM
well below 2. It is included to demonstrate the importance of the estimand, not
as a validated replacement. Arithmetic, geometric, median, and harmonic-excess
summaries describe different functionals of the layer fits. No one of them is
automatically the power-law exponent of a pooled network spectrum.

## Family exclusion is a diagnostic only

Leaving out all four MLP-expansion matrices moves the 20k SGDM original-weight
average from 2.214 ± 0.087 to 2.045 ± 0.085. Leaving out the MLP-projection family
instead raises it to 2.465 ± 0.151. The original 18-matrix result combines these
different behaviors. Removing a family because it changes proximity to 2 would
change the model statistic after observing the outcome.

## Method definitions

`method_specification.json` contains the complete finite candidate list and was
written before this script computed any numerical summaries. The audit records
its SHA256. All candidates remain exploratory because these confirmation results
were already known before the sensitivity analysis was requested.

- The original matrix weight is `sqrt(n_tail)/(D+0.02)`.
- The equal median averages the two middle alpha values.
- The weighted median is the smallest ordered alpha at which cumulative
  normalized confidence weight reaches 0.5; no interpolation is used.
- The trimmed mean removes exactly 10% of probability weight from either end of
  the ordered alpha values, allowing fractional removal of boundary observations.
- The geometric mean is `exp(sum(p*log(alpha)))`.
- The harmonic-excess diagnostic is `1+1/sum(p/(alpha-1))`, only when all included
  alpha values exceed 1. It has **not** been established as a pooled MLE for the
  actual finite, correlated spectral fits.
- Equal-family weighting assigns each of six matrix types weight 1/6, thereby
  assigning one-third total weight to the two embeddings.
- Fixed family-count allocation uses the within-family confidence mean but
  assigns family weight `number_of_matrices_in_family/18`.
- Frozen-2k weights retain each seed and optimizer's normalized matrix weights
  from the prespecified 2,000-update budget. Values before 2k use future weights
  and are diagnostic only; they are not a proposed online statistic.

## Reproduce

Use Python with NumPy and SciPy and provide the prior source archive containing
the 15 raw result files and `data/source_manifest.json`:

```bash
python compare_averages.py --source /path/to/Shakespeare_GPT_Section_v12_Source
```

Outputs include all 6,765 seed-level estimator values, all trajectory summaries,
2k/8k/20k comparisons, paired changes, family-exclusion sensitivity, fit diagnostics,
and immutable source provenance. The original primary results are unchanged.

## Recommendation

Retain the original result as the declared primary statistic. Present a robust
sensitivity summary and matrix-family results alongside it. If a replacement is
adopted, specify the target quantity and justify its aggregation law before
testing it on new held-out runs or models. A numerical value closer to 2 in this
already-observed cohort is not sufficient justification.
