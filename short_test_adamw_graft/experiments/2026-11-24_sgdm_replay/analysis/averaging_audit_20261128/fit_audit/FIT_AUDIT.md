# Why several SGDM layer fits can distort the model average

This is a read-only audit of the five archived SGDM Shakespeare runs, seeds 1340–1344. It uses all 3,690 stored matrix fits (5 seeds × 41 measurements × 18 unique matrices). It performs no training, refitting, hyperparameter changes, exclusions, or changes to the original statistic. The data come from GitHub Actions run 45386899611 and immutable result commit `23ba932c01d63653985c28ef9df5ef3804ee4297` in `CalculatedContent/rg_optimizers`.

## Main finding

Several late high-alpha values describe very short, narrow pieces of a spectrum. The automatic fit also switches between substantially different lower cutoffs. The original arithmetic average therefore mixes estimates of different spectral regions, and a small number of large values retain considerable influence despite receiving small weights. This diagnoses a real measurement vulnerability. It does not establish that every change in the average is an artifact, or that continued improvement in predictive performance requires alpha to remain at 2.

## The frozen fitting procedure

The archived `short_test/common.py::spectrum` asserts WeightWatcher 0.7.7, wraps each two-dimensional parameter matrix as an isolated linear layer, and calls `ww.WeightWatcher(m).analyze()` without arguments. It counts the tied token/output embedding once, retains packed QKV matrices, and excludes one-dimensional LayerNorm parameters. The method records 18 matrices.

Inspection of the downloadable 0.7.7 wheel shows the relevant defaults:

- Ordinary continuous `POWER_LAW`, using WeightWatcher's internal `WWFit` implementation.
- `fix_fingers=False`; no `xmin_max`; `xmax=None`; default eigenvalue threshold `1e-5` before fitting.
- The standard implementation searches every candidate lower cutoff except the final eigenvalue. It chooses the smallest empirical-versus-fitted CDF distance `D`.
- Candidate tails can contain as few as 2 values. The separate small-N routine is triggered by the *entire supplied spectrum* containing fewer than 20 values, not by the eventual selected tail being small. It therefore does not provide a minimum-tail-size rule for the 128-eigenvalue projection matrices considered here.
- The ordinary estimator uses `alpha = 1 + n / sum(log(x/xmin))`. Its theoretical CDF is the untruncated Pareto CDF. Recorded `xmax` is the largest retained observed eigenvalue, not an upper-truncated-likelihood correction.
- Warnings are threshold labels: `under-trained` means alpha > 6; `over-trained` means alpha < 2. They are not independent tests of predictive performance or of the power-law hypothesis.

The result histories retain fitted parameters, norms and other summaries, but not raw eigenvalue arrays, alternative-cutoff likelihoods, or goodness-of-fit bootstrap tests. Saved weights exist at 2,000 and 20,000 updates. Intermediate raw spectra cannot be reconstructed from the fit summaries alone.

## The largest endpoint fit uses seven eigenvalues

The first block's attention output projection (`transformer.h.0.attn.c_proj.weight`) gives the largest alpha in every seed at 20,000 updates. This is a 128 × 128 matrix. Its fitted tail contains only 7–15 eigenvalues and covers less than one-quarter of a decade in every seed.

| Seed | Alpha at 8k | Alpha at 20k | Tail count at 20k | D at 20k | Reported sigma | Tail span, decades |
|---|---:|---:|---:|---:|---:|---:|
| 1340 | 4.2723 | 13.5682 | 7 | 0.12987 | 4.7503 | 0.0970 |
| 1341 | 5.9200 | 7.3550 | 11 | 0.11245 | 1.9161 | 0.1962 |
| 1342 | 6.5803 | 7.7629 | 12 | 0.12311 | 1.9523 | 0.1928 |
| 1343 | 4.6236 | 7.4075 | 11 | 0.11750 | 1.9319 | 0.1816 |
| 1344 | 7.3781 | 6.3681 | 15 | 0.10857 | 1.3860 | 0.2365 |

The next high-alpha matrix is the first block's MLP output projection (`transformer.h.0.mlp.c_proj.weight`). Its endpoint alpha ranges from 4.417 to 6.559, using 6–15 eigenvalues over 0.228–0.413 decades. The first block's MLP expansion is another high-alpha matrix, with endpoint values around 4.4–4.7. The CSV outputs give exact values and full trajectories.

These ranges describe limited empirical support for a long power-law tail. They do not by themselves prove that the fit is false, nor justify excluding a layer merely because its alpha is high.

## The fitted cutoff can jump while the spectral maximum barely changes

Seed 1340's attention output projection provides a particularly clear example:

| Updates | Alpha | Tail count | xmin | xmax | D |
|---|---:|---:|---:|---:|---:|
| 17,500 | 13.1371 | 7 | 3.64964 | 4.60729 | 0.13361 |
| 18,000 | 3.8270 | 30 | 2.03093 | 4.57881 | 0.14887 |
| 18,500 | 13.6945 | 7 | 3.65646 | 4.56591 | 0.13627 |

The fitted region alternates between the top seven and top thirty eigenvalues. The maximum eigenvalue changes by less than 1% between successive measurements. This supports an interpretation of fit-regime switching; the sequence cannot be read as a continuous measurement of one fixed spectral tail. It does not prove that every underlying eigenvalue stayed fixed, because intermediate weight spectra are unavailable.

Another example occurs for seed 1343 at 11,500/12,000/12,500 updates. Alpha changes 4.302 → 9.479 → 4.242 while the fitted tail count changes 25 → 9 → 25. The corresponding D values are 0.141995 → 0.141790 → 0.138833. Similar KS discrepancies can select very different portions of the spectrum.

## Short tails become more common during training

The counts below use all 90 matrix–seed fits at each budget. The thresholds are descriptive diagnostics, not proposed acceptance criteria.

| Updates | Tail count < 10 | Tail count < 20 | Span < 0.25 decades | Span < 1 decade | Alpha > 6 |
|---|---:|---:|---:|---:|---:|
| 2,000 | 1 | 7 | 1 | 21 | 2 |
| 8,000 | 0 | 23 | 2 | 26 | 2 |
| 20,000 | 5 | 41 | 6 | 44 | 7 |

## Why the existing confidence weight is not inverse-variance confidence

The original weight is `sqrt(n_tail)/(D+0.02)`. Here D is a CDF discrepancy. It is neither a confidence interval nor an estimated variance. Minimizing D over candidate cutoffs also means that D describes the winning selected region, rather than providing a separate validation of that selection.

All 3,690 stored sigma values agree, to at most 6.17 × 10^-11 rounding error, with `sigma = (alpha−1)/sqrt(n_tail)`. Thus the current weight also equals `(alpha−1)/(sigma*(D+0.02))`. It accounts for tail count but does not penalize the alpha-dependent absolute standard error. In seed 1340 at 20k, the attention output fit has alpha 13.568 and sigma 4.750; its normalized weight is only 1.414%, yet it contributes 0.1919 to the model average and +0.1636 to the average's displacement from 2.

Reported sigma is an idealized Pareto standard-error formula conditional on the selected cutoff. It does not account for cutoff selection, incorrect distributional form, or correlations among eigenvalues. Replacing the original weight mechanically by `1/sigma²` would introduce a different problem: it would favor lower-alpha layers by construction when true layer values differ. It is not a validated correction to the scientific estimand.

## What a harmonic or pooled estimator would estimate

An arithmetic average of heterogeneous layer alphas is a defined descriptive summary. It is not automatically the power-law exponent of a pooled spectrum. A mixture of different unbounded Pareto tails generally has a scale-dependent local slope; its far tail is eventually dominated by the smallest component alpha, rather than their arithmetic mean.

For a common continuous untruncated Pareto alpha, known fixed layer-specific lower cutoffs, and independent tail observations, the pooled maximum-likelihood estimate is

`alpha_pool = 1 + sum(n_l) / sum(n_l/(alpha_l−1))`.

This identity follows from pooling the log-exceedance sums. It is a count-weighted harmonic mean of `alpha−1`, followed by adding 1. It assumes each input alpha uses the ordinary Pareto MLE and the same common-alpha statistical model. Weighting layers equally, or by the existing D-based weights, gives a different objective and estimand. Heterogeneous layer tails, estimated cutoffs, finite spectral support, and correlated eigenvalues all limit the literal pooled-Pareto interpretation here.

A harmonic summary can still be useful as an explicitly exploratory measure of average log-tail spread. It should not be described as the uniquely correct model alpha, or selected because it lands nearer 2. Comparing it with the original average measures sensitivity to aggregation; it does not by itself validate the theory or explain predictive accuracy.

## Recommended next interpretation

Preserve the previously declared original average and the across-seed uncertainty. Alongside it, report layer/family variation, tail coverage, and cutoff stability. Treat robust or harmonic summaries as sensitivity analyses until an independently specified estimand and fitting protocol justify promotion to a primary statistic. A future confirmation protocol should fix any minimum-tail, span, or cutoff-stability rules before examining its held-out optimizer results. Fit-quality decisions should apply equally across optimizers and budgets and should never depend on proximity to 2.

## Reproduce this audit

Run with standard-library Python:

```bash
python audit_tail_fits.py --source-root /path/to/Shakespeare_GPT_Section_v12_Source --output-dir /path/to/audit-output
```

Outputs:

- `all_sgdm_fit_diagnostics.csv`: all 3,690 rows, including tail spans, weights and contributions.
- `first_block_high_alpha_traces.csv`: all 41 checkpoints for the three named matrices in every seed.
- `top_three_endpoint_alpha_by_seed.csv`: the largest three endpoint fits per seed.
- `adjacent_fit_changes_ranked.csv`: consecutive-measurement changes ranked by absolute alpha change.
- `tail_fit_summary.json`: counts, source hashes, original run and immutable commit.

Package provenance: the downloaded `weightwatcher-0.7.7-py3-none-any.whl` has SHA-256 `cdc0ec3b3026af1fa2e1f8363fdc9b009ead5bd5f6a7a90da474c2d5a899a217`. This audit inspects that published version and corroborates its standard sigma formula against all archived fits; it does not claim a separately verified historical wheel-byte hash. Relevant implementation files are `weightwatcher/WW_powerlaw.py`, `weightwatcher/weightwatcher.py`, and `weightwatcher/constants.py`. The downloaded third-party source is scratch reference material and need not be added to the experiment repository.

Primary source locations:

- [Archived experiment run](https://github.com/CalculatedContent/rg_optimizers/actions/runs/45386899611)
- [Immutable experiment source/results](https://github.com/CalculatedContent/rg_optimizers/tree/23ba932c01d63653985c28ef9df5ef3804ee4297/short_test_adamw_graft/experiments/2026-11-24_sgdm_replay)
- [WeightWatcher 0.7.7 release](https://pypi.org/project/weightwatcher/0.7.7/)
- [WeightWatcher source repository](https://github.com/CalculatedContent/WeightWatcher)
