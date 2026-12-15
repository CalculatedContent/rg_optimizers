# Can we recover a known tail exponent on a correlated background?

[GitHub Actions run 49472229168](https://github.com/CalculatedContent/rg_optimizers/actions/runs/49472229168) uses [WeightWatcher 0.9.1 at bc8ce561](https://github.com/CalculatedContent/WeightWatcher/commit/bc8ce561b4952fbee1d4a0ac1bea52e3ad594645). The experiment estimates the density exponent of a planted component in the **observed spectrum** of squared singular values. No population parameter enters the scoring. All estimators see only the spectrum and matrix dimensions.

## Results from run 49472229168

All 20 jobs passed. Open the [two-page appendix](appendix/Paired_Exponent_Recovery.pdf), its [LaTeX source](appendix/Paired_Exponent_Recovery.tex) or the [full Actions artifact](https://github.com/CalculatedContent/rg_optimizers/actions/runs/49472229168/artifacts/16846164349). Compile the source with pdflatex from the appendix directory. The larger row-level tables and generated input spectra remain in Actions artifacts.

- Across 1,197 matched Shakespeare replacements, Slope MP reduced mean absolute error from 0.447 to 0.342, a 23.6% reduction. All five seeds improved. The original K/Q medians reproduce Table 4 in v9.
- On the 1,110 modified Shakespeare spectra where a cutoff-based MLE was available, Slope MP reduced the error from 0.351 to 0.329.
- For correlated Gaussian spectra with true exponents 1.8 and 2.2, the mean Slope MP gap was 0.428 with two low onsets and 0.035 with a high onset for B alone. A small fitted gap can coexist with distinct generating exponents.

The [matched errors](appendix/paired_errors.csv), [onset intervention](appendix/onset_intervention.csv), [gap summaries](appendix/gaps.csv) and [original medians](appendix/original_medians.csv) come directly from the run.

## Design

- **Correlated background.** Generate an (m − k) × n Gaussian matrix X with stationary row covariance E[XXᵀ]ᵢⱼ = 0.85^|i−j|. Combine its squared singular values with k independent Pareto values. This tests a non-MP residual. The exponent belongs to the added component of the empirical spectrum.
- **Trained background.** Read [the archived K and Q spectra](https://github.com/CalculatedContent/rg_optimizers/actions/runs/49372940140) at step 20,000. Match SGDM and AdamW by training seed 1340–1344, block 0–3 and K/Q. On each of 80 spectra, replace the largest k eigenvalues by Pareto draws beginning at the largest retained eigenvalue. The 1,200 modified spectra test recovery against a trained residual. The 80 unmodified spectra have no known exponent. Neither test retrains the network or infers which modes preserve accuracy.
- **Controlled changes to the onset.** Compare a single MP bulk with a two-scale bulk obtained by independently multiplying each bulk eigenvalue by 0.5 or 1.5 with equal probability. Use the same underlying draws and move the onset from 0.25 to 1.6 times the reference MP edge, (1 + √(m/n))². For the correlated Gaussian background the reference is the largest residual eigenvalue. This changes the relative scale and thus the amount of overlap. It does not identify a unique mechanism in trained matrices.
- **No planted tail.** Fit 128 Gaussian and 128 lognormal row-scaled Gaussian matrices. Report how often each method returns at least ten modes. Selection is distinct from statistical rejection of a null hypothesis.

For each background, draw λ = t exp(E/(α−1)), E ∼ Exp(1), so the density scales as λ^(−α) above t. The five exponents are 1.8, 2, 2.2, 3 and 4. The fractions k/m are 1/8, 1/4 and 1/2. Synthetic dimensions m = 128, 512 and Q = n/m = 1, 4 give 12 cells including tail fraction. Each cell has 16 simulation seeds, each producing independent A and B draws. Reuse the random variates across exponent and onset changes. Save the SHA-256 of the little-endian float64 spectrum with every row.

## Comparisons

1. WWFit uses the original WeightWatcher cutoff search. KS10 uses the repository reference with a minimum of ten modes.
2. Slope MP fits the observed spectrum jointly. CutoffMLE refits the ordinary Pareto likelihood at the larger of the estimated onset and fitted MP edge, only when at least ten values qualify. It uses the continuous threshold, not the next order statistic. This comparison changes both the objective and the data used above the cutoff.
3. The primary signed difference is B minus A, with A at the lower onset and B at the higher onset. Reverse, both-near and both-far contrasts reuse the same draws. In the trained panel A is SGDM and B is AdamW. Compare equal exponents (2,2) and (3,3) with unequal pairs (1.8,2.2), (2,3) and (3,4). Report absolute error in the difference alongside its signed mean.
4. All attempted fits remain in the archive. Estimates on failed or nonconverged fits are missing. The joint estimator can estimate an exponent with fewer than ten posterior modes. Inspect k and coverage. Gap summaries use each method's available pairs, with a separate common-four comparison. The cutoff comparison uses common successes for each pair of estimators.
5. Percentile intervals resample full seed groups 5,000 times. The recovery plot stratifies simulated seeds by shape and fraction. Difference tables pool simulation seed groups. Shakespeare resamples whole training seeds including every layer and replacement fraction. Only five seeds are available, so the intervals are descriptive.

## Reproduction

The workflow runs on pushes to the experiment branch that touch its Python files or workflow. It uses read-only permissions. The original input artifacts have finite retention. The run also saves the extracted spectra as `paired-input-spectra/weights.npz`. Point the commands below at an extracted copy. Use the pinned dependencies in [the workflow](../../.github/workflows/estimator-paired-gaps.yml) and the pinned WeightWatcher checkout.

```bash
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
E=experiments/estimator_paper_gaps
python "$E/test_experiment.py" -v
for m in 128 512; do
  for q in 1 4; do
    for f in 0.125 0.25 0.5; do
      python "$E/experiment.py" --m "$m" --Q "$q" --frac "$f" --out "inputs/sim-$m-$q-$f"
    done
  done
done
python "$E/experiment.py" --real weights.npz --out inputs/real
python "$E/report.py" inputs results
```

The report verifies 13,056 distinct spectra and 52,224 estimator records. The `paired-exponent-appendix` artifact contains the figures, captions, fits, paired differences, control counts and error tables. Each of the 17 individual job artifacts includes the spectra used for fitting and the software versions.
