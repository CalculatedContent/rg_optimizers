# Why Silverstein jumped from 1.962 to 6.500

[Muon-L1-K.pdf](Muon-L1-K.pdf) · [All 32 solutions](out/solutions.csv) · [Accepted steps](out/paths.csv) · [Shared-grid scores](out/comparison.csv) · [Plots](plots) · [GitHub Actions replay](https://github.com/CalculatedContent/rg_optimizers/actions/runs/50158520961)

**The same matrix and the same Slope-MP initialization rule produced both results.** The experiment uses the final Shakespeare Muon control, training seed 1340, step 547250, block 1 key, 128 × 128. The [source spectrum](../results/Muon-control.jsonl) has SHA-256 `c5ed3eed0e3ed96b2bde28f273c30ff5ed47bee518fe86928908ec8472ac5ee3` over ascending little-endian float64 eigenvalues. [atlas_rows.csv](atlas_rows.csv) contains the original records from [the matrix atlas](../results/report/measurements.csv). No new training was involved.

![All starts and both winners](plots/01-summary.png)

## How it happened

[WeightWatcher 0.9.3](https://github.com/CalculatedContent/WeightWatcher/blob/16d3856c55c8c35bfc62ef6f1a6ea1343b9ff519/weightwatcher/WW_silverstein.py) starts the Silverstein population model from Slope-MP's sample fit. It clips the population onset / scale ratio to at least one and searches eight unique starts for this matrix. The exponent is free between 1.08 and 6.5. Both runs chose start 3, which adds 0.5 to the Slope-MP exponent. The other seven starts ended below 1.41.

| Quantity | A, original | B, replay |
|---|---:|---:|
| Slope-MP α | 1.152765187 | 1.152809402 |
| Winning initial α | 1.652765187 | 1.652809402 |
| Silverstein α | 1.962157 | 6.500000 |
| Fitted population tail mass | 4.67% | 95.20% |
| Implied count out of 128 | 6 | 122 |
| Objective evaluations | 7 | 37 |
| Robust CDF cost on fitting grid | 0.13084 | 0.03551 |
| Full KS on scoring grid | 0.02885 | 0.02403 |
| Conditional KS for top 13 | 0.18705 | 0.19012 |
| Conditional KS for top 14 | 0.16381 | 0.15498 |

The third trial step was rejected in A and accepted in B. The relative cost improvement in A fell just below the default stopping tolerance of 0.0005. Tightening that tolerance to 10⁻⁸ alone took the same start to 6.5. Replacing A's Slope-MP vector with B's sent the result to the bound on either CPU setting. Swapping in the other direction brought both back to about 1.962. These are deterministic numerical perturbations of one trained matrix.

The initial log onset ratio is 10⁻⁶ after the solver moves inside its bound. A relative difference of 0.003 then uses a step of 3 × 10⁻⁹. Against a 3 × 10⁻⁶ reference step, the log onset derivative vector changed by 16.65% in A and 8.40% in B. Increasing the forward solver's bisections from 34 to 52 reduced both differences below 0.004%. Raising the step floor or increasing the bisections independently took A to the upper bound. The [precision plots](plots/11-precision.png) show persistent sensitivity at intermediate starting values. These controls leave the package unchanged.

## Which fit works better?

The solver minimizes a soft-L1 loss on the full CDF using a point mass and 40 Pareto quantiles. It ranks valid fits by conditional KS on a refined CDF with 130 stratified Pareto nodes, using fitting cost to break ties. It scores the 13 eigenvalues strictly above 20.22197687, a span of 0.196 decades. A and B came from different searches. Each run ranked only its own candidates.

* **Upper tail.** The [window comparison](plots/06-tail-ks.png) favors A by 0.0031 in conditional KS at 13 exceedances and B by 0.0088 at 14. These differences do not establish a stable preference.
* **Entire spectrum.** B wins against A. A covariance model with just two point masses and no Pareto tail fits even better in sample. Its full KS is 0.01723 and its conditional KS at 13 is 0.14361. The fitted scale ratio reaches its limit of 20. Treat this as a competing explanation. No independent sample was available for validation.
* **Interpretation.** In B the steep component absorbs nearly the entire bulk. In the [fixed-exponent experiment](plots/07-fixed-alpha.png), cost falls further beyond 6.5 as this component approaches a second point mass. The [square controls](plots/08-square-null.png) show that 606 of 10,000 white Gaussian matrices have at least as large a mean-normalized maximum, while only one has as large a full-spectrum MP discrepancy. A pure Pareto slope diagnostic and a fitted sample distribution answer different questions. See [population and sample comparisons](plots/12-population.png).

**Treat the exponent and implied rank as unstable.** Neither solution identifies an empirical ECS. A direct truncation and perplexity test would be needed to establish a usable rank.

## Reproduce

The [workflow](../../../.github/workflows/muon-l1k.yml) and [first run](https://github.com/CalculatedContent/rg_optimizers/actions/runs/50157302220) reproduce the original fits. The [expanded run](https://github.com/CalculatedContent/rg_optimizers/actions/runs/50158520961) adds 88 precision trials and independent checks. Its log confirms all four crossed winners and the precision controls. The files here come from the local replay with the same pinned code. A and B denote settings that reproduce the stored values. They cannot uniquely identify the historical runners.

Run these commands from this directory in a Python 3.12 environment. To inspect the saved run and regenerate the PDF, only these steps are needed.

```bash
python -m pip install numpy==2.3.5 pandas==2.2.3 matplotlib==3.10.8
python verify.py
python render.py
```

To recompute the numerical experiment, use a fresh copy on Linux x86-64 with SkylakeX-compatible AVX-512 and OpenBLAS. This overwrites the files in out/. Setting A uses the Haswell OpenBLAS kernel with NumPy AVX-512 dispatch disabled. Setting B uses SkylakeX and native NumPy dispatch. Each process uses one BLAS thread. Other hardware and library builds may change the results. The report text describes the frozen experiment. Check fresh data against the saved data before using its captions for a new run.

```bash
python -m pip install scipy==1.17.0 threadpoolctl
git clone --filter=blob:none --no-checkout https://github.com/CalculatedContent/WeightWatcher.git source
git -C source checkout 16d3856c55c8c35bfc62ef6f1a6ea1343b9ff519 -- weightwatcher
mkdir -p ww
cp source/weightwatcher/{WW_fit_backends,WW_sharp_mp,WW_silverstein}.py ww/
bash run.sh
```

## Files

* [AA](out/AA.json), [BB](out/BB.json), [AB](out/AB.json) and [BA](out/BA.json) record every call, including finite differences, fitting grids and stopping conditions. The first letter is the CPU setting and the second the Slope-MP input. JSON winners use zero-based indices. Tables and figures count from 1. Each raw solver vector contains α, fraction, log scale relative to the sample median, and log onset ratio.
* [spectrum.csv](out/spectrum.csv), [curves.npz](out/curves.npz) and [parameters.json](out/parameters.json) provide the eigenvalues, fitted sample CDFs and reference parameters. Keys such as AA3 use the scoring grid. The suffix _fit identifies the fitting grid.
* [sweep_A.csv](out/sweep_A.csv), [sweep_B.csv](out/sweep_B.csv) and [sweep_sweep.csv](out/sweep_sweep.csv) hold tolerance, step, bound and grid checks, 41 interpolations and eight coordinate combinations. In [precision_A.csv](out/precision_A.csv) and [precision_B.csv](out/precision_B.csv), deriv_0 through deriv_5 give relative Euclidean differences in the log onset derivative at steps from 3 × 10⁻⁹ to 3 × 10⁻⁴ by factors of 10, relative to 3 × 10⁻⁶. They are computed only at the end points.
* [profile.csv](out/profile.csv) has two nuisance-parameter fits at each of 30 fixed exponents. These finite searches give upper bounds on minimum cost. [windows.csv](out/windows.csv) varies the threshold without refitting. [controls.csv](out/controls.csv) contains 10,000 matched Gaussian controls generated with seed 93017.

## Follow-up code patch

WeightWatcher [PR #410](https://github.com/CalculatedContent/WeightWatcher/pull/410) now reports an unresolved free exponent if the selected fit reaches a bound, keeping the existing selection rule. [PR #412](https://github.com/CalculatedContent/WeightWatcher/pull/412) increases float64 bisections from 34 to 52. No population-model or Slope-MP initialization change is needed. The [exact replay](precision_patch_multiprocessor.txt) gives an unresolved exponent under both reproducing numerical settings, with each archived starting vector and with initialization recomputed. The [spot check](precision_patch_comparison.json) compares master commit c39842e9 with patch 13301de9 on 11 archived matrices. The ten other successful fits change by less than 1e-8 in alpha and retain the same inferred count; the final Muon L1 K is unresolved. This targeted regression check covers 11 spectra. The NumPy 2.3.5 / SciPy 1.17.0 and one-thread OpenBLAS settings match the audit above.
