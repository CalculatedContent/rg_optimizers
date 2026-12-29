# Paired robustness calculations

This extension retains the direct overlapping Marchenko–Pastur (MP) mixture and
the sample covariance baseline. It leaves all earlier experiments intact.
Each cell compares MLE/KS (at least 10 tail modes), WWFit, Slope MP, and
Silverstein on the same spectra. It uses the existing PR 200 comparison code.

The direct mixture draws 25% of the eigenvalues from a Pareto distribution
starting at one quarter of the MP upper edge. The covariance experiment draws
each population eigenvalue from a unit atom or, with probability 0.25, a Pareto
distribution starting at 2. The observed eigenvalues come from the Gram matrix
of a row-scaled Gaussian matrix. Train and test draws are independent.
Within each split, all four cases share the underlying random numbers.

- **Baseline** uses the original sharp Pareto onset.
- **Distorted bulk** multiplies each bulk value by 0.5 or 1.5 with equal probability.
- **Smooth crossover** uses density proportional to
  `x^(-alpha) / (1 + (onset/x)^8)` for positive x.
- **Truncated tail** conditions the original Pareto draw on x ≤ 10 times onset.

Run from the repository root with the same pinned WeightWatcher installation as
the Silverstein workflow.

```sh
R=experiments/estimator_paper_followup/robustness
python -m unittest discover -s "$R" -p test_robustness.py -v
python "$R/run_robustness.py" --m 64 --Q 1 --out results/robustness-64-1
```

The six cells cross m = 64, 256, 1024 with Q = n/m = 1, 4 and use generating
exponents 1.8, 2.0, 2.5. They use respectively 20, 20 and 10 replicates per
shape, exponent, generator and case. This yields 2,400 train/test pairs and
9,600 estimator attempts. Each job writes the following files.

- `fits.jsonl` retains individual fits, failure statuses and both ERG gaps.
- `inputs.npz` saves paired spectra keyed by matrix ID and split, direct labels,
  population masks, population values and training projector diagonals.
- `summary.csv` reports attempts, valid fits, errors, means and metric counts.
- `paired.csv` reports changes relative to the same method on the unperturbed
  baseline and relative to MLE/KS on the same input. Changes are current minus
  reference on mutually valid replicates. SE is the sample SD of paired
  changes divided by the square root of the paired count.
- `summary.md` displays descriptive held-out CDF errors.

Use held-out CDF KS and log-survival RMSE for cross-model comparisons.
A generator-parameter deviation measures sensitivity. It need not equal an
estimation error when comparing population and empirical spectral targets.
Truncated tails have no asymptotic power-law exponent. The native target fields
are deliberately empty in this case. The direct experiment assesses component
classification, while the covariance experiment assesses overlap with the
planted population subspace. No objective includes a preferred alpha or ERG gap.
