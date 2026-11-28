# Shakespeare SGDM: averaging and late-training audit

Date: 2026-11-28. This retrospective audit uses existing measurements only. It
performs no optimizer updates, spectral refits, checkpoint selection, or changes
to the original cohorts. The candidate averaging formulas are sensitivity
analyses specified for this audit after the original trajectories were known;
they are not independently confirmed replacements for the original estimator.

## Main findings

**SGDM continues to improve its held-out predictions while the original model
average moves above 2.** From 8,000 to 20,000 updates, validation cross-entropy
falls from 1.661309 to 1.528038 nats per character. Validation character perplexity
falls from 5.266474 to 4.609264, and top-1 next-character accuracy rises from
50.275960% to 54.205742%. The original confidence-tail-weighted alpha rises from
1.974114 to 2.213622. These quantities answer different questions; a smaller
prediction loss does not mathematically require a scalar average of heterogeneous
layer fits to move monotonically toward 2.

**Changing fitted-tail support is an important source of the alpha movement.**
Several matrices switch from fitting approximately 80–100 eigenvalues at 8,000
updates to approximately 13–15 at 20,000. The first block's attention output has
alpha above 6 in all five endpoint seeds, fitted on only 7–15 eigenvalues over
0.097–0.236 decades. Seed 1340 switches from alpha 13.137 to 3.827 to 13.694 at
17,500, 18,000, and 18,500 updates as its selected tail changes from 7 to 30 to 7
eigenvalues. Its maximum eigenvalue changes only from 4.607 to 4.579 to 4.566.
The fits therefore do not consistently measure the same spectral region. This
is evidence of a measurement vulnerability, not proof that every spectral change
is an artifact; intermediate raw eigenvalues were not retained.

**The existing confidence weights dampen the drift.** The exact symmetric
decomposition of the mean 8k-to-20k change is +0.239508 = +0.305391 from changing
fitted alpha values minus 0.065883 from changing normalized weights. This is an
arithmetic attribution, not a causal decomposition. The two embeddings contribute
only +0.000702 to the change in weighted departure from 2. No single-matrix
deletion eliminates the positive late change.

**A single mean hides substantial layer variation.** About 68% of the original
confidence weight lies on alpha values below 2 at both horizons. The positive
weighted departures above 2 nevertheless grow from +0.243 to +0.512. The mean
weighted within-model layer SD grows from 0.834 to 1.291. This layer dispersion
is distinct from the confidence intervals across the five independent seeds.

## Measured performance and original alpha

All values are means across seeds 1340–1344, followed by 95% Student-t confidence
half-widths, with df=4. Each seed receives equal weight. Intervals describe
seed-to-seed uncertainty conditional on this dataset and protocol; they do not
cover distribution shift, model misspecification, or fitting-window uncertainty.

| Measurement | 2,000 updates | 8,000 updates | 20,000 updates |
|---|---:|---:|---:|
| Validation CE, nats/character | 2.020598 ± 0.010720 | 1.661309 ± 0.014216 | 1.528038 ± 0.010754 |
| Validation character perplexity | 7.543061 ± 0.080721 | 5.266474 ± 0.074852 | 4.609264 ± 0.049570 |
| Validation accuracy, % | 40.619699 ± 0.442419 | 50.275960 ± 0.369447 | 54.205742 ± 0.242258 |
| Original confidence-tail alpha | 2.204359 ± 0.073953 | 1.974114 ± 0.046436 | 2.213622 ± 0.086760 |

Perplexity is exp(CE) for each seed's evaluation. The table reports the mean of
the five per-seed perplexities, not exp(mean CE); those operations differ.

## Averaging sensitivity

The original estimator uses ordinary fitted alpha, normalized weights
sqrt(num_pl_spikes)/(D+0.02), all 18 unique matrices, the tied embedding once,
and no matrix-size weighting. It is not WeightWatcher's alpha_weighted.

| Summary | SGDM at 8,000 | SGDM at 20,000 |
|---|---:|---:|
| Original confidence arithmetic | 1.974 ± 0.046 | 2.214 ± 0.087 |
| Confidence geometric | 1.866 ± 0.055 | 1.986 ± 0.075 |
| Confidence 10% trimmed | 1.778 ± 0.069 | 1.946 ± 0.101 |
| Confidence median | 1.706 ± 0.132 | 1.668 ± 0.251 |
| Tail-count arithmetic | 1.849 ± 0.059 | 1.909 ± 0.071 |

The geometric and trimmed summaries reduce the influence of the large fitted
alphas, but both still rise in all five seeds after 8,000 updates. Their proximity
to 2 at the endpoint is not a sufficient reason to adopt them. As a useful
counterexample, the harmonic-excess diagnostic gives native AdamW 1.970 ± 0.136
and SGDM 1.669 ± 0.058 at 20,000. Different summaries estimate different
functionals. A mixture of layer power laws does not generally have a single
power-law slope equal to their arithmetic, geometric, or harmonic mean.

The original weight is a fit-quality heuristic, not an inverse-variance weight
for alpha. The recorded conditional Pareto uncertainty satisfies
sigma=(alpha-1)/sqrt(n_tail), whereas D measures CDF discrepancy. Blindly weighting
by 1/sigma² would introduce other problems: heterogeneous true alphas would receive
alpha-dependent weights, and the simple sigma omits adaptive-cutoff uncertainty,
eigenvalue dependence, and model mismatch. See the exact implementation audit.

**Recommendation:** retain the declared primary average, show a robust sensitivity
summary, and report layer families, tail coverage, and cutoff stability. A future
primary estimator should follow an explicitly defined theoretical or statistical
target and a fitting protocol fixed before new confirmation results are examined.
No layer should be removed solely because it moves the average away from 2.

## What a possible 200,000-update extension should measure

For prediction, the main measurement should remain held-out cross-entropy in
nats per character, with character perplexity as its interpretable transform.
Top-1 next-character accuracy is supplementary: it does not measure the
probability assigned to the observed character when the top-ranked choice stays
the same. Cross-entropy and perplexity rank individual checkpoints identically
on the same evaluation; they are not independent evidence.

For a long run, track training and validation CE, their difference, validation
accuracy, the original alpha average and layer-level fit diagnostics. A falling
training loss with persistently rising validation loss indicates worsening
generalization despite better fit to training data. A moving alpha with stable
validation loss is spectral movement without demonstrated predictive collapse.
Use the held-out test set at fixed reporting horizons and for the
validation-selected checkpoint, rather than optimizing decisions against test
results. Existing test results have already been examined, so this same test set
would not become a new independent confirmation set simply by extending training.

Keep the data split, tokenizer, context handling, evaluation targets, and loss
normalization unchanged. A different context-window evaluation can change
perplexity without changing model weights. For theory testing, add tail support,
fit-cutoff stability, and layer/family trajectories rather than assuming that
performance metrics alone identify an RG regime.

The original SGDM schedule reaches LR 0.01 at 17,000 updates. Continuing its
trajectory unchanged would keep that rate after 20,000. Stretching the cosine
schedule to 170,000 would create a different experiment and would raise the rate
on a resumed 20,000-step model. The frozen runner also enforces the original
20,000-update design, so a future continuation needs separately identified
extension logic and preserved optimizer/RNG state. This audit did not launch an
extension. Predictions beyond 20,000 are unknown, and no plot extrapolates them.

## Figures and detailed evidence

- `figures/`: recorded trajectories and diagnostic plots, with PNG/PDF exports,
  numerical inputs, and plotting source.
- `decomposition/README.md`: exact paired decomposition, influential matrices,
  family changes, weight concentration, and leave-one-out diagnostics.
- `alternatives/README.md`: all 11 averaging methods across all three cohorts,
  their definitions, and uncertainty across seeds.
- `fit_audit/FIT_AUDIT.md`: exact WeightWatcher 0.7.7 implementation, tail counts,
  ranges, cutoff switching, and limitations of a pooled Pareto interpretation.
- `inputs/`: small immutable provenance manifests; raw results already live in
  the original GitHub experiment directories and are not duplicated here.

## Sources and reproducibility

Repository: https://github.com/CalculatedContent/rg_optimizers

| Cohort | Immutable commit | Workflow run |
|---|---|---|
| SGDM replay | `23ba932c01d63653985c28ef9df5ef3804ee4297` | [45386899611](https://github.com/CalculatedContent/rg_optimizers/actions/runs/45386899611) |
| Native AdamW replay | `163980048ab7381e02b97a8620b25ddefa52b613` | [45393623223](https://github.com/CalculatedContent/rg_optimizers/actions/runs/45393623223) |
| Modified AdamW | `e0440e5a42dc6ba7f19d2d170f1a0d7551a16410` | [45375423863](https://github.com/CalculatedContent/rg_optimizers/actions/runs/45375423863) |

These are the three GitHub cohorts, not the excluded historical/local runs.
The audit checks 15 completed records, 615 model/checkpoint observations, and
11,070 fitted matrices. The SGDM-specific audit covers 3,690 matrix observations.

From this audit directory, run:

```sh
python -m pip install numpy scipy matplotlib
python fetch_inputs.py --output downloaded_inputs
python alternatives/compare_averages.py --source downloaded_inputs
python decomposition/decompose_sgdm_average.py --source downloaded_inputs/data/raw/sgdm/runs
python fit_audit/audit_tail_fits.py --source-root downloaded_inputs
```

Each input is downloaded from an immutable commit and checked against both its
Git blob hash and SHA-256. No notebook, training environment, checkpoint weights,
or GPU is needed for this audit. Plotting instructions are in `figures/`.

External method references:

1. Clauset, Shalizi, and Newman (2009), *Power-Law Distributions in Empirical
   Data*, SIAM Review 51, 661–703. DOI: 10.1137/070710111.
   https://aaronclauset.github.io/courses/3352/readings/Clauset_Shalizi_Newman_09_PowerlawDistributionsInEmpiricalData.pdf
2. WeightWatcher 0.7.7 package, inspected directly for the fitting defaults.
   https://pypi.org/project/weightwatcher/0.7.7/
3. Hugging Face, *Perplexity of fixed-length models*, for the definition and the
   effect of evaluation context windows.
   https://huggingface.co/docs/transformers/en/perplexity

The manuscript and original experiment records remain unchanged. The archive
excludes third-party wheel inspection caches and already archived checkpoints.
