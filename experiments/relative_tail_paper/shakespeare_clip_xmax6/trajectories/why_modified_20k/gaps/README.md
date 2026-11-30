# Upper spectral gaps in the Shakespeare runs

At 20k updates, modified AdamW did not exhibit a generally larger gap at the ranks that its clipping rule selected. The comparison fixes the 36 selected matrix–seed pairs and the exact removal rank in each. Only 10 of their 36 boundary ratios exceeded the corresponding SGDM ratio at 20k, 11 of 36 at SGDM's 33k minimum, and 18 of 36 compared with native AdamW at 20k. The matched 20k comparison holds training step fixed. The 33k comparison measures the same SGDM matrices later in training.

## Matched clipping boundaries

Let descending positive eigenvalues be λ₁, λ₂, … . A boundary at removal count r splits λᵣ from λᵣ₊₁. The raw boundary ratio is Gᵣ = λᵣ / λᵣ₊₁. The local contrast divides r log(Gᵣ) by the median of j log(Gⱼ) for j = r+1, …, r+4. This rank factor removes the leading spacing trend under an ideal Pareto tail. A local contrast of two means a rank-adjusted log spacing twice the within-matrix reference. It is a descriptive size, not a detection threshold.

| Spectrum measured at modified AdamW's selected ranks | Mean within-seed median boundary ratio | Mean within-seed median local contrast | Boundary ratio ≥2 | Local contrast >2 |
|---|---:|---:|---:|---:|
| Modified AdamW, 20k | 1.092 | 0.909 | 0/36 | 2/36 |
| SGDM, 20k | 1.166 | 1.251 | 3/36 | 7/36 |
| SGDM, 33k | 1.154 | 1.240 | 3/36 | 3/36 |
| Native AdamW, 20k | 1.087 | 1.101 | 2/36 | 4/36 |

The upper panel of paired_spectral_shapes.png computes a within-pair log ratio first, then takes its median within each seed and exponentiates. All five modified-to-SGDM median ratios fall below one at both checkpoint comparisons. For a different question, each optimizer can supply its own chosen boundary. At 20k, 4/39 SGDM choices have Gᵣ≥2, versus 0/36 modified and 0/52 native choices.

## Concentration and matrix families

A top-six concentration is the sum of six largest eigenvalues divided by the trace. The figure's lower panel uses all 18 matrices in each seed. The mean of five within-seed median paired differences (modified minus SGDM) is −7.6, −6.8, −6.4, −6.0 and −5.5 percentage points at the five shared checkpoints. Each seed gives a negative difference at each checkpoint. The corresponding median differences from native AdamW move from +1.2 points at 20k to −2.2 at 100k.

The matrix family matters. At 20k, mean within-seed median λ₁/λ₂ for MLP expansion is 2.62 modified, 2.33 SGDM and 2.82 native. In MLP projection these values are 1.15, 1.36 and 1.10. The largest individual λ₁/λ₂ at 20k is 8.24 in SGDM's block 4 attention output (seed 1342) and 3.51 in modified AdamW's block 2 MLP expansion (same seed). The fitting rule left both spectra untrimmed. Another modified seed (1340) in the same expansion has a ratio of 3.42 at rank 1 but only 1.045 at its accepted rank 4.

## Pareto spacing reference

For the raw fitted tail of k eigenvalues, normalize zⱼ = j log(Gⱼ) by the sum of all k−1 spacings. Under independent continuous Pareto observations and a fixed lower cutoff, these normalized spacings have a uniform Dirichlet law. For the largest share h among q ranks in a prespecified scan, inclusion–exclusion yields the upper reference probability from the sum of (−1)^(i+1) binom(q,i) max(1−ih,0)^(k−2), i=1,…,q. All scans use the actual number of available spacings. Eigenvalues may depend on one another, and the raw fitting routine selected the lower cutoff. The probabilities quantify departures from this idealized reference. They do not give an empirically calibrated error rate for these matrices.

Against a 0.05 rank-one reference, 13/90 modified, 7/90 SGDM and 16/90 native matrix fits flag at 20k. Twelve of the 13 modified flags come from MLP expansion matrices. Scanning the largest rank-adjusted spacing in the first six ranks flags 0/1,800 measured fits. Scanning only candidate clipping ranks 2–6 flags two later SGDM fits at 90k and 100k. The distinct scans have different null thresholds and answer different questions. Repeated layers or checkpoints are observations within runs. The five seeds provide the independent experimental units for each optimizer.

## Reproduce

Download layer_fits.csv and spectra.zip together from the pinned [archived experiment](https://github.com/CalculatedContent/rg_optimizers/tree/b96d39e277370743ed542049ff1f0e29522230ad/experiments/relative_tail_paper/shakespeare_clip_xmax6/trajectories). From this directory run:

```sh
python -m pip install numpy pandas matplotlib
python measure_shapes.py --source /path/to/trajectories --output .
python plot_shape_comparison.py --directory .
```

matrix_shapes.csv gives per-matrix, per-checkpoint, per-seed gap ratios, local contrasts, trace concentration, fit decisions and Pareto reference values. seed_shapes.csv summarizes each seed separately. modified20k_boundary_pairs.csv matches all 36 selected cases to the same matrix, seed and rank in each comparator. matched_shape_differences.csv gives all 18 matrix-specific concentration and rank-one differences at every shared checkpoint. The source contains 1,800 full spectra from 100 model states. SGDM has ten checkpoints (including the validated 33k replay) and each AdamW arm has five. Every state contributes all 18 distinct matrices, with the tied token/output weight counted once.
