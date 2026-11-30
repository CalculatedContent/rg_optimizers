# Observed movement of the maximum eigenvalue

Each comparison pairs one matrix with itself in the same run exactly 500 updates later. The relative change uses the earlier eigenvalue as its denominator. The summaries report the 25th percentile, median and 75th percentile across 18 matrices and five seeds per condition. The 90 values share five runs and therefore carry within-run dependence. The adjacent changes include the entire evolution of each matrix, whereas perturbing one eigenvalue holds the rest of the spectrum fixed.

Each 20k comparison uses the matrix-level values in the 19,500- and 20,000-step history of that seed's final checkpoint. Each 33k comparison uses two logged measurements (32,500 and 33,000) in the SGDM archive. The method reads the previously recorded values of lambda_max. It needs no further training or power-law fits.

| Optimizer | Updates | P25 (%) | Median (%) | P75 (%) | Between 0.1 and 1% | Above 1% |
|---|---|---:|---:|---:|---:|---:|
| SGDM | 19,500–20,000 | 0.072 | 0.173 | 0.353 | 58/90 | 1/90 |
| SGDM | 32,500–33,000 | 0.078 | 0.166 | 0.302 | 57/90 | 0/90 |
| AdamW | 19,500–20,000 | 0.051 | 0.132 | 0.197 | 57/90 | 0/90 |
| Modified AdamW | 19,500–20,000 | 0.078 | 0.183 | 0.352 | 61/90 | 1/90 |

All four medians lie between a 0.1% perturbation and a 1% perturbation. A 1% perturbation exceeds the observed absolute change in 358 of 360 comparisons.


## Reproduce the table

The included changes.csv contains both recorded maximum eigenvalues for every seed, matrix and interval. Run the following command from this directory with Python, NumPy and pandas installed.

```sh
python measure.py
```

The script recomputes the signed percentage as 100 × (later / earlier − 1), verifies the stored signed and absolute changes, and writes summary.csv. Use `--input` and `--output` to select other paths. The quantiles use linear interpolation. The 0.1–1% bin includes both endpoints. The final two columns in summary.csv report the smallest and largest of the five within-seed medians.

## Data provenance

For the 19.5k–20k pairs, each original checkpoint archive contains checkpoint_20000.pt. Within that checkpoint, the progress history records each matrix’s largest eigenvalue under `alpha.matrices[].fits[0].lambda_max` at both updates. These pinned directories contain the five seed archives for each optimizer. [SGDM checkpoints](https://github.com/CalculatedContent/rg_optimizers/tree/23ba932c01d63653985c28ef9df5ef3804ee4297/short_test_adamw_graft/experiments/2026-11-24_sgdm_replay/runs) · [AdamW checkpoints](https://github.com/CalculatedContent/rg_optimizers/tree/163980048ab7381e02b97a8620b25ddefa52b613/short_test_adamw_graft/experiments/2026-11-24_adamw_replay/runs) · [Modified AdamW checkpoints](https://github.com/CalculatedContent/rg_optimizers/tree/e0440e5a42dc6ba7f19d2d170f1a0d7551a16410/short_test_adamw_graft/experiments/2026-11-24_five_seeds/archives)

For the 32.5k–33k SGDM pairs, the original SGDM log records `fit_lambda_max` for each matrix at both steps. The join uses seed and matrix name. [SGDM per-matrix log](https://github.com/CalculatedContent/rg_optimizers/blob/c9c527a272440658eda89c83e15ac9747f9bbc24/short_test_adamw_graft/experiments/2026-11-28_sgdm_100k/analysis/per_matrix.csv)
