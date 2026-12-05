# Tiny Shakespeare optimizer results

This snapshot contains 5,580 distinct optimizer, seed and checkpoint records. Eight optimizers share the same character-level GPT, data split and initial seeds (1340–1344). The common experiment ran from initialization through 20,000 updates at 500-update intervals. Archived continuations extend SGDM to 200,000, AdamW and modified AdamW to 100,000, and individual Kron-PSGD+H and MuonH runs past 100,000.

## Common comparison at 20,000 steps

All entries report the arithmetic mean and pointwise 95% Student t interval across five seeds.

| Optimizer | Average α | Training PPL | Validation PPL | Test PPL |
|---|---:|---:|---:|---:|
| Kron-PSGD+H | 3.811 ± 0.573 | 3.477 ± 0.011 | 4.300 ± 0.018 | 4.864 ± 0.030 |
| MuonH | 4.559 ± 0.587 | 3.656 ± 0.040 | 4.382 ± 0.042 | 4.955 ± 0.052 |
| AdamH | 2.166 ± 0.184 | 3.761 ± 0.023 | 4.405 ± 0.027 | 5.016 ± 0.065 |
| AdamW | 2.557 ± 0.283 | 3.509 ± 0.012 | 4.342 ± 0.034 | 5.052 ± 0.031 |
| Lion+ | 1.926 ± 0.048 | 3.744 ± 0.029 | 4.445 ± 0.045 | 5.062 ± 0.058 |
| Modified AdamW | 2.520 ± 0.292 | 3.476 ± 0.012 | 4.375 ± 0.022 | 5.111 ± 0.044 |
| HTMuon | 4.991 ± 0.456 | 3.104 ± 0.014 | 4.402 ± 0.037 | 5.159 ± 0.074 |
| SGDM | 1.863 ± 0.047 | 3.912 ± 0.050 | 4.609 ± 0.050 | 5.442 ± 0.053 |

## Checkpoints selected on validation

Each seed contributes the checkpoint with its lowest full-validation perplexity in the common 0–20,000-step window. The table reports held-out test perplexity at those checkpoints. Training horizons and evaluation schedules match across arms.

| Optimizer | Selected steps, range | Average α | Validation PPL | Test PPL |
|---|---:|---:|---:|---:|
| Kron-PSGD+H | 16,500–20,000 | 3.825 ± 0.511 | 4.284 ± 0.013 | 4.868 ± 0.033 |
| MuonH | 17,500–20,000 | 4.505 ± 0.640 | 4.366 ± 0.028 | 4.952 ± 0.056 |
| HTMuon | 13,000–15,000 | 4.757 ± 0.450 | 4.288 ± 0.031 | 4.997 ± 0.087 |
| AdamH | 18,500–20,000 | 2.200 ± 0.194 | 4.402 ± 0.027 | 5.013 ± 0.074 |
| AdamW | 16,500–19,500 | 2.488 ± 0.364 | 4.323 ± 0.023 | 5.028 ± 0.028 |
| Lion+ | 18,000–20,000 | 1.927 ± 0.046 | 4.439 ± 0.040 | 5.053 ± 0.062 |
| Modified AdamW | 15,500–20,000 | 2.507 ± 0.294 | 4.354 ± 0.016 | 5.092 ± 0.041 |
| SGDM | 19,000–20,000 | 1.865 ± 0.047 | 4.608 ± 0.050 | 5.444 ± 0.052 |

## Five-seed continuations

The last common checkpoint requires five measured test perplexities at the same update. Individual seeds can continue farther. The lowest observed test mean is descriptive and uses all available five-seed test checkpoints for that arm.

| Optimizer | Last common step | α at last | Test PPL at last | Lowest observed mean test PPL | Step of lowest | α at lowest |
|---|---:|---:|---:|---:|---:|---:|
| SGDM | 200,000 | 2.563 ± 0.058 | 7.547 ± 0.291 | 5.400 ± 0.084 | 33,000 | 1.967 ± 0.100 |
| AdamW | 100,000 | 2.883 ± 0.133 | 6.038 ± 0.118 | 5.052 ± 0.031 | 20,000 | 2.557 ± 0.283 |
| Modified AdamW | 100,000 | 2.943 ± 0.144 | 6.520 ± 0.080 | 5.111 ± 0.044 | 20,000 | 2.520 ± 0.292 |
| Kron-PSGD+H | 28,000 | 3.528 ± 0.189 | 4.916 ± 0.025 | 4.860 ± 0.042 | 16,000 | 3.932 ± 0.421 |
| MuonH | 26,500 | 4.442 ± 0.482 | 4.984 ± 0.041 | 4.948 ± 0.023 | 18,000 | 4.348 ± 0.474 |

At step 122,500, Kron-PSGD+H seed 1340 reached α = 3.356 and test perplexity 5.629. MuonH seed 1340 reached α = 4.972 and test perplexity 5.351 at step 119,500. These two numbers describe individual runs. The CPU controller was active when this snapshot was assembled. The Google TPU experiment branches published launch code and port checks. CPU checkpoints supply the measurements here.

## Files and method

The PDF includes a common endpoint scatterplot, test/validation/training trajectories, later five-seed and single-seed panels, the other individual continuation trajectories, and sampled training perplexity. The three standalone PNGs show the common test endpoint, the 5,000–20,000-step test trajectories, and the longer test histories. The panels mark initialization on full-horizon pages, use distinct scales where labeled and connect adjacent measured steps.

Shakespeare-per-seed.csv contains every available split observation. The alpha column is the weighted arithmetic mean across all 18 distinct weight matrices. The tied embedding/output matrix enters once. For each matrix, the weight is (k / N) / (D + 0.02), with k the number of fitted tail eigenvalues, N the number of matrix eigenvalues, and D the Kolmogorov–Smirnov fit distance. Each seed gets its own spectral average before averaging seeds.

Full training perplexity evaluates 1,003,853 targets. Validation and test perplexities each evaluate a separate set of 55,769 next-character targets. The sampled_train column records a 15,360-target training sample where available. Empty values indicate an unavailable evaluation. For SGDM, AdamW and modified AdamW, all five early full-training and test evaluations exist together at 2,000 and 20,000 steps. Additional early measurements cover subsets. All eight validation trajectories have the full five seeds at every checkpoint through 20,000 steps.

Shakespeare-checkpoint-means.csv gives each split and step its own seed count, mean α, mean perplexity and 95% interval half-widths. A point uses the intersection of observed α and perplexity for that split. A single seed yields an empty interval. Run python plot_results.py from an environment with NumPy, pandas, SciPy and matplotlib to reproduce the figures.

## Sources

- [Common eight-optimizer dataset, initial evaluations and original experiment links](https://github.com/CalculatedContent/rg_optimizers/tree/456cb3529921bf49b2e2bda7d36fcbbfce083b3c/short_test_adamw_graft/experiments/2026-12-04_lion_htmuon/all_optimizer_comparison)
- [Lion+ and HTMuon paired checkpoint choices](https://github.com/CalculatedContent/rg_optimizers/blob/20a1a1fc97341fae42e53408ddd2ea0bf10c5bba/short_test_adamw_graft/experiments/2026-12-04_lion_htmuon/analysis/paired_ppl_summary.csv)
- [SGDM through 100,000](https://github.com/CalculatedContent/rg_optimizers/tree/c9c527a272440658eda89c83e15ac9747f9bbc24/short_test_adamw_graft/experiments/2026-11-28_sgdm_100k) and [SGDM from 100,000 through 200,000](https://github.com/CalculatedContent/rg_optimizers/tree/7ee959a4f6e160c1a2fc8d1325f468d73e59aad3/short_test_adamw_graft/experiments/2026-12-04_sgdm_extension/results/to_200000). The latter stores per-matrix data. Its simple tail-weighted summary differs from the confidence-weighted mean used here. Recomputing from all 18 fits reproduces the boundary at 100,000 steps.
- [AdamW and modified AdamW through 100,000](https://github.com/CalculatedContent/rg_optimizers/tree/c723ca4bca90edf40ba93828fa87a3a3470f2d7c/experiments/relative_tail_paper/shakespeare_long_adamw/runs)
- [Kron-PSGD+H and MuonH continuation artifacts](https://github.com/CalculatedContent/rg_optimizers/actions/runs/47445266146) and [pinned seed 1340 checkpoint histories](https://github.com/CalculatedContent/rg_optimizers/tree/55d44672258a6f98cca13331f50f855438991611/short_test_adamw_graft/experiments/2026-12-04_scale_100k/long_results)
