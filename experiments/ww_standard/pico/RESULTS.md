# Pico · α and Paloma perplexity

[Full measurements and tables](https://huggingface.co/datasets/charlesmartin14/weightwatcher-pretraining-ladders/tree/31923031b690e4b6b02aecd2822b88e7b611f2ca/ww_standard/pico/52419126881/collection/attempt-1) · [Collection run](https://github.com/CalculatedContent/rg_optimizers/actions/runs/52419126881)

Each coefficient is a within-size Spearman ρ over the last quarter of training. Positive ρ means lower α tends to coincide with lower perplexity. Each size contributes one coefficient to the median.

| Size | Snapshots with rows | Primary post-init steps | Late steps |
|---|---:|---:|---:|
| Tiny | 128/128 | 126/126 | 32/32 |
| Small | 127/127 | 125/125 | 32/32 |
| Medium | 127/127 | 125/125 | 32/32 |

Published Paloma scores are reused. Step zero and alternate 50k saves are excluded from trends. A dash means fewer than five valid points or a constant series. Each cell gives ρ and the number of paired steps. Fit counts cover the three sizes.

## Slope-MP

The first three columns use the shifted harmonic mean weighted by k/N. Common uses the same matrices across all returned late steps and both estimators. Gram uses the arithmetic mean weighted by Gram effective rank.

| Role | Tiny | Small | Medium | Median | Positive | Valid fits | Common median | Gram median |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| K | +0.710 (32) | +0.728 (32) | +0.908 (32) | +0.728 | 3/3 | 1152/1152 | +0.728 | +0.386 |
| Q | +0.602 (32) | +0.834 (32) | +0.827 (32) | +0.827 | 3/3 | 1152/1152 | +0.827 | +0.182 |
| model | +0.514 (32) | +0.754 (32) | +0.738 (32) | +0.738 | 3/3 | 7201/8256 | +0.744 | -0.674 |
| gate | +0.617 (32) | +0.864 (32) | -0.664 (32) | +0.617 | 2/3 | 978/1152 | +0.713 | +0.538 |
| V | -0.477 (32) | -0.130 (32) | -0.410 (32) | -0.410 | 0/3 | 805/1152 | -0.130 | -0.190 |
| down | +0.059 (32) | -0.019 (32) | -0.268 (32) | -0.019 | 1/3 | 1035/1152 | -0.019 | -0.063 |
| O | +0.700 (32) | +0.750 (32) | +0.424 (32) | +0.700 | 3/3 | 1152/1152 | +0.700 | +0.651 |
| up | -0.132 (32) | +0.200 (32) | -0.551 (32) | -0.132 | 1/3 | 831/1152 | -0.133 | -0.503 |
| embedding | — (0) | — (0) | — (0) | — | 0/0 | 0/96 | — | — |
| head | -0.986 (32) | -0.982 (32) | -0.999 (32) | -0.986 | 0/3 | 96/96 | -0.986 | -0.986 |

## MLE

The first three columns use the shifted harmonic mean weighted by k/N. Common uses the same matrices across all returned late steps and both estimators. Gram uses the arithmetic mean weighted by Gram effective rank.

| Role | Tiny | Small | Medium | Median | Positive | Valid fits | Common median | Gram median |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| K | +0.354 (32) | +0.199 (32) | +0.613 (32) | +0.354 | 3/3 | 1152/1152 | +0.354 | -0.245 |
| Q | -0.191 (32) | +0.294 (32) | +0.685 (32) | +0.294 | 2/3 | 1152/1152 | +0.294 | +0.500 |
| model | +0.449 (32) | -0.038 (32) | +0.403 (32) | +0.403 | 2/3 | 8256/8256 | +0.368 | +0.415 |
| gate | +0.290 (32) | -0.371 (32) | +0.528 (32) | +0.290 | 2/3 | 1152/1152 | +0.376 | +0.092 |
| V | +0.648 (32) | -0.415 (32) | -0.335 (32) | -0.335 | 1/3 | 1152/1152 | -0.362 | +0.241 |
| down | +0.753 (32) | -0.172 (32) | -0.580 (32) | -0.172 | 1/3 | 1152/1152 | -0.172 | -0.134 |
| O | +0.011 (32) | -0.335 (32) | +0.588 (32) | +0.011 | 2/3 | 1152/1152 | +0.011 | +0.587 |
| up | +0.117 (32) | -0.773 (32) | -0.124 (32) | -0.124 | 1/3 | 1152/1152 | -0.590 | -0.457 |
| embedding | +0.380 (32) | +0.295 (32) | +0.769 (32) | +0.380 | 3/3 | 96/96 | — | +0.380 |
| head | -0.962 (32) | -0.865 (32) | -0.999 (32) | -0.962 | 0/3 | 96/96 | -0.962 | -0.962 |

The archive includes full post-initialization and final-sixth windows, per-checkpoint means and fit coverage. Correlations describe training trajectories. Shared trends with training time can produce high correlations.

**Complete inventory** · 65,704 of 65,704 matrix–estimator records, 0 call-error rows and 4819 total non-success rows.
