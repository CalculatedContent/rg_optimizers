# SGDM validation accuracy through 20,000 updates

From this directory run `python reproduce.py` with Matplotlib, NumPy, pandas and SciPy. The script reads the compact archived inputs in `data/`, recalculates both layer means, and writes the per-seed table, seed-averaged checkpoints and vector figure. No training or network access is required.

The original figure follows full **validation** accuracy at initialization and every 500 updates through 20,000 on Tiny Shakespeare. This reproduction keeps the same checkpoints, split, five seeds (1340–1344) and uncertainty calculation. Within a seed and checkpoint, it weights each of the 18 distinct matrices by `(k/N)/(D + 0.02)`, with k the fitted count, N the complete spectrum count and D the KS distance. The previous figure used `sqrt(k)/(D + 0.02)`. The script verifies that the previous rule reproduces every archived model exponent. The current paper uses the relative rule for every point. Neither model weights nor predictive scores change when the exponent is recomputed.

The main panel shows all 40 trained measurements. The inset shows all 41 means, including the initial, untrained model. Intervals are independent horizontal and vertical 95% Student-t intervals across five seeds (sample SD divided by sqrt(5), multiplied by 2.776445). Lines join checkpoints in training order. The early validation trajectory alone cannot identify the minimum of late test perplexity.

| Updates | Original square-root mean α | Relative-fraction mean α | Validation accuracy (%) |
|---:|---:|---:|---:|
| 0 | 6.255 | 5.609 | 2.784 |
| 500 | 3.003 | 2.706 | 29.092 |
| 2,000 | 2.204 | 2.091 | 40.620 |
| 8,000 | 1.974 | 1.822 | 50.276 |
| 10,000 | 2.016 | 1.805 | 51.469 |
| 20,000 | 2.214 | 1.863 | 54.206 |

## Source measurements

Both input subsets come from the SGDM [100k analysis](https://github.com/CalculatedContent/rg_optimizers/tree/c9c527a272440658eda89c83e15ac9747f9bbc24/short_test_adamw_graft/experiments/2026-11-28_sgdm_100k/analysis). Filter to updates 0–20,000 inclusive. The files below were verified against the archive.

- `per_matrix.csv` SHA-256 `7d479cf83684becd10499a638cb9252e0fca6fe7ada1a1c0274ac996ade09a99`. Take the original matrix name, ordinary fit exponent, fitted count, number of eigenvalues, and fitted KS distance.
- `per_seed.csv` SHA-256 `56bbe438c5046e31cd16a6b6c0f790b3ab4bf841f840ba1a0627ba1c5ab80557`. Take the validation-set accuracy in percent and the original model exponent.

The [original early figure and script](https://github.com/CalculatedContent/rg_optimizers/tree/5703e5f10c2551ee6164fad7498c0162216ddc1d/short_test_adamw_graft/experiments/2026-11-24_sgdm_replay/analysis/stepwise_accuracy_alpha_20261128) document the square-root rule and original validation scores.
