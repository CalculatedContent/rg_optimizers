# Lowest observed perplexity over the full Tiny Shakespeare runs

The three figures plot the lowest measured training, validation and test perplexities against the confidence-weighted k/M mean layer alpha at the selected checkpoint. Each optimizer has the same five seeds, 1340–1344. For each optimizer, seed and split, the minimum uses every full-split checkpoint measurement available in that run. The step can differ across seeds and splits. The open symbols are the 40 individual seed minima, and filled symbols are the eight optimizer means. The bars are pointwise 95% Student t intervals across the five seed minima on each axis.

## Best perplexity by split

| Optimizer | Training PPL | Validation PPL | Test PPL |
|---|---:|---:|---:|
| Kron-PSGD+H | 3.289 ± 0.263 | 4.284 ± 0.013 | 4.843 ± 0.029 |
| MuonH | 3.508 ± 0.191 | 4.360 ± 0.029 | 4.931 ± 0.044 |
| HTMuon | 3.104 ± 0.014 | 4.288 ± 0.031 | 4.966 ± 0.076 |
| AdamH | 3.760 ± 0.022 | 4.402 ± 0.027 | 5.008 ± 0.066 |
| AdamW | 2.960 ± 0.019 | 4.321 ± 0.022 | 5.027 ± 0.028 |
| Lion+ | 3.744 ± 0.029 | 4.439 ± 0.040 | 5.047 ± 0.055 |
| Modified AdamW | 2.790 ± 0.025 | 4.354 ± 0.016 | 5.091 ± 0.043 |
| SGDM | 2.808 ± 0.029 | 4.461 ± 0.015 | 5.367 ± 0.052 |

## Selection and coverage

Test minima use test scores to select checkpoints. They describe the lowest values observed during these runs. The separately selected validation minima use validation scores. Seed-level rows retain the actual training steps, horizons and counts of eligible full-split evaluations. The shared-step sensitivity CSV also reports the lowest five-seed mean at a single checkpoint for each optimizer and split.

The spectral average uses all 18 distinct matrices. Each weight is (k/M)/(D + 0.02), where k is the fitted tail count, M is the number of eigenvalues, and D is the fitted Kolmogorov–Smirnov distance. M equals N in the earlier k/N notation that used N for the spectrum size. The tied embedding and output matrix contribute once.

Full training, validation and test perplexity use 1,003,853, 55,769 and 55,769 next-character targets, respectively. Sampled training perplexities from the 15,360-target training window are excluded. Each checkpoint’s full training perplexity was either already recorded or was recomputed using archived model weights and the original full-split evaluator. Coverage varies by optimizer and split. Training data for SGDM, AdamW and modified AdamW are comparatively sparse, particularly between preserved milestones. The minima reflect the available full-split measurements.

Lion+, HTMuon and AdamH run to 20,000 steps. AdamW and modified AdamW run to 100,000, SGDM to 200,000, and the longest archived Kron-PSGD+H and MuonH trajectories reach 122,500 and 119,500, respectively. All five Kron-PSGD+H seeds reach 28,000 and all five MuonH seeds reach 26,500. Longer individual runs have more opportunities to reach a minimum.

## Closest to average alpha = 2

The per-seed closest-alpha rule minimizes the absolute distance between mean layer alpha and 2 over every spectral checkpoint, then reads all split perplexities at that exact step. Missing scores remain blank. The additional from-20,000 rule repeats the selection using only steps at or after 20,000 for runs that extended past that step. Ties use the earliest recorded checkpoint.

| Optimizer | Training PPL | Validation PPL | Test PPL |
|---|---:|---:|---:|
| AdamH | 3.968 ± 0.107 | 4.574 ± 0.090 | 5.156 ± 0.123 |
| Kron-PSGD+H | 4.246 ± 1.024 | 5.149 ± 0.476 | 5.660 ± 0.416 |
| SGDM | Unavailable | 5.304 ± 1.326 | 6.045 ± 1.003 |
| Lion+ | 7.097 ± 0.041 | 7.523 ± 0.040 | 7.682 ± 0.050 |
| HTMuon | 7.364 ± 0.159 | 7.839 ± 0.138 | 8.060 ± 0.170 |
| MuonH | 7.916 ± 3.118 | 8.338 ± 2.792 | 8.579 ± 2.593 |
| AdamW | Unavailable | 4.776 ± 0.171 | Unavailable |
| Modified AdamW | Unavailable | 5.665 ± 2.306 | Unavailable |

## Reproduction and sources

Run `python select_checkpoints.py` and then `python plot_best.py` from this directory in a Python environment with NumPy, pandas, SciPy and Matplotlib. The first script reads the neighboring all_horizons_dec04/Shakespeare-per-seed.csv by default. Use --base-data to supply another local copy. Shakespeare-additional-measurements.csv records recovered historical measurements. The selected-checkpoints CSV gives each seed and selection. The best-and-near-two CSV gives all optimizer summaries, and the common-step-sensitivity CSV gives the fixed-step alternatives.

- [Original per-seed archive and spectral estimator](https://github.com/CalculatedContent/rg_optimizers/tree/026d8af5cc115dc44c31667fe2cc834b3c9567fa/short_test_adamw_graft/experiments/2026-12-04_lion_htmuon/all_horizons_dec04)
- [Archived AdamW and modified AdamW 100k models](https://github.com/CalculatedContent/rg_optimizers/tree/5703e5f10c2551ee6164fad7498c0162216ddc1d/short_test_adamw_graft/experiments/2026-11-30_adamw_long100k/results/runs) and [40k, 60k and 80k intermediate models](https://github.com/CalculatedContent/rg_optimizers/actions/runs/46328387002)
- [SGDM to 100k](https://github.com/CalculatedContent/rg_optimizers/tree/c9c527a272440658eda89c83e15ac9747f9bbc24/short_test_adamw_graft/experiments/2026-11-28_sgdm_100k) and [200k models](https://github.com/CalculatedContent/rg_optimizers/tree/7ee959a4f6e160c1a2fc8d1325f468d73e59aad3/short_test_adamw_graft/experiments/2026-12-04_sgdm_extension/results/to_200000)
- [Kron-PSGD+H and MuonH long-run metrics](https://github.com/CalculatedContent/rg_optimizers/tree/55d44672258a6f98cca13331f50f855438991611/short_test_adamw_graft/experiments/2026-12-04_scale_100k/long_results)

The merged archive contains 1,712 full-training, 5,580 validation and 5,134 test readings. Recovered model rows by optimizer: AdamW: 22, Modified AdamW: 20, SGDM: 50.
