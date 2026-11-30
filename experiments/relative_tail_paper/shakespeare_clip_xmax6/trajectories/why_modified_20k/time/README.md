# Does strict-six mean α identify the best modified AdamW checkpoint?

The Shakespeare fits place mean α near two across several neighboring modified AdamW checkpoints. The 20k observation has the lowest mean test perplexity among the original five-seed measurements from 20k to 100k. By 21k, mean α lies closer to two while mean perplexity is slightly higher. Selecting checkpoints independently by validation loss on or before 20k also gives exponents near two, with lower mean test perplexity.

| Optimizer and checkpoint choice | Mean strict-six α ± SE | Test perplexity ± SE |
| --- | ---: | ---: |
| Modified AdamW, 2k | 1.6640 ± 0.0078 | 6.7532 ± 0.0545 |
| Modified AdamW, each seed's validation minimum by 20k | 1.9637 ± 0.0172 | 5.0919 ± 0.0149 |
| Modified AdamW, 20k | 1.9769 ± 0.0214 | 5.1113 ± 0.0158 |
| Modified AdamW, 20.5k | 1.9734 ± 0.0226 | 5.1363 ± 0.0135 |
| Modified AdamW, 21k | 1.9918 ± 0.0287 | 5.1155 ± 0.0144 |
| Modified AdamW, 40k | 2.0602 ± 0.0237 | 5.3309 ± 0.0120 |
| Modified AdamW, 60k | 2.2204 ± 0.0377 | 5.6644 ± 0.0147 |
| Modified AdamW, 80k | 2.3347 ± 0.0370 | 6.1156 ± 0.0247 |
| Modified AdamW, 100k | 2.3904 ± 0.0227 | 6.5200 ± 0.0287 |
| SGDM, test minimum at 33k | 1.6730 ± 0.0116 | 5.3996 ± 0.0301 |
| SGDM, 100k | 1.9830 ± 0.0370 | 5.8054 ± 0.0285 |

Each of five seeds contributes one value to each row. For the validation-selected row the five checkpoint steps, in seed order 1340 to 1344, are 20k, 16k, 19k, 17k and 15.5k. Each was a genuine stored weight state. These saved states improve held-out perplexity in four seeds and tie in one compared with fixed 20k. The paired mean difference is −0.0194 (95% Student-t interval −0.0380 to −0.0008). The corresponding α difference is −0.0131 (−0.0610 to +0.0347). The 21k-minus-20k paired differences are +0.0043 (−0.0056 to +0.0141) for test perplexity and +0.0149 (−0.0163 to +0.0462) for α. These pointwise intervals describe seed variation after checkpoint selection.

The original pre-20k experiment measured test loss at 2k, at the validation-selected endpoint for each seed, and at 20k. It recorded validation loss and raw matrix fits every 500 updates. Only seed 1342 retains a 19k state, and none of the five retains a 19.5k state. This coverage cannot locate the original five-run mean test minimum on the full earlier 500-update grid. The separate dense short-run replay has its own five-seed test minimum at 16k. Two of those five replayed runs differ numerically from their original early trajectories.

## Reproduction

The quick calculation uses the supplied per-layer measurements. Strict-six allows the fit procedure to remove up to six upper eigenvalues and select a new lower cutoff. Within each seed, each matrix gets weight `(k_retained / N) / (D + 0.02)`, where N counts the entire spectrum and k_retained counts the retained fitted tail. Each seed's test perplexity is the exponential of that seed's archived test cross-entropy. The script takes the arithmetic mean and one standard error across the five seeds. Partial checkpoints where only one seed exists do not become common five-seed rows.

```sh
python -m pip install numpy pandas scipy
python summarize.py --out checked
```

The spectrum-level reproduction runs the unadjusted and strict-six fitting routines again on all 432 complete matrix spectra (24 seed/checkpoints × 18 different matrices). Install the frozen packages with Python 3.12.14. The 0.51 MB `nearby_spectra.zip` allows this check to run offline.

```sh
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.14.1
python -m pip install -r requirements-full.txt
python refit_spectra.py --out refit
```

The supplied spectra use genuine model weights at 2k, at the five validation-selected endpoints, and at 20k. The 20.5k and 21k spectra come from exactly 500 and 1,000 original CPU training updates after restoring each seed's 20k weights, Adam moments and random-number states. All 432 untrimmed fits match their original archived k and N exactly. The largest absolute differences from the source records are 2.69 × 10⁻⁶ for α, 1.46 × 10⁻⁷ for D, and 3.41 × 10⁻⁸ for full-test cross-entropy. The later 40–100k rows and the SGDM rows reuse the previously archived full-spectrum results; those checkpoints belong to the wider experiment and are not in this small spectral download.

For a fresh training replay, run the command below with the same frozen environment. Each seed downloads one pinned original checkpoint bundle and the hashed study archive, unless supplied locally with `--checkpoint /path/to/checkpoints.zip --study-inputs /path/to/experiment_inputs.zip`. The script restores the archived graft's reference/native rate ratio of 400. It runs at most 1,000 updates and independently compares the resulting raw fits and losses with the original held-out measurements. Repeat with seeds 1340 through 1344 to regenerate the full nearby comparison.

```sh
python replay_seed.py --seed 1344 --work replay
```

The original source URLs, commits, corpus hash, and per-seed Git and SHA-256 hashes are in `sources.json`. The supplied fit code comes from the preceding upper-tail clipping study. [Original modified checkpoints](https://github.com/CalculatedContent/rg_optimizers/tree/e0440e5a42dc6ba7f19d2d170f1a0d7551a16410/short_test_adamw_graft/experiments/2026-11-24_five_seeds/archives) · [Original 100k measurements](https://github.com/CalculatedContent/rg_optimizers/tree/5703e5f10c2551ee6164fad7498c0162216ddc1d/short_test_adamw_graft/experiments/2026-11-30_adamw_long100k/results/runs/modified)
