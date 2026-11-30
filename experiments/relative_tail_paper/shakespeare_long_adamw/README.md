# Shakespeare AdamW continuations to 100,000 updates

Five native AdamW runs and five modified AdamW runs continue from their original 20,000-update weights. Both optimizers use the same five seed IDs (1340–1344). Each run measures the same 161 checkpoints at 500-update intervals from 20,000 through 100,000. The ten runs contribute 1,610 evaluations and 28,980 matrix fits.

## Mobile plots

Each one-page portrait PDF pairs test perplexity versus the relative-tail mean exponent with test perplexity versus training step for the same optimizer. The PNG links open each chart separately.

| Optimizer | One-page PDF | Perplexity vs. mean α | Perplexity vs. step |
| --- | --- | --- | --- |
| SGD with momentum | [PDF](mobile/Shakespeare_SGDM_perplexity.pdf?raw=true) | [PNG](mobile/Shakespeare_SGDM_perplexity_vs_alpha.png?raw=true) | [PNG](mobile/Shakespeare_SGDM_perplexity_vs_step.png?raw=true) |
| Native AdamW | [PDF](mobile/Shakespeare_Native_AdamW_perplexity.pdf?raw=true) | [PNG](mobile/Shakespeare_Native_AdamW_perplexity_vs_alpha.png?raw=true) | [PNG](mobile/Shakespeare_Native_AdamW_perplexity_vs_step.png?raw=true) |
| Modified AdamW | [PDF](mobile/Shakespeare_Modified_AdamW_perplexity.pdf?raw=true) | [PNG](mobile/Shakespeare_Modified_AdamW_perplexity_vs_alpha.png?raw=true) | [PNG](mobile/Shakespeare_Modified_AdamW_perplexity_vs_step.png?raw=true) |

To reproduce these files, run `python plot_mobile.py` from the `mobile/` directory. [Plotting script](mobile/plot_mobile.py)

## Rebuild the analysis

Run `python reproduce.py` in this directory, or run the parent directory's `reproduce.py` for the full paper. Both commands work on a CPU using the packages in [requirements.txt](../requirements.txt). The replay reads the thirty measurement files under `runs/` and the existing [SGDM seed table](../shakespeare/results/original_seeds.csv). It checks all input hashes and runs the training study's analysis script.

Each seed contributes one held-out perplexity, the exponential of its own mean test cross-entropy in nats per character. For each checkpoint, the script weights the 18 fitted matrix exponents by `(k/N)/(D + 0.02)` and computes one relative-tail mean per seed. The figures report the mean across five seeds. Bars show one standard error in both coordinates every 10,000 updates and at the lowest observed mean perplexity. Training order determines the point colors. The native and modified AdamW figures use the same axis scales.

The results directory contains a separate [native AdamW figure](results/native_test_vs_relative_alpha.pdf) and [modified AdamW figure](results/modified_test_vs_relative_alpha.pdf). The paper's [existing SGDM figure](../shakespeare/figures/shakespeare_sgdm_relative_test.pdf) follows the same update grid. The existing 20,000-update pilot plots and raw measurements remain accessible in the [original Shakespeare study](../shakespeare/).

## Read the checkpoint comparisons

The prespecified primary comparison subtracts native AdamW test perplexity from modified AdamW test perplexity within each matched seed at 100,000 updates. A positive difference means the modified optimizer assigns a lower geometric mean probability to the observed characters. The secondary comparison selects the checkpoint with the lowest validation cross-entropy separately for each run across its full history, including the saved parent validation minimum. The hindsight comparison searches the test values over the common 20,000–100,000 window. Ties select the earliest measured update.

The [selection summary](results/selection_summary.csv) reports mean, seed count, SEM and pointwise 95% Student-t intervals. The [paired table](results/paired_modified_minus_native_summary.csv) summarizes each contrast using the five seed-matched differences. The [mean-curve table](results/common_window_mean_curve_minima.csv) records each cohort's best observed checkpoint when scores are first averaged across seeds. Each selection rule answers a different question.

### Observed results

| Optimizer | Update at lowest mean test perplexity, 20k–100k | Mean α there | Test perplexity there | Test perplexity at 100k |
| --- | ---: | ---: | ---: | ---: |
| AdamW | 20,000 | 2.557 ± 0.102 | 5.052 ± 0.011 | 6.038 ± 0.042 |
| Modified AdamW | 20,000 | 2.520 ± 0.105 | 5.111 ± 0.016 | 6.520 ± 0.029 |
| SGD with momentum | 33,000 | 1.967 ± 0.036 | 5.400 ± 0.030 | 5.805 ± 0.029 |

Uncertainties in the table give one standard error across seeds. At 100,000 updates the paired difference in test perplexity, modified minus native, is +0.482 (95% interval +0.298 to +0.667). At the validation-selected checkpoints the difference is +0.050 (-0.016 to +0.115).

## Training records

Each run folder in this replay carries the original per-checkpoint measurements, per-matrix fits, and the validation-selected parent record. [Source hashes and pinned upstream links](sources.json) identify the experiment and its full 100,000-update model states.

- [Frozen training code](https://github.com/CalculatedContent/rg_optimizers/tree/5703e5f10c2551ee6164fad7498c0162216ddc1d/short_test_adamw_graft/experiments/2026-11-30_adamw_long100k)
- [Complete training records and model checkpoints](https://github.com/CalculatedContent/rg_optimizers/tree/5703e5f10c2551ee6164fad7498c0162216ddc1d/short_test_adamw_graft/experiments/2026-11-30_adamw_long100k/results/runs)
