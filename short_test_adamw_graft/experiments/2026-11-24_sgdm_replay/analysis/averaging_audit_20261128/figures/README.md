# SGDM held-out cross-entropy versus average alpha

`sgdm_heldout_cross_entropy_vs_alpha.png` is the display figure; the matching PDF retains vector elements. Both are 8.0 × 6.15 inches (PNG: 1,760 × 1,353 pixels at 220 dpi).

## What is plotted

The main panel contains all 40 measurements from 500 through 20,000 updates at the recorded 500-update cadence. The inset retains initialization, for all 41 recorded points. Color gives training order, and thin line segments join consecutive observations. No result beyond 20,000 updates is present or extrapolated.

The vertical axis is full held-out **validation** cross-entropy in nats per character, evaluated on 55,769 targets per seed. Lower values are better. This is the validation split, not the final test split and not sampled training loss.

The horizontal axis preserves the original confidence-tail-weighted arithmetic estimator. Each seed's model average uses ordinary fitted alpha with weights `sqrt(num_pl_spikes)/(D+0.02)` across all 18 unique matrices, with the tied token/output embedding counted once and no extra matrix-size weight. It does not use WeightWatcher's `alpha_weighted` field. The five seed model averages then receive equal weight.

Error bars are marginal, pointwise 95% Student-t confidence intervals across seeds 1340–1344: `mean ± t(0.975, 4) × sample_SD / sqrt(5)`. Horizontal and vertical intervals quantify seed uncertainty separately. They are not layer dispersion, a joint confidence region, or simultaneous trajectory bounds. The small inset omits error bars for readability; all intervals are retained in the source CSV.

## Data and provenance

- `sgdm_heldout_cross_entropy_vs_alpha_summary.csv`: all 41 points, means, sample SD, and confidence intervals for alpha, validation cross-entropy, and validation character perplexity.
- `sgdm_heldout_cross_entropy_vs_alpha_seed_points.csv`: all 205 seed-by-step records used to calculate the summaries.
- `sgdm_heldout_cross_entropy_vs_alpha_caption.json`: complete caption, estimator definition, endpoints, source links, and hashes.
- `plot_generation_output.json`: figure generation record.

Primary sources are the five archived SGDM replay JSON files in `CalculatedContent/rg_optimizers` at immutable commit `23ba932c01d63653985c28ef9df5ef3804ee4297`, experiment `short_test_adamw_graft/experiments/2026-11-24_sgdm_replay`. The plotting script verifies each file's Git blob hash before reading it and verifies all 41 steps, all 18 unique matrices, successful fit status, and `perplexity = exp(cross_entropy)` per seed.

## Reproduce without training

From this audit's root directory, with Python, NumPy, SciPy, and Matplotlib installed:

```bash
python fetch_inputs.py --output downloaded_inputs
python make_diagnostic_figures.py
```

The plotting script automatically reads `downloaded_inputs/data/raw/sgdm/runs` when present. It otherwise downloads only the five immutable raw SGDM JSON results itself. To use an existing copy explicitly:

```bash
python make_diagnostic_figures.py --raw-root /path/to/data/raw/sgdm/runs
```

To choose another output directory:

```bash
python make_diagnostic_figures.py --raw-root downloaded_inputs/data/raw/sgdm/runs --output-dir figures_reproduced
```

The script does not train, modify source results, or change a Git repository. Figure generation was checked with NumPy 2.3.5, SciPy 1.17.0, and Matplotlib 3.10.8.

## Selected values

All ± values below are 95% Student-t CI half-widths across five seeds.

| Updates | Original mean alpha | Validation CE (nats/character) |
|---:|---:|---:|
| 2,000 | 2.204359 ± 0.073953 | 2.020598 ± 0.010720 |
| 8,000 | 1.974114 ± 0.046436 | 1.661309 ± 0.014216 |
| 20,000 | 2.213622 ± 0.086760 | 1.528038 ± 0.010754 |

The held-out cross-entropy continues falling after 8,000 updates while this model average alpha rises. The figure shows that observed trajectory; it does not establish causality or forecast longer training.
