# Digit MNIST and Fashion-MNIST

Replay Figures 15–16 and the MLP tables with Python, NumPy, pandas and Matplotlib. The replay reads two small input tables, uses the CPU, and needs no network or model training.

```sh
python reproduce.py
```

## Inputs

- `data/layers.csv.gz` stores all 3,510 previously fitted spectra, including the 10-mode output layer. The six checkpoint keys are cohort, seed, batch, rate multiplier, optimizer and epoch. The layer key adds FC1, FC2 or FC3. The fields give the fitted exponent, spectral size M, fitted tail count, ERG count, KS distance and percentage of correctly classified test images. The model has 256, 256 and 10 measured spectral modes in FC1, FC2 and FC3.
- `data/metrics.csv.gz` records test and validation cross-entropy (nats per image) and validation accuracy (percent) for the same checkpoints. All 1,170 models test on 10,000 images. Each held-out loss or accuracy uses its recorded split and seed.

The paper's original input has SHA-256 `c61b593342c0da5e0f60755eb60077230ff62bf5623489196859fdf4c2f7a25f`. Its validation table has SHA-256 `84ec4ae63176b3d16dc6f3690046e8c7ced9ba91df6a5df94382d2ba6d6b8efb`. The upstream bundle also supplies the Gram eigenvalues, fit audit, confidence analyses, selection code and training links. Its original model weights use the square-root count. The new replay computes every model mean from the saved layer measurements. [Pinned manuscript inputs and spectrum-level replay](https://github.com/CalculatedContent/rg_optimizers/tree/3c311af2a36cc11c324c3dd11a2c1931435c3178/experiments/adamw_modified/comparisons/rg_paper)

| Cohort | Checkpoints by epoch | Principal sources for losses |
|---|---|---|
| Digit MNIST | 135 each at 30, 60, 90 and 120 | `results/trajectories.csv` in the [digit sweep](https://github.com/CalculatedContent/rg_optimizers/tree/46f8c4e50380a1c87e7f23280d6e14ff70cacefd/experiments/adamw_modified/2026-11-13_mnist_mlp_experiment01) |
| Fashion original | 87, 85, 85, 84 at 30, 60, 90, 120 | The train/validation/test split summaries in the saved `runs/.../history.json` records of the [original sweep](https://github.com/CalculatedContent/rg_optimizers/tree/46f8c4e50380a1c87e7f23280d6e14ff70cacefd/experiments/adamw_modified/2026-11-15_fashion_mnist_mlp_experiment02) and [recovery job](https://github.com/CalculatedContent/rg_optimizers/actions/runs/43706454292). |
| Fashion continuation | 120, 120, 49 at 20, 60, 120 | Endpoint and trajectory tables in the [20-epoch parent](https://github.com/CalculatedContent/rg_optimizers/tree/46f8c4e50380a1c87e7f23280d6e14ff70cacefd/experiments/adamw_modified/2026-11-15_fashion_mnist_mlp_experiment02_clean), [60-epoch continuation](https://github.com/CalculatedContent/rg_optimizers/tree/46f8c4e50380a1c87e7f23280d6e14ff70cacefd/experiments/adamw_modified/2026-11-16_fashion_mnist_mlp_experiment02_extension_retry01), and [120-epoch continuation](https://github.com/CalculatedContent/rg_optimizers/tree/46f8c4e50380a1c87e7f23280d6e14ff70cacefd/experiments/adamw_modified/2026-11-16_fashion_mnist_mlp_experiment02_epoch120_noaug). |

## Calculation and figure keys

Each checkpoint uses every fitted layer. Compute `weight = (k_pl/M)/(D+0.02)`, normalize the three weights so they sum to one, then add the three weighted exponents. The output head can receive appreciable weight because its tail contains a large fraction of its ten modes. Across-seed means give every seed equal weight. The input columns describe observed fits. Neither the fit nor the weight uses accuracy or loss.

Within each panel, a pale filled dot is one seed checkpoint. An open circle gives the arithmetic mean across seeds for the same sweep, batch, rate, epoch, optimizer and (in Figure 16) layer. The horizontal and vertical bars each give one standard error, the sample SD divided by the square root of the seed count. The plotted settings have 2–5 independent seeds. Overlapping bars remain visible as separate rows in the CSVs. Color denotes completed epoch, including training before a restart. A triangle marks the highest individual test accuracy within the dataset and optimizer, pooling the two Fashion schedules only for selection. Exact ties take the weighted mean closest to 2.

- Figure 15 uses all 1,153 noncollapsed observations and keeps the full observed range (1.626–3.016). Exactly 17 digit checkpoints from modified AdamW at batch 128 and rate multiplier 2 scored 1,135/10,000. This display omits those observations. Three other observations from the same setting scored above that collapse value and remain visible.
- Figure 16 plots all 1,170 FC1 and all 1,170 FC2 observations, including collapsed runs. Each horizontal coordinate uses its own layer's fitted slope. Each vertical coordinate is its ERG count minus fitted tail count. Its model-based highlights use Figure 15's rule.
- The epoch-120 central table pairs the same five digit seeds, three original Fashion seeds and two continuation seeds under every optimizer at batch 256 and rate multiplier 1. The stable-pair table tests all 40 matched digit pairs outside the unstable batch-128, double-rate setting. The sign table uses all 536 hidden-layer observations at epoch 120.

## Rebuilt files and checks

`results/checkpoints.csv` gives the model mean and prediction metrics at every saved checkpoint. `layer_contributions.csv` supplies each layer's normalized share and contribution, and `all_settings.csv` reports all checkpoint-setting means. Every SE column has a matching observation count. The two figure tables exactly enumerate the means and error bars. The central tables, paired digit table, endpoint sign counts and test- and validation-selected tables reproduce the manuscript's numerical comparisons. `figures/` contains the published plates as vector PDFs and PNGs.

At epoch 120, native and modified AdamW give central mean exponents of 2.215 and 2.275 on digits, 2.283 and 2.362 on the original Fashion sweep, and 2.057 and 2.355 on the Fashion continuation. Native and modified AdamW give central digit output-layer weight shares of 26.4% and 24.6%. Among 40 stable digit pairs, 27 increase the model mean, 14 move closer to two, and 10 both move closer and gain accuracy. All three optimizers and every sweep use the same weighting rule.
