# Rebuild the v9 MLP figure with the relative-tail weights

The digit and Fashion-MNIST sweeps contain 1,170 saved checkpoints. Each checkpoint supplies one fit for each of the three dense matrices. The new analysis retains every archived layer fit, small-head convention, test count and checkpoint-selection rule. It replaces the square root of the fitted tail count in the weight with the fraction of the layer's spectrum included in the fitted tail.

For a layer with fitted count k, full spectral count N (the input column M), and KS distance D, use w = (k/N)/(D + 0.02). Within each checkpoint, sum w times the fitted exponent and divide by the sum of the three weights. N equals 256, 256 and 10 for FC1, FC2 and FC3. A five-eigenvalue tail in the output layer therefore represents half of its spectrum. All subsequent uncertainty estimates use training seeds as the replicates. The code uses the original archived FC3 exponent and KS distance, including the archived finite-size procedure where applicable.

## Figure 15

The updated plate uses v9's size (7.9 by 6.05 inches), six panel positions, fonts, epoch colors, vertical reference at two, panel-specific accuracy ticks and triangular winner symbol. Its common horizontal axis extends to 1.55–3.07 to cover all 1,153 noncollapsed checkpoints with no out-of-range observations. Their exponents span 1.626163–3.015508. The excluded 17 digit checkpoints are the same collapsed corrected AdamW models identified in v9, each scoring 11.35% accuracy.

A colored dot marks one seed checkpoint. Open circles show the means at 273 combinations of sweep, optimizer, rate multiplier, batch size and completed epoch. Horizontal and vertical whiskers show one standard error (the sample standard deviation divided by the square root of the number of seeds) for the exponent and test accuracy, respectively. Each plotted mean has two to five seeds. The two Fashion schedules have separate means even when they share an epoch, batch and rate.

The green triangle marks the highest accuracy achieved by an individual checkpoint in each panel. The original tie break chooses the exponent closest to two at equal test accuracy. The new weights retain the same winning checkpoint in all six panels.

| Dataset | SGDM, accuracy and exponent | AdamW, accuracy and exponent | Corrected AdamW, accuracy and exponent |
|---|---|---|---|
| Digit MNIST | 98.58%, 2.212 | 98.58%, 2.534 | 98.67%, 2.275 |
| Fashion-MNIST | 90.20%, 1.951 | 90.35%, 2.382 | 90.26%, 2.137 |

Figure 16 plots individual layer slopes and ERG counts. Its six winning checkpoint identities are unchanged. Figures 17–18 also show individual Muon layers. Figure 16 uses the original vector plot and adopts the current optimizer name in its two panel headings. Figures 17 and 18 retain the original PDF pages. The script combines them with the newly generated Figure 15 in the correct order. The verifier checks both the extracted page text and the rendered pixels.

## Reproduce on a CPU

Run from this directory with Python, NumPy, pandas, Matplotlib and PyMuPDF. The compact tables include all fitted spectra needed to regenerate the revised model averages; this calculation needs no retraining or WeightWatcher installation.

```sh
python -m pip install numpy pandas matplotlib pymupdf
python reproduce.py
python verify.py
```

`data/layers.csv.gz` contains the 3,510 layer fits. `data/metrics.csv.gz` supplies the checkpoint-level test and validation metrics. `results/checkpoints.csv` gives the individual model means. `results/figure15_seed_means.csv` enumerates all plotted means and SEMs. `results/test_selected_checkpoints.csv` identifies every triangle. The other CSVs reproduce the MLP tables and provide the individual-layer coordinates for the unchanged ERG-gap plate.

For an independent check against the old analysis, provide the original optimizer checkpoint CSV and the v9 source ZIP to the verifier. It checks the SHA-256 of the source CSV, reproduces every original square-root-count mean, recomputes the relative-tail means independently, and compares the three archived plates pixel for pixel outside the two renamed headings.

```sh
python verify.py --original-rows /path/to/optimizer_checkpoints.csv --original-zip /path/to/RG-Paper-iPhone.zip
```

The original optimizer records have SHA-256 `c61b593342c0da5e0f60755eb60077230ff62bf5623489196859fdf4c2f7a25f`. Their upstream archive includes the Gram spectra, fit code, held-out predictions and training links. [Pinned original experiment and reconstruction inputs](https://github.com/CalculatedContent/rg_optimizers/tree/3c311af2a36cc11c324c3dd11a2c1931435c3178/experiments/adamw_modified/comparisons/rg_paper)
