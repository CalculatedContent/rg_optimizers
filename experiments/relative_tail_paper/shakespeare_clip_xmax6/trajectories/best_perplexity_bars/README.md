# Raw and clipped Shakespeare layer fits at minimum test perplexity

Each figure compares the same 18 matrices before and after finger clipping at one checkpoint. We selected the step with the lowest five-seed mean test perplexity between 20,000 and 100,000 updates. The five seeds share that step. The original [checkpoint data and spectra](../README.md) supply the fits. The diagrams number transformer blocks from 1 to 4. The stored parameter names number the same blocks from 0 to 3.

| Optimizer | Updates | Test perplexity (mean ± SEM) | Changed fits out of 90 | Changed fits with higher D |
|---|---:|---:|---:|---:|
| [SGD with momentum](shakespeare_sgdm_layer_bars.png) | 33,000 | 5.400 ± 0.030 | 42 | 42 |
| [AdamW](shakespeare_native_layer_bars.png) | 20,000 | 5.052 ± 0.011 | 52 | 51 |
| [Modified AdamW](shakespeare_modified_layer_bars.png) | 20,000 | 5.111 ± 0.016 | 36 | 36 |

The [three-page PDF](shakespeare_layer_bars.pdf) shows each optimizer separately. Bars show the mean across five seeds for an individual matrix. Whiskers show one standard error of that mean. The [numerical table](layer_summary.csv) also gives the mean and standard error of each within-seed difference (clipped minus raw). The 33k SGDM spectra come from the validated checkpoint replay documented in the parent study.

The strict-six procedure tests every matrix and can remove up to six upper eigenvalues. A fit counts as changed when the routine removes at least one eigenvalue. Each optimizer contributes 18 matrices across five seeds, or 90 fit pairs. The weights and test predictions stay fixed throughout this analysis.

The Kolmogorov–Smirnov distance D measures the largest gap between the empirical and fitted cumulative distributions on the selected tail. A smaller value means closer agreement on that tail. Clipping can change both ends of the fitted tail and the number of observations it contains. Each D therefore describes the fit on its own support.

## Reproduce the plots

Run these commands in this folder. The inputs are the [matrix fits](../layer_fits.csv) and [checkpoint summary](../summary.csv) from the parent study.

```sh
python -m pip install -r ../requirements.txt
python summarize_layers.py --source .. --output layer_summary.csv
python plot_layer_bars.py --input ../layer_fits.csv --output .
```
