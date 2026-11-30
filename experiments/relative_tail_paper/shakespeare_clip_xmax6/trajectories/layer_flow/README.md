# Shakespeare layer exponents over training

Follow the same weight matrix and seed from initialization to 100,000 updates. Each panel shows the raw WeightWatcher exponent of one matrix, sampled every 500 updates. Each color follows a separate seed, and the dashed line marks α = 2. Corresponding panels use the same vertical scale across optimizers. The linked token embedding and output weight contribute one matrix.

[Six-page PDF with six matrices per page](shakespeare_layer_flows.pdf) · [SGDM overview](shakespeare_sgdm_layer_flows.png) · [Modified AdamW overview](shakespeare_modified_layer_flows.png)

## How much do the curves vary?

Between 20k and 100k, modified AdamW had greater average spread across seeds and more large jumps in absolute α. That pattern depends on the layer and on how a jump is measured. We compared 18 matrices, five seeds and 160 consecutive 500-update intervals per optimizer.

| Metric, 20k–100k | SGDM | Modified AdamW |
|---|---:|---:|
| Average across-seed standard deviation of α | 0.491 | 0.631 |
| Mean absolute change in α per interval | 0.110 | 0.166 |
| Intervals with an absolute change in α of at least 2 | 122 / 14,400 | 297 / 14,400 |
| Intervals with a factor-of-1.5 or greater change in α | 273 / 14,400 | 276 / 14,400 |

The across-seed standard deviation uses the five raw fits of the same matrix at the same checkpoint. We average those standard deviations across steps and matrices with equal weight. Modified AdamW had a higher standard deviation in 12 of the 18 matrices. For the positional embedding the across-seed standard deviation averaged 1.452 under modified AdamW and 0.017 under SGDM. For the first block's attention output the ordering reversed, at 1.554 and 3.116, respectively.

A within-run change compares successive raw fits for the same matrix and seed. The relative jump count divides the larger of two adjacent exponents by the smaller. The alternative definitions distinguish fluctuations in the fitted exponent from persistent differences between training seeds. Repeated checkpoints in one training run are dependent. The trajectories alone cannot identify the contribution of optimization dynamics versus changes in the fitted spectral tail.

## Reproduce

Run these commands from this directory in the published checkout with Python 3.12. The scripts use the [original per-layer history](../single_run/raw_layer_history.csv.gz) and the [numerical environment from the parent study](../requirements.txt).

```sh
python -m pip install -r ../requirements.txt
python plot_layer_flow.py --input ../single_run/raw_layer_history.csv.gz --output .
python measure_layer_flow.py --source ../single_run/raw_layer_history.csv.gz --output .
```

The [optimizer summary](layer_flow_summary.csv), [matrix summary](per_layer_flow.csv), [seed summary](seed_flow_summary.csv) and [matrix-by-seed summary](per_layer_seed_flow.csv) include separate early, late and full training windows. Blocks in figure labels start at 1. Parameter names in the tables start at 0.
