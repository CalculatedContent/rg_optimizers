# SGDM Shakespeare: complete recorded accuracy and alpha trajectories

This directory corrects the previous two-checkpoint accuracy figure by showing
the complete recorded trajectory at 500-update intervals. It preserves the
original accuracy split: **validation**, not training-set accuracy.

## Coverage

- Five seeds: 1340–1344.
- 41 measurements per seed: initialization and every 500 updates through 20,000.
- 205 seed-level observations; 41 equal-seed means.
- Every mean model alpha combines all 18 unique matrices using ordinary fitted
  alpha and weights `sqrt(num_pl_spikes)/(D+0.02)`. The tied embedding counts once;
  no matrix-size factor or WeightWatcher `alpha_weighted` is used.
- Each error bar and confidence band uses the sample SD and a 95% Student-t
  interval with four degrees of freedom across the five seeds.

The accuracy plot displays all 40 trained measurements in its main view and all
41 observations, including initialization, in its inset. Points are joined in
training order; their color identifies the update count. These are recorded
observations, not interpolated or smoothed estimates. Connecting lines are visual
guides. Horizontal and vertical intervals are separate marginal intervals, not
a joint confidence region.

The epoch plot includes all 41 points. Equivalent epochs are
`updates * 768 / 1003853`: 12 windows of 64 targets per update divided by the
1,003,853 next-character targets in the training split. Random sampling with
replacement means this is a processed-target equivalent, not a literal pass.

## Accuracy distinction

The original run logged full validation accuracy, validation CE, sampled training
loss, and spectral fits every 500 updates. It did not log full training accuracy
at that cadence. Its retained model snapshots cover 2,000 and 20,000 updates for
all five seeds, plus a best-validation 19,000-update snapshot for one seed only.
Recovering a five-seed full-training-accuracy trajectory would require repeating
training; this plotting correction performs zero optimization updates.

The genuine 2k/20k training-accuracy evaluations remain in the sibling
`accuracy_alpha_plots_20261128` directory. They are separate from this recorded
validation-accuracy trajectory.

## Provenance and reproduction

Original training run:
https://github.com/CalculatedContent/rg_optimizers/actions/runs/45386899611

Original immutable archive commit:
`23ba932c01d63653985c28ef9df5ef3804ee4297`

Original experiment directory:
`short_test_adamw_graft/experiments/2026-11-24_sgdm_replay`

The source CSV was generated directly from the five hash-verified result JSON
files and their original 18-matrix fits. Its provenance and calculation are also
recorded in the sibling `accuracy_alpha_plots_20261128/plot_audit.json` and
`make_plots.py`.

To regenerate these figures and the 41-row summary from the supplied 205-row CSV:

```bash
python -m pip install numpy==2.3.5 scipy==1.17.0 matplotlib==3.10.8
python make_stepwise_plots.py
```

`sgdm_seed_measurements.csv` contains all five-seed measurements.
`sgdm_stepwise_summary.csv` contains all 41 means, sample SDs, and 95% CI half-widths.
`plot_audit.json` records the exact coverage, data hash, and plotting conventions.
