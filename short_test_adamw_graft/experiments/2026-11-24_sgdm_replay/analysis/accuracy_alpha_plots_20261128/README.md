# SGDM Shakespeare: training accuracy and average alpha

These figures summarize the completed five-seed GitHub SGDM replay. They do not
start a new training experiment or change any optimizer settings.

## Figures

- `SGDM_Shakespeare_Training_Accuracy_vs_Alpha.png` and `.pdf`: full-training-split
  next-character accuracy versus the confidence-weighted, tail-adjusted model
  average alpha at 2,000 and 20,000 updates. Small markers show individual seeds;
  large markers show equal-seed means. Horizontal and vertical bars are separate
  marginal 95% Student-t confidence intervals, not a joint confidence region.
- `SGDM_Shakespeare_Alpha_vs_Epochs.png` and `.pdf`: all 41 archived model-average
  alpha measurements from initialization through 20,000 updates. Thin lines show
  individual seeds; the thick line shows the mean; the band shows pointwise 95%
  Student-t confidence intervals across seeds. The intervals are not simultaneous.

The original history logged validation accuracy and sampled training loss every
500 updates. It did **not** log a full training-accuracy trajectory. This analysis
evaluates the retained 2,000-update checkpoints on the complete training split;
the 20,000-update points use the original archived training evaluations. It does
not infer accuracy from loss or substitute validation accuracy for training
accuracy. No unobserved intermediate training-accuracy points are drawn.

## Source and estimator

- Repository: https://github.com/CalculatedContent/rg_optimizers
- Training run: https://github.com/CalculatedContent/rg_optimizers/actions/runs/45386899611
- Immutable archive commit: `23ba932c01d63653985c28ef9df5ef3804ee4297`
- Experiment directory: `short_test_adamw_graft/experiments/2026-11-24_sgdm_replay`
- Seeds: 1340, 1341, 1342, 1343, 1344.
- Ordinary fitted matrix alpha receives weight `sqrt(num_pl_spikes)/(D+0.02)`.
  All 18 unique matrices enter; the tied token/output embedding counts once.
  There is no additional matrix-size weight, and WeightWatcher's `alpha_weighted`
  field is not used.
- Each seed receives equal weight. Reported uncertainty uses the sample standard
  deviation and the Student-t critical value with four degrees of freedom.

The plotting script verifies the Git blob hashes of all five source records and
recalculates each model average directly from the 18 original matrix fits.
`plot_audit.json` records the sources, estimator, and calculation metadata.
`evaluation/evaluation_audit.json` records checkpoint hashes, the frozen evaluator,
the evaluation runtime, and numerical comparisons with the archived evaluations.

## Epoch convention

The training split has 1,003,854 characters and 1,003,853 next-character targets.
Each update consumes 12 windows of length 64, or 768 prediction targets.

`equivalent_epochs = optimizer_updates * 768 / 1003853`

Consequently, 2,000 updates correspond to 1.5301 equivalent epochs and 20,000 to
15.3010. Training samples window starts with replacement, so these are processed
target equivalents, not completed sequential passes through the text. The plot
also supplies an optimizer-update axis.

## Reproduce

The existing JSON evaluation results and CSV files are sufficient to redraw both
figures with Python, NumPy, SciPy, and Matplotlib:

```bash
python -m pip install numpy==2.3.5 scipy==1.17.0 matplotlib==3.10.8
python make_plots.py --training-evaluations training_evaluations_for_plot.json
```

The script downloads only the five immutable result JSON files. To use an
existing paper source archive, also pass `--source-root /path/to/source`.

To reproduce the additional checkpoint evaluation from scratch, install the
archived CPU runtime and run the included evaluation script. It downloads the
five existing checkpoint archives and the hash-verified frozen model, evaluator,
and Shakespeare text. It performs forward evaluation only.

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.14.1
python -m pip install numpy==2.3.5
python evaluation/evaluate_saved_training_accuracy.py \
  --cache-dir ./checkpoint_cache --output-dir ./evaluation
python normalize_evaluations.py
python make_plots.py --training-evaluations training_evaluations_for_plot.json
```

The checkpoint cache is intentionally not duplicated in this derived-results
directory; its immutable source archives remain in the original experiment.
