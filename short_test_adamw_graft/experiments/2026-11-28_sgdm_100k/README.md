# Shakespeare SGDM continuation to 100,000 updates

This experiment extends the five existing Shakespeare SGDM seeds (1340–1344)
from their saved 20,000-update endpoints to a fixed 100,000-update endpoint.
The requested primary figure has confidence-weighted, tail-adjusted average
alpha on the horizontal axis and true test next-character accuracy on the
vertical axis. Each point represents the same measured update across five
independent seeds. Step is encoded by color and chronological connection.

## Frozen numerical protocol

- Parent repository: `CalculatedContent/rg_optimizers`.
- Parent checkpoint commit: `23ba932c01d63653985c28ef9df5ef3804ee4297`.
- Source branch base: `33f94a13a323a95e6e1becb7bda8e6c054dd24f7`.
- Parent experiment: `2026-11-24_sgdm_replay`.
- Architecture: four layers, four heads, width128, context64, vocabulary65;
  zero dropout, tied token/output embedding, original float32 CPU numerics.
- Batch:12 sequences,768 next-character targets per update.
- Data: unchanged Shakespeare corpus with contiguous90/5/5 train/validation/test
  split and the original full-tail evaluation semantics.
- SGD with momentum0.9, no weight decay, no dampening, no Nesterov,
  original gradient clipping at1.0, and original minibatch/RNG stream.
- The original learning-rate schedule is retained: peak0.1, warmup100,
  cosine endpoint17,000, floor fraction0.1. All continuation updates therefore
  use the existing floor0.01. The cosine is neither stretched nor restarted.
- Python3.12.14, Torch2.14.1CPU, NumPy2.3.5, SciPy1.17.0,
  WeightWatcher0.7.7 and Powerlaw2.0.0; original dependency verification runs
  before training. One numerical thread per worker, five workers maximum.

The input archive hashes, parent identities, original history hashes and
original endpoint measurements are recorded in `parent_manifest.json`.
All frozen training source remains unchanged. `continue_run.py` invokes the
original optimizer update and evaluation implementations.

## Measurements and interpretation

Every500 updates, from20,000 through100,000 inclusive, record:

1. Full test cross-entropy, perplexity and next-character accuracy.
2. Full validation cross-entropy, perplexity and next-character accuracy.
3. Sampled training cross-entropy and accuracy using the same20 fixed
   minibatches as the original sampled training-loss diagnostic (seed10001;
   15,360 targets). These are explicitly **sampled training** metrics.
4. All18 unique matrix power-law fits and their diagnostics.

Average alpha uses each matrix's fitted alpha and
`weight = sqrt(num_pl_spikes) / (D + 0.02)`, normalized across all18 matrices.
The tied token/output embedding is counted once. No matrix-size weight is
introduced; WeightWatcher's `alpha_weighted` is a different statistic.

Original0–20,000 histories are retained exactly except for adding newly
measured test/sampled-training fields to the20,000 row. Validation therefore
has201 measurements per seed through100,000. The dense test trajectory starts
at20,000 and has161 measurements per seed. Missing early test measurements
are not interpolated or relabeled from training/validation accuracy.

Test metrics and alpha do not affect the update, learning rate, stopping,
or model selection. The horizon is fixed at100,000. Validation-best metadata
is carried forward separately from the endpoint model that is continued.
Means and95% Student-t intervals describe variation across the five seeds,
not uncertainty across tokens or fitted layers. This extension does not
establish that100,000 updates is optimal or that the model has converged.

## Resume and preservation

Before each continuation session, replay one real update after a checkpoint
round trip and require bitwise agreement of model weights, all momentum
buffers, global/minibatch RNG states, loss and gradient norm. The audit also
requires that the input checkpoint is unchanged. CPU optimizer states are
cloned before loading to avoid aliasing momentum storage during the audit.
At20,000, full validation and test accuracy must reproduce the archived
endpoint exactly (cross-entropy tolerance1e-7).

Measurements must leave model weights and all RNG states unchanged. The
runner saves a resumable checkpoint and results atomically every500 updates.
Every10,000 updates and at the endpoint, each worker publishes its current
checkpoint archive and metrics to its own seed directory on the dedicated
experiment branch. Publications use clean checkouts and bounded ordinary
push retries. No force push is used. Source files are never copied from a
worker's publication directory.

A session stops after at most300 minutes, preserving its latest state for
resumption. A run cannot exceed100,000 updates. The workflow is restricted to
the dedicated branch and exact workflow-file path, so result commits do not
start new training jobs. An analysis job requires all five complete records
and verifies the full step sequence before generating the final plots.

## Commands

Extract the original `2026-11-24_five_seeds/experiment_inputs.zip` inside that
directory and install its pinned requirements using the CPU Torch wheel.

```bash
python continue_run.py --seed 1340 --target 100000 --publish
python analyze.py
```

For a bounded local integration check, use `--until-step 20500` and a separate
`--output` directory without `--publish`. Such checks are not experimental
results and are not incorporated into the published cohort.
