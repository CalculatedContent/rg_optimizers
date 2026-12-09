# WikiText-103 overnight residual experiment

This experiment adds Qwen-style gated residual streams to the six-block Full AttnRes decoder from commit `0c33356fa22d15ef6b457db0140f71922690d80f`. The default overnight job trains one **hybrid** model from scratch on the existing eight-chip TPU. Two controls are available for separate runs.

| Mode | Residual read and update | Trainable parameters |
|---|---|---:|
| `full` | Each attention and MLP sublayer weights the embedding and all previous sublayer outputs. | 28,768,896 |
| `gated` | Each sublayer reads four parallel streams with per-channel gates and writes its output back with one gate per stream and token. | 30,769,536 |
| `hybrid` | Each sublayer uses both reads. It saves its raw output for later depth attention and writes a gated update to each stream. | 30,779,520 |

The hybrid is an experimental combination. After separately RMS-normalizing the depth read and stream read, the model averages them with equal weights before the usual sublayer norm. It uses the same rule at the final readout. The read gate bottleneck has rank 48. The three modes share the same initial backbone weights at seed 42. The attention operator inside each block remains the original causal grouped-query attention. Architectural references are [Attention Residuals](https://arxiv.org/abs/2603.15031) and [the Qwen team's description of Gated Residual](https://www.alibabacloud.com/blog/qwen3-8-flash-next-a-new-architecture-towardsultimate-cost-efficiency_603501).

## Start from Google Cloud Shell

Use an authenticated Cloud Shell with access to the existing `wiki103-seed42-8` TPU VM in `tpu-builders-504820/us-west4-a` and its `wiki103-seed42-data` disk. The launcher checks the TPU and disk, mounts the volume when needed, and verifies the original WikiText-103 token files. It reuses the saved training and WeightWatcher environments when available. On a fresh host it can install the pinned environments on the existing data disk. An alternate VM in the same setup can be selected with `TPU_NAME`, `TPU_ZONE`, and `TPU_PROJECT`.

```bash
branch=wikitext103-29m-overnight-depth-gates
git clone --depth 1 --single-branch --filter=blob:none --sparse --branch "$branch" \
  https://github.com/CalculatedContent/rg_optimizers.git rg-29m-overnight
cd rg-29m-overnight
exp=baseline/experiments/wikitext103_modern_attnres
git sparse-checkout set "$exp"
bash "$exp/cloud_overnight.sh" start hybrid
```

After dispatch you can close Cloud Shell. By default the supervisor budgets eight hours after preflight, finishes the epoch and its analysis, and pauses. To change the budget, prefix the start or resume command with, for example, `OVERNIGHT_HOURS=10`. The supervisor waits for the shared WikiText TPU lock, checks the data and WeightWatcher PR 403 backend, and runs a full-size forward/backward preflight on the selected model before training. Use these commands from the same checkout. The launcher's `status` action reports whether the supervisor is active, its current stage, and the latest log entries.

```bash
bash baseline/experiments/wikitext103_modern_attnres/cloud_overnight.sh status hybrid
bash baseline/experiments/wikitext103_modern_attnres/cloud_overnight.sh pause hybrid
bash baseline/experiments/wikitext103_modern_attnres/cloud_overnight.sh resume hybrid
```

A pause takes effect at an analyzed epoch boundary. A restart uses the latest complete checkpoint on disk, including optimizer state. After a TPU VM interruption, run `resume` from the same commit with the original disk attached to a ready eight-chip VM. Each resume opens a new overnight window on the same 50-epoch learning-rate schedule. The final epoch and analysis can carry a run past the requested window. Pausing training leaves the TPU VM allocated. Use `full` or `gated` as the final argument to run a matched control in its own output directory.

## Training and measurements

The trainer uses the previous corpus and token order, a 1,024-token context, global batch 128, microbatch 32, and AdamW with betas (0.9, 0.95), weight decay 0.1 and gradient clipping at 1.0. The original corpus yields 910 updates per epoch and 45,500 updates overall. The learning rate warms up over 4,550 updates to 0.001, then decays on the original cosine schedule. Validation and test perplexity are evaluated approximately every quarter epoch, with full-training perplexity each epoch.

Hybrid outputs live under `/mnt/disks/rg-data/wiki103-modern-hybrid-overnight/runs/adamw-modern-hybrid-b128-lr0.001-e50/`. The supervisor status and log live two directories above that run. The earlier Full AttnRes campaign has its own directory.

| Output | What it measures |
|---|---|
| `routing_records/step-XXXXXXXX.csv` | Depth, read and write coefficients on the same four held-out sequences at every checkpoint. For the first-block hypothesis, select `kind=depth`, `source=block_0.attn`, then compare the mean with the destination's uniform weight as training progresses. |
| `layers.csv` and `trajectory.csv` | Fixed-alpha fits for all 42 Q/K/V/O and MLP matrices, fit sizes and distances, trap counts when available, and checkpoint perplexities. The historical confidence summary includes the KS adjustment. |
| `alpha_k_over_M.csv` | Preferred fixed-alpha average weighted by tail fraction alone, with all-layer, Q-only, K-only and joint Q/K results, valid-fit counts and held-out perplexities. |
| `qk_alpha_and_ppl_vs_step.png` | Vertically aligned Q/K alpha and held-out perplexity panels. |
| `validation_ppl_vs_qk_alpha.png` | Validation perplexity against the joint Q/K tail-fraction-weighted alpha. |

Depth weights sum to one for each destination and token. Stream read and write gates are independent. Their averages describe gate use. Measuring the effect of a particular source on predictions requires an intervention or ablation.

## CPU regression checks

In an environment with PyTorch 2.6, Transformers 4.46.3 and NumPy, run the following inside this experiment directory.

```bash
python -m unittest discover -v
```
