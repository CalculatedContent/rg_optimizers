# Modern-29M Full AttnRes + head-specific gated Depth-Attention

**AdamW only.** This is a controlled third arm of the same WikiText-103 experiment series. The original Full AttnRes and group-averaged ungated Depth-Attention arms are untouched.

## Architecture
Preserve the six-block width-384 Full AttnRes backbone, six query heads, two shared KV heads, SwiGLU width 1024, tied embeddings, RoPE and Q/K RMS normalization. At each token, each query head independently scores its own and all previous layers' keys in its GQA group. Retain recursive mixed values as in the previous depth arm, but now retain them at query-head resolution.

With depth softmax a, current value v and earlier gated values V, use
`mixed = (1-g)*v + g*sum_i(a_i*V_i)`, where the last V is the current v.
The token-dependent gate is `g = sigmoid(dot(normalized_q, w_h)/sqrt(64) + b_h)`.
Initialize gate weights to zero and biases to logit(0.05). Effective earlier-source mass starts at no more than 5%; the current-value route starts dominant. Block zero needs no trainable gate. Each subsequent block has 6*(64+1) gate parameters, 1,950 total. Exactly 28,770,846 parameters; the original backbone tensors are bit-identical at initialization with the same seed. The small learned gates are not included in the 42 original matrix fits. This is a custom experiment, not a claim of reproducing a published architecture.

## Run on the existing eight-chip TPU
Pause any older WikiText worker at its durable checkpoint boundary first. Reuse the mounted wiki103-seed42-data disk and its exact token files. Do not delete the previous runs or start a new TPU.

From this directory:
```bash
bash setup.sh
# After SETUP COMPLETE only:
OVERNIGHT_HOURS=8 bash train.sh start
bash train.sh status
```

Setup verifies the ext4 disk and corpus, free space, Python 3.11 / PyTorch-XLA 2.6.0 training environment, and separate Python 3.12 / native torch_tpu 0.3.0 WeightWatcher PR 403 at ed0ea2a308ca052588c700d2a4b774934111c2b1. It verifies a real TPU SVD, runs an eight-chip forward/backward at batch 32 x context 1024 and CPU regression tests. Setup never starts training. The training script refuses a missing or stale boot/revision setup receipt. The supervisor holds the existing TPU campaign lock and uses the same checkpoint-based pause/resume. Keep a separate checkout of this branch for resume.

## Matched recipe
Seed 42; fresh random initialization (not a warm-start from a different arm); WikiText-103 exact token files; AdamW, batch 128, microbatch 32, context 1024, peak LR .001, betas (.9,.95), decay .1, clip 1.0, 4,550 warmup updates and 45,500 scheduled updates with cosine floor .1. Eight-hour window finishes the current epoch and analysis. Do not change the optimizer or LR when comparing these arms.

## Results
New run directory:
`/mnt/disks/rg-data/wiki103-modern-head-gated-depth-overnight/runs/adamw-modern-head-gated-depth-b128-lr0.001-e50`

The original 42 matrices, fixed-alpha fits, k and M, correlation-trap counts and perplexities remain in layers.csv and trajectory.csv. alpha_k_over_M.csv and role_alpha_k_over_M.csv contain preferred k/M averages (no extra KS weighting); the latter also includes individual-fit dispersion and distance from 2. individual_qk_alpha_vs_step.png plots all twelve original K/Q fits. routing_records retains direct effective depth mixture and gate values, separately for every query head. head_gate_trajectory.csv and head_depth_weights_vs_step.png summarize direct past-source mass. These routing weights are not causal-effect estimates. matched_perplexity.csv joins the old runs on exact optimizer step and tokens seen, where available. Existing analysis plots and optimizer checkpoints are retained. Gate records and perplexity are diagnostics, not guarantees of improved generalization. One seed and this combined head-specific/gated change do not identify the separate effects of head specificity and gating.
