# Modern-29M: Full AttnRes + cross-layer Depth-Attention

This is a separate, matched experiment. Full AttnRes follows Kimi's 2026 Attention Residuals paper. Cross-layer K/V mixing follows Zeng et al. 2026, Depth-Attention (arXiv:2606.05014). It is an experimental combination, not a reproduction of a released Kimi model. The four-stream gated residual experiment is separate.

The six-block backbone is exactly 28,768,896 parameters: width 384, six query heads, two KV heads, head dimension 64, SwiGLU width 1024, tied vocabulary embeddings. No new parameters are needed for Depth-Attention. The current layer's group-averaged queries score its own and all earlier blocks' keys at the same token; the resulting weights mix current values with previously mixed values. Causal sequence attention then uses the mixed values. Full AttnRes remains on both sublayers and final readout. RoPE and Q/K RMS normalization are unchanged. Stride 1 is our small-model choice.

## Manual setup

Provision a five-day v5litepod-8 in us-west4-a with the existing wiki103-seed42-data persistent disk attached read-write. SSH in only when the VM is READY. No startup experiment.

From the repository checkout:

    cd baseline/experiments/wikitext103_modern_attnres/depth_attention
    bash setup.sh

This mounts (never formats) the existing disk, reuses or installs pinned environments, checks corpus identity and Python/WeightWatcher versions, runs a native TPU SVD test and a full-shape eight-chip forward/backward, and runs the CPU unit tests. It writes a boot- and revision-specific setup receipt only on success.

Training Python 3.11, PyTorch/XLA 2.6.0, Transformers 4.46.3. Native WeightWatcher Python 3.12, torch_tpu 0.3.0, exact PR 403 commit ed0ea2a308ca052588c700d2a4b774934111c2b1. Separate environments avoid incompatible wheel requirements.

After SETUP COMPLETE:

    OVERNIGHT_HOURS=8 bash train.sh start
    bash train.sh status

Training detaches and saves checkpoints and optimizer state. Pause and resume with the same checkout. The eight-hour budget starts after the worker's preflight and finishes the current epoch and analysis; the five-day TPU remains allocated. No job starts during setup. No earlier run is overwritten.

## Matched recipe and measurements

WikiText-103 raw v1, identical tokenizer and exact token files, AdamW seed 42, global batch 128, microbatch 32, context 1024, peak LR .001, 4550 warmup steps, 45500 total steps (50 epochs), cosine floor 0.1, decay .1, betas (.9,.95), clip 1.0. Checkpoints every quarter epoch, full train PPL every epoch. The eight-hour window is not a guarantee of completing 50 epochs.

Results: /mnt/disks/rg-data/wiki103-modern-depth-overnight/runs/adamw-modern-depth-b128-lr0.001-e50/

- layers.csv: all 42 original Q/K/V/O/MLP fixed-alpha fits, tail fractions, KS distances, ERG/traps if available.
- trajectory.csv, alpha_k_over_M.csv: perplexities, fixed-alpha means, including Q-only, K-only and joint Q/K weighted by k/M.
- routing_records: depth (Full AttnRes) and depth_kv (cross-block value mixing) weights; depth_kv_head gives each KV head separately.
- qk_alpha_and_ppl_vs_step.png, validation_ppl_vs_qk_alpha.png: direct comparison plots.

Routing weights show usage, not causal influence. Compare the same optimizer steps with the original Full AttnRes run; do not compare only end-of-window averages.
