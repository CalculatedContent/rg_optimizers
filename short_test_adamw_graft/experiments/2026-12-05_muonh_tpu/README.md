# MuonH on Tiny Shakespeare

Run seed 1340 on a single Google TPU chip for 8.5 hours. This reproduces the earlier four-layer character GPT, its initialization and learning-rate schedule. MuonH uses five Newton–Schulz iterations to form the update for each of the 16 attention and MLP projection matrices. After each update it rescales the matrix to its initial Frobenius norm. Adam updates the remaining parameters.

## Start on the TPU VM

Paste this into the shell of an existing, idle TPU VM. The launcher runs in the background. It saves to `$HOME/shakespeare-muonh-200k` so it can reuse a checkpoint from the earlier 200,000-step launcher. Set `SHAKESPEARE_STATE` before launch to choose another persistent directory.

```bash
curl -fsSLo "$HOME/shakespeare-muonh.sh" \
  https://raw.githubusercontent.com/CalculatedContent/rg_optimizers/main/short_test_adamw_graft/experiments/2026-12-05_muonh_tpu/launch.sh \
  && bash "$HOME/shakespeare-muonh.sh" start
```

```bash
bash "$HOME/shakespeare-muonh.sh" status
```

Each invocation budgets 8.5 hours from trainer startup, including evaluation. It saves the final model and optimizer state at the last completed update. Setup and final checkpoint writes can add wall time. Starting the launcher again after it exits continues training for another 8.5 hours. The timed run can pass 200,000 updates.

## Training data and measurements

Each update draws 12 independent starting positions uniformly with replacement from the contiguous training split. Each window supplies 64 target characters. The training split contains 1,003,853 next-character targets, so 200,000 updates correspond to 153.01 corpus passes by character exposure.

Every 500 updates the trainer evaluates train, validation and test perplexity on their complete splits and fits the 18 unique weight matrices with WeightWatcher. It records the normalized weighted mean of layer exponents with weights `(k/M)/(D + 0.02)`, where `k` is the fitted tail count, `M` is the smaller matrix dimension and `D` is the fit's KS distance. It retains the model with the lowest full validation loss at the scheduled checkpoints. Each measurement reports the number of training characters seen and equivalent corpus passes.

The run stores per-step measurements in `seed_1340/metrics/` and the most recent update, validation-selected step and stop reason in `seed_1340/progress.json`. It saves a resumable `seed_1340/last.pt` atomically every 250 updates and at the time limit. A time limit between evaluations leaves the latest full measurement at the preceding 500-step boundary.
