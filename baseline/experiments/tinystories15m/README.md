# TinyStories 15M on the eight-chip TPU Builders VM

Train Karpathy's six-block, width-288 TinyStories model from scratch with AdamW and momentum SGD. Both optimizers see the same starting weights, token order, evaluation panels and token budget. The released checkpoint provides an external reference.

## Cloud Shell

Use a fresh checkout in Cloud Shell to keep other experiments on their current branch.

```bash
git clone --depth 1 --filter=blob:none --sparse --branch tinystories15m-pilot-20261205 \
  https://github.com/CalculatedContent/rg_optimizers.git rg-tinystories15m
cd rg-tinystories15m
git sparse-checkout set baseline/experiments/tinystories15m
cd baseline/experiments/tinystories15m
export TPU_NAME=wiki103-seed42-8
bash cloud.sh setup
```

When ready to start training, run the following in that directory.

```bash
bash cloud.sh run
```

Check progress from the same Cloud Shell checkout.

```bash
bash cloud.sh status
```

The existing VM is in project `tpu-builders-504820`, zone `us-west4-a`. The setup uses the existing persistent volume at `/mnt/disks/rg-data` and keeps this experiment's data, checkpoints, logs and results in its own directory. The setup wrapper waits for recognized TPU workloads to finish. The shared installer checks for 100 GiB of free persistent storage. Set `TPU_DISK` to the attached disk name if the VM has several writable data disks. For a mount-only operation from Cloud Shell, use `bash cloud.sh mount`.

The shared installer uses Python 3.11 for PyTorch/XLA 2.6 and Python 3.12 for native WeightWatcher with TorchTPU 0.3.0. The installer verifies the exact WeightWatcher commit and the native singular values of a matrix with known spectrum. The training runtime checks for eight global and eight locally addressable TPU chips. [WeightWatcher TPU implementation, PR 403](https://github.com/CalculatedContent/WeightWatcher/pull/403)

### View the worker disk in Cloud Shell

Setup mounts the data volume on the worker. For a read-only view at `~/tpu-rg-data` in Cloud Shell, run the following in a second shell that has SSHFS and FUSE available.

```bash
bash mount_cloudshell.sh mount
```

Keep the mounting shell open. Ctrl-C or `bash mount_cloudshell.sh unmount` releases the local view. On Cloud Shell environments without FUSE, use the status command or copy an output with `gcloud compute tpus tpu-vm scp`. [Google Cloud TPU VM SCP reference](https://docs.cloud.google.com/sdk/gcloud/reference/compute/tpus/tpu-vm/scp)

## Training budget and optimizer selection

The released checkpoint records step 298,000, best validation cross-entropy 1.072 (perplexity 2.92), and a configured horizon of 300,000 updates. Its configuration uses six heads, a context of 256, no dropout, 128 sequences per microbatch and four accumulation steps. That corresponds to 131,072 tokens per update and about 39.1 billion tokens through the saved step. AdamW used peak LR 0.0005, betas (0.9, 0.95), weight decay 0.1, gradient norm clipping at 1 and 1,000 warmup steps. These settings come from the serialized checkpoint; the current upstream training script has a shorter default horizon. [Released checkpoint](https://huggingface.co/karpathy/tinyllamas/blob/main/stories15M.pt) · [Upstream training code](https://github.com/karpathy/llama2.c/tree/350e04fe35433e6d2941dce5a1f53308f87058eb)

The default comparison uses seed 42, 128 sequences per update, a 64-sequence microbatch and 256 tokens per sequence. Each optimizer gets three 500-step pilots. The two winners start over and train for 20,000 updates, or 655,360,000 tokens **per finalist**.

| Optimizer | Pilot peak learning rates | Other settings |
| --- | --- | --- |
| AdamW | 0.0002, 0.0005, 0.001 | Betas 0.9 and 0.95, matrix weight decay 0.1 |
| Momentum SGD | 0.02, 0.07, 0.2 | Momentum 0.9, zero weight decay, no Nesterov |

Both arms use global gradient clipping at 1, warmup and cosine decay. Before the screen, the runner evaluates the released weights on the same fixed panels used for training diagnostics. Upstream used the first sorted shard for validation. Here, the first and second halves of that shard, split at a story boundary, provide separate validation and test sets. All other shards supply training data. Use the new matched-panel reference in `runs/reference.json` to compare model quality on this protocol. The tokenizer and data archive each have pinned sources and verified checksums. [Original TinyStories corpus](https://huggingface.co/datasets/roneneldan/TinyStories/blob/main/TinyStories_all_data.tar.gz)

The learning-rate screen uses validation perplexity to select each optimizer's finalist. A published optimum for SGDM on this exact 15M model and tokenizer has not been established here. Language-model experiments show that learning rate interacts with batch size and momentum, so this runner reports the best setting tested under its stated budget. [SGDM batch-size study](https://arxiv.org/abs/2506.12543)

The campaign writes `runs/summary.json` and streams progress to `campaign.log` under `/mnt/disks/rg-data/tinystories15m`. After the first pilot, it estimates remaining training time using measured seconds per update. It records evaluation time separately and updates its spectral-analysis estimate after the first finalist. The summary reports whether the winning LR was at an edge of the grid, whether validation was still improving at the last measurement, and each finalist’s best observed validation checkpoint with the test perplexity at that same checkpoint.

For a larger budget, supply a separate results directory. The command below matches the **effective batch size and training horizon** recorded in the upstream checkpoint. It schedules about 39.3 billion tokens per finalist plus the screen. Use the default run’s measured timing and the remaining TPU lease to decide whether to schedule a run this long. Increase or narrow the rate lists with `--adamw-lrs` or `--sgdm-lrs` if the initial winner lies at a search boundary.

```bash
bash cloud.sh run --runs-dir reference-budget --batch-size 512 --steps 300000 --warmup-steps 1000
```

Reissuing the same run command resumes from persistent checkpoints. The run records its data manifest and configuration. New settings use a separate `--runs-dir`. A dropped Cloud Shell connection after dispatch leaves the training worker running.

## Spectral measurements

After both finalists finish training and release the XLA runtime, native WeightWatcher processes its saved checkpoints with `ERG=True`, `randomize=True` and `clip_xmax`. Each checkpoint yields a row pairing its train, validation and test perplexities with the confidence-weighted average alpha. For each valid block matrix, the weight is `(k/M)/(D + 0.02)`, where `k` counts eigenvalues inside the clipped fitted interval, `M` is the smaller matrix dimension, and `D` is the fit's Kolmogorov–Smirnov distance. The average covers up to 42 block matrices. The tied embedding is outside that average. Each run saves `trajectory.csv`, `layers.csv` and per-checkpoint fit records in `spectra/`.

### Inspect the released checkpoint separately

```bash
curl -fL --retry 3 https://huggingface.co/karpathy/tinyllamas/resolve/main/stories15M.pt -o stories15M.pt
python checkpoint.py stories15M.pt
```

The inventory verifies the checkpoint's SHA-256 and all 42 matrix shapes. On the TPU VM, when the accelerator is free, the native WeightWatcher environment can also run `checkpoint.py stories15M.pt --fit --native-tpu` to export its layer fits.
