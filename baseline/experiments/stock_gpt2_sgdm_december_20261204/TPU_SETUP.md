# Run on one eight-chip TPU VM

Use a single-host v5litepod-8 with a persistent data disk attached. The PyTorch/XLA preflight checks that one process can address all eight TPU chips. The launcher installs managed CPython 3.11 for PyTorch/XLA 2.6.0 training and CPython 3.12 for the separate native WeightWatcher environment. Python 3.11 is the newest version with a published Linux x86-64 wheel for this XLA release. [PyPI release files](https://pypi.org/project/torch-xla/2.6.0/#files)

If a previous start stopped at `No matching distribution found for torch-xla==2.6.0` on Python 3.12, update the campaign checkout with `git pull --ff-only origin main` and rerun `setup_tpu.sh start`. The launcher creates a separate training environment on the data disk and preserves the existing WeightWatcher installation. Existing Python 3.10 and 3.11 training environments remain eligible for reuse.

The diagnostics environment installs WeightWatcher 0.8.8 from commit [ed0ea2a308](https://github.com/CalculatedContent/WeightWatcher/commit/ed0ea2a308ca052588c700d2a4b774934111c2b1). That revision includes the native TorchTPU fast SVD implementation. This campaign uses its accurate CPU SVD for live measurements while the trainer occupies all eight TPU chips. Each run performs a small ERG and randomized-fit capability check before it starts.

## Restart the December experiment

From the public checkout on the prepared TPU, run `bash baseline/experiments/stock_gpt2_sgdm_december_20261204/setup_tpu.sh grid`. The launcher pauses December campaign `sgdm-20261204-062445-05dec4`, waits for its supervisor and diagnostics to exit, and starts a fresh experiment under `campaigns/sgdm-december-grid-v1` on the mounted data disk. The SSH command prints the first recorded optimizer update. Disconnecting leaves the handover and training running. Repeating the command inspects an active campaign or recovers the same experiment after an interruption. Add `status` for a read-only check.

The four trials use peak LR 0.10 and 0.20 crossed with momentum 0.90 and 0.95. Each processes 268,435,456 tokens in 4,096 updates at batch 64 × 1,024. All share seed 42, global gradient clip 1, coupled matrix weight decay 0.00001, and a 3.58% linear warmup followed by cosine decay. The center choice moves the historical peak LR 0.30 down as global batch falls from 512 to 64. The smaller decay accounts for the extra updates per token. These choices are experimental. Prior small-batch language-model results motivate trying the smaller batch. [Small Batch Size Training for Language Models](https://arxiv.org/abs/2507.07101)

The lowest endpoint tuning loss among eligible completed trials wins. The winner trains from step zero for 10,255,073,280 tokens over 156,480 updates, with 5,600 warmup updates. The final run evaluates the 10,485,760-token benchmark window. WeightWatcher keeps the raw and clipped fits, ERG, randomized controls, and the underlying weight snapshots. Full-run measurements occur at step zero, every 2,000 updates, and at the final step. Each candidate has its own run directory, checkpoints and layer exports. The four trials and winner consume 11,328,815,104 planned training tokens.

For the fixed recipe alone, `setup_tpu.sh single` selects batch 64, LR 0.10, momentum 0.90 and starts the full horizon directly under `campaigns/sgdm-december-single-v1`. Both entry points reuse the prepared Python 3.11 XLA environment. Each checks the installed WeightWatcher Git revision and mounted output volume before requesting the old campaign to pause.

## Install Python and native TPU WeightWatcher

On the mounted, idle TPU VM, run `bash baseline/experiments/stock_gpt2_sgdm_december_20261204/setup_tpu.sh install`. This installs the latest 3.12 patch available through uv, creates `venv-ww-native` under the campaign work directory, installs the pinned PR with TorchTPU 0.3.0, verifies its Git commit and checks a fast SVD on a visible TPU. The command prints the exact Python, WeightWatcher and backend versions after success. Run this before starting training. The `start` command installs its PyTorch/XLA training environment separately. Use `resume` to reuse an existing campaign environment.

## Storage

Identify the attached data disk by its cloud device ID and filesystem. Check the existing mount and free space on the VM.

```bash
lsblk -o NAME,SIZE,FSTYPE,MOUNTPOINTS
ls -l /dev/disk/by-id/google-*
findmnt --mountpoint /mnt/disks/rg-data
df -h /mnt/disks/rg-data
```

If the existing formatted data volume is unmounted, set `SGDM_DEVICE` to its verified filesystem device or partition and mount it.

```bash
sudo mkdir -p /mnt/disks/rg-data
sudo mount -- "${SGDM_DEVICE:?set this to the existing data filesystem device}" /mnt/disks/rg-data
findmnt --mountpoint /mnt/disks/rg-data
df -h /mnt/disks/rg-data
```

The launcher checks the actual work path for persistent storage and at least 100 GiB free on a new start. Allow extra room for retained checkpoints from 31 screen runs, refinement and the finalist. The FineWeb cache alone uses about 21 GB. If free space is low, grow the attached persistent disk and its filesystem using the actual disk name, zone and partition layout, then repeat the free-space check. [Google Cloud disk resize instructions](https://cloud.google.com/compute/docs/disks/resize-persistent-disk)

## Start and follow a campaign

Run from a clean checkout of the public repository on the TPU VM. The default campaign saves every result to the mounted disk and supports anonymous access to the public source and data.

```bash
exp=baseline/experiments/stock_gpt2_sgdm_december_20261204
bash "$exp/setup_tpu.sh" plan
bash "$exp/setup_tpu.sh" start
bash "$exp/setup_tpu.sh" status
```

Use `bash "$exp/setup_tpu.sh" verify` to inspect the live campaign, its recorded eight-chip preflight, installed WeightWatcher commit and files on the mounted disk. Supply a campaign ID after `verify` to inspect a particular run. Repeat invocations of `setup_tpu.sh start` in the same work directory use the live campaign while its supervisor is active.

Training continues after SSH disconnects. To inspect a particular campaign log in another shell, set `campaign` to the campaign directory printed at launch, then run:

```bash
tail -f "$campaign/logs/campaign.log"
```

After an interruption, use `bash "$exp/setup_tpu.sh" resume`. The disk holds the FineWeb cache, model and optimizer checkpoints, validation events, WeightWatcher rows and campaign log. To also publish measurements on the dedicated GitHub results branch, create the campaign with `bash "$exp/setup_tpu.sh" start --publish` using an account with repository Contents write access. [Results index](results/README.md)

If an older launcher stopped at `GitHub credentials unavailable` before training, pull the updated public checkout and use `start` once. The new campaign reuses the installed training environment. The previous plan remains in its own campaign directory.

The planned screen, refinements and one full finalist total 18.71B training tokens. The optional extended stage raises that ceiling to 39.22B. Allow roughly 1–3 days for planning purposes, potentially 3–5 days with low throughput or slow SVD. Update the estimate using measured tokens/s at batches 16 and 64 and the time needed to finish a diagnostic snapshot.

## Recover after a TPU outage

Committed checkpoints and measurements live on the separate zonal Persistent Disk `ww-continuous8-pilot-20261002-s1337-data`. SSH logout leaves the detached campaign running. VM loss stops the process. After a reboot, or after attaching the same disk to a replacement TPU in `us-west4-a`, run `recover_mount.sh [node-name]` from Google Cloud Shell. It verifies the cloud attachment and mounts the existing filesystem on worker 0. Keep the disk when releasing the allocation. Restore the original campaign checkout at the saved source commit and use `setup_tpu.sh resume` after an interruption. Work since the last durable checkpoint may need replay. A GitHub metrics archive does not replace a backup of the model and optimizer checkpoints.
