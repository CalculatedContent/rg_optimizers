# TPU, storage, software and runtime

## Hardware choice

This harness is designed around a **single-host, eight-chip TPU VM**, not a multi-host pod. The recent actual SGDM run used the same topology family, v5litepod-8. A full single-host v6e-8 (8 chips/one VM) exists and has more host CPU/memory, but Google describes it as optimized for inference and the current campaign code pins PyTorch/XLA 2.6.0; I have not verified this older runner on v6e-8. For a reliable repeat, use the known 8-chip TPU VM/runtime with the present harness. Moving to v6e-8 should follow a TorchTPU/PyTorch runtime port and smoke/preflight on one VM; it does not require multi-host distributed training, but it is a software change. References: [v6e topology](https://cloud.google.com/tpu/docs/v6e) and [PyTorch/XLA status](https://github.com/pytorch/xla).

This selects the largest topology the current experiment code was designed to run without multi-host orchestration: eight TPU chips on one VM. The script does not create or resize cloud resources. It expects an already-active TPU and an already-mounted persistent data disk.

## Python, TPU runtime and WeightWatcher

The committed environment is deliberately pinned to PyTorch 2.6.0 / PyTorch-XLA 2.6.0 / libtpu 0.0.7.1 and Python 3.10–3.12 because that is the stack this harness declares. It does **not** install the newest Python blindly: PyTorch/XLA has since been deprecated/replaced by TorchTPU, and the current campaign has not been ported or qualified on that new backend. Forcing latest Python and a new backend into the launch would make this a different, unverified experiment. The first preflight checks imports, device visibility, optimizer parity and compile behavior before any full candidate starts.

WeightWatcher is a separate CPU analysis worker. It does not have a TPU-specific package or run its SVD on TPU in this implementation. The latest PyPI WeightWatcher release found on 2026-12-04 is 0.7.7; the harness pins it and calls it with `ERG=True, randomize=True`. PyPI [release page](https://pypi.org/project/weightwatcher/).

## Persistent volume and space

Required local path: `/mnt/disks/rg-data`, mounted from persistent storage. Do not point `SGDM_WORK_DIR` to the boot disk. The script stops unless that path is a mount and has at least **100 GiB free**. The pinned FineWeb cache is about 21 GB; checkpoints, logs, resumable candidate outputs, and WeightWatcher snapshots need the remaining space. At each checkpoint, logs and metrics are written locally first and published incrementally to the separate results branch.

This session could not inspect or expand the prior disk: it has no `gcloud`, no mounted `/mnt/disks/rg-data`, and no Google Cloud credentials. If the disk is short on space, resize it in Google Cloud Console (or with `gcloud compute disks resize` using the correct disk and zone), then grow its partition/filesystem using the device's actual format. Verify with `df -h /mnt/disks/rg-data`; do not guess the device name or filesystem command.

## Launch commands

From the repository root on the prepared VM:

```bash
bash baseline/experiments/stock_gpt2_sgdm_december_20261204/setup_tpu.sh plan
bash baseline/experiments/stock_gpt2_sgdm_december_20261204/setup_tpu.sh start
```

The default is the non-training `plan`. The start action creates an isolated virtual environment under the persistent work directory, performs data and TPU checks, then starts the detached production campaign. After reconnecting:

```bash
bash baseline/experiments/stock_gpt2_sgdm_december_20261204/setup_tpu.sh status
bash baseline/experiments/stock_gpt2_sgdm_december_20261204/setup_tpu.sh resume
```

Set `SGDM_MOUNT_ROOT`, `SGDM_WORK_DIR`, or `SGDM_RESULTS_BRANCH` only when the actual disk mount/paths differ. Existing GitHub Contents-write authentication must be set on the TPU VM (GH_TOKEN/GITHUB_TOKEN or `gh` login); never place tokens in repository files.

## Runtime estimate

The historical 10.255B-token SGDM run took about 6.5 hours on an 8-chip TPU, but it used global batch 512. The new grid includes batches 16 and 64, increasing update counts from 19,560 to 156,480 and 625,920 for a 10.255B-token full run. TPU utilization and weight-analysis overhead may be substantially different. The whole planned search is 18.7B tokens without the extended attempt and 39.2B with it; a conservative estimate is **1–3 days on the existing 8-chip TPU**, with **up to 3–5 days** plausible if small batches underutilize the chips or spectral analysis queues back up. Measure tokens/s during the first short screen and update the estimate before committing to the long finalist. With an 8-chip device there is no larger single-host size in this harness; use the v6e-8 port only after separately qualifying its newer runtime.
