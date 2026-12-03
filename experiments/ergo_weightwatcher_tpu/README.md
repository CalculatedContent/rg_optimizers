# ERGO WeightWatcher on one Cloud TPU VM

Run the BF16 ERGO checkpoint one safetensors file at a time on the same persistent disk as the pilot. The setup uses Python 3.11 and the TorchTPU backend from [WeightWatcher PR #403](https://github.com/CalculatedContent/WeightWatcher/pull/403).

## Launch from Cloud Shell

Paste this into the signed-in Cloud Shell. It requests one TPU for 72 hours, waits for it to become active, downloads the tested setup and analysis files from GitHub on worker 0, runs the setup and SVD check, and starts WeightWatcher.

```bash
curl -fsSL --retry 3 https://raw.githubusercontent.com/CalculatedContent/rg_optimizers/ergo-single-tpu-weightwatcher/experiments/ergo_weightwatcher_tpu/launch.py -o "$HOME/ww-ergo-launch.py" &&
python3 "$HOME/ww-ergo-launch.py"
```

If the pilot still has the disk, the launcher saves its settings and prompts to release `ww-ergo-queued-1day`. It reuses an existing `ww-ergo-followup-72h` request. A fresh request uses the pilot's disk and accelerator when available, with `ww-ergo-1day-work` and `v5litepod-1` as defaults. If the pilot configuration is gone and the disk has a different name, set `RG_DATA_DISK` to that existing disk's name.

Enter the SSH key passphrase if prompted. Once setup starts on the TPU, both setup and the calculations continue across disconnects. If Cloud Shell closes while the request is still queued, run the same command again. To watch the calculations from Cloud Shell:

```bash
gcloud compute tpus tpu-vm ssh ww-ergo-followup-72h \
  --project=tpu-builders-504820 --zone=us-west4-a --worker=0 \
  --command='tail -n 20 -f /mnt/disks/rg-data/ergo-results/ww-ergo-pr403/run.log'
```

The following sections provide the individual commands for manual operation.

## Replace the pilot VM from Cloud Shell

Only run this first block if the pilot VM is still allocated. It saves its settings and releases the VM and its boot disk. Keep the separately attached data disk for the next request.

```bash
scope=(--project=tpu-builders-504820 --zone=us-west4-a)
old=ww-ergo-queued-1day
snapshot="$HOME/$old.json"
(
  set -e
  gcloud alpha compute tpus tpu-vm describe "$old" "${scope[@]}" --format=json > "$snapshot.tmp"
  jq -e '.acceleratorType and .runtimeVersion and (.dataDisks | length > 0)' "$snapshot.tmp" >/dev/null
  mv "$snapshot.tmp" "$snapshot"
  gcloud compute tpus tpu-vm delete "$old" "${scope[@]}"
)
```

Use the saved settings to queue one replacement node with a 72-hour lease. If the replacement is already queued, go straight to the status command. The create command uses the same node name on every invocation.

```bash
scope=(--project=tpu-builders-504820 --zone=us-west4-a)
node=ww-ergo-followup-72h
snapshot="$HOME/ww-ergo-queued-1day.json"
(
  set -e
  accelerator=$(jq -er '.acceleratorType' "$snapshot")
  runtime=$(jq -er '.runtimeVersion' "$snapshot")
  disks=$(jq -er '
    [.dataDisks[] | ((.sourceDisk // .source) | sub("^https?://[^/]+/compute/(v1|beta)/"; "")) as $src
     | "--data-disk=source=" + $src + ",mode=" +
       (if .mode == "READ_ONLY" then "read-only" else "read-write" end)]
    | select(length > 0) | .[]' "$snapshot")
  mapfile -t disk_flags <<< "$disks"
  gcloud alpha compute tpus queued-resources create "$node" "${scope[@]}" \
    --node-id="$node" --accelerator-type="$accelerator" --runtime-version="$runtime" \
    --provisioning-model=flex-start --max-run-duration=72h "${disk_flags[@]}" --async
)
```

Check the queue from Cloud Shell. SSH to worker 0 once the state is `ACTIVE`.

```bash
scope=(--project=tpu-builders-504820 --zone=us-west4-a)
node=ww-ergo-followup-72h
gcloud alpha compute tpus queued-resources describe "$node" "${scope[@]}" --format='value(state.state)'
gcloud compute tpus tpu-vm ssh "$node" "${scope[@]}" --worker=0
```

## Mount and install on the TPU VM

Use a checkout containing this experiment. On a fresh VM while the PR is open, fetch just its experiment directory:

```bash
git clone --depth 1 --filter=blob:none --sparse --branch ergo-single-tpu-weightwatcher \
  https://github.com/CalculatedContent/rg_optimizers.git rg-ergo
cd rg-ergo
git sparse-checkout set experiments/ergo_weightwatcher_tpu
cd experiments/ergo_weightwatcher_tpu
```

Run setup directly from the TPU prompt. It attaches the existing pilot working disk `ww-ergo-1day-work` to `ww-ergo-followup-72h` if needed, mounts its filesystem at `/mnt/disks/rg-data`, installs Python 3.11 and the pinned WeightWatcher PR, and runs a small SVD on the TPU. Setup finishes after checking the two singular values.

```bash
bash setup.sh
```

The `gcloud` identity on the VM needs access to describe the TPU and attach the data disk. If Google reports insufficient credentials or permissions, sign in from that same terminal with `gcloud auth login --no-launch-browser` using an account authorized for the project, then rerun setup. If you have a different VM or persistent disk, set `TPU_PROJECT`, `TPU_ZONE`, `TPU_NAME` or `RG_DATA_DISK`. To use an already attached filesystem explicitly, pass its local path with `DATA_DEVICE`. Additional formatted disks can be mounted by passing device and mount-point pairs.

## Start, disconnect and resume

Run these commands from this directory on the TPU VM after the setup check passes.

```bash
out=/mnt/disks/rg-data/ergo-results/ww-ergo-pr403
nohup "$HOME/.local/bin/python3.11" -u analyze.py >>"$out/run.log" 2>&1 </dev/null &
echo "Worker PID $!   Log $out/run.log"
tail -f "$out/run.log"
```

Press Ctrl-C to leave the log viewer. The worker continues across SSH disconnects. After a VM replacement, mount the same disk, run setup and repeat the launch command. The worker resumes at the first unfinished layer. A lock prevents two workers from processing the same run simultaneously.

## Data and results

- The runner verifies all 65 filenames against a pinned revision of [Amazon-FMR/Ergo-bf16](https://huggingface.co/Amazon-FMR/Ergo-bf16/tree/173c7520f36aca27fd694aeb5835c42b1a182827). Each staged shard is checked against its published SHA-256. Each new download is released after its results are saved. Existing weights in the data root are reused and preserved. Pass `--keep-shards` only to retain downloads on a disk large enough for the full model.
- Shard 1 gets an empty checkpoint. It contains the vocabulary embedding, output head and a 1-D norm. Shard 2 excludes `layers.0.attention.wo` to reproduce the three-layer pilot. Subsequent shards use every matrix returned by WeightWatcher's native `describe()`. The pinned reader discovers `.weight` layers. Packed mixture-of-experts tensors in shards 3–65 use other key names and fall outside this analysis.
- Every selected layer runs with `randomize=True`, `ERG=True` and `svd_method="fast"`. The log records progress and the backend's SVD timing. Each row records wall time for the layer's complete analysis in `analysis_seconds`.
- `details.00001.df` through `details.00065.df` are per-shard pandas pickles. `first-details.csv` preserves the first analyzed shard. Files ending in `.partial.df` hold individual layers while a shard is in progress.
- The worker writes `details.df` and `details.csv` after every shard has a completed checkpoint. It keeps the first analyzed shard's layer IDs. Each later shard begins at the preceding maximum plus one. The `shard` and `source_layer_id` columns identify each original WeightWatcher row.

Read the final dataframe with `pandas.read_pickle("/mnt/disks/rg-data/ergo-results/ww-ergo-pr403/details.df")`.

## Time one shard with expert projections

After the attention-only worker exits, install the expert reader and run the shard 3 benchmark from the experiment directory on the TPU:

```bash
"$HOME/.local/bin/uv" pip install --python "$HOME/.local/bin/python3.11" \
  --prefix "$HOME/.local" --no-deps \
  'weightwatcher @ git+https://github.com/CalculatedContent/WeightWatcher.git@6281edf7210060a3e0d3686b3f19b54801e3a728' &&
mkdir -p /mnt/disks/rg-data/ergo-results/ww-ergo-pr403/moe-shard-00003
```

```bash
out=/mnt/disks/rg-data/ergo-results/ww-ergo-pr403/moe-shard-00003
nohup "$HOME/.local/bin/python3.11" -u analyze.py --benchmark-moe-shard \
  >>"$out/run.log" 2>&1 </dev/null &
tail -f "$out/run.log"
```

The benchmark times one up projection and one down projection first and logs an early estimate for the routed experts. It checkpoints each completed matrix, retains the staged shard for resuming, and exports the completed dataframe and CSV in `moe-shard-00003`.
