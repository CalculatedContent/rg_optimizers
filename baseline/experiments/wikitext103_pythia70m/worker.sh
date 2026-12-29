#!/usr/bin/env bash
set -euo pipefail
sha=${1:?source commit}
[[ "$sha" =~ ^[a-f0-9]{40}$ ]]
disk=wiki103-seed42-data
label=wiki103seed42
mnt=/mnt/disks/rg-data
work="$mnt/wiki103-seed42"
exp=$(cd "$(dirname "$0")" && pwd)
shared="$exp/../stock_gpt2_sgdm_december_20261204"
exec 8>"$HOME/.wiki103-seed42.lock"
flock -n 8 || { echo 'WikiText worker already running'; exit 0; }
# Cloud Shell already verified this experiment's labeled disk is the sole data disk.
dev="/dev/disk/by-id/google-$disk"
[[ -b "$dev" ]] || dev=/dev/disk/by-id/google-persistent-disk-1
[[ -b "$dev" ]]
[[ "$(lsblk -dnro TYPE "$dev")" == disk ]]
root_src=$(findmnt -nro SOURCE /)
boot_devices=$(lsblk -snrpo NAME "$root_src")
if grep -Fx "$(readlink -f "$dev")" <<<"$boot_devices" >/dev/null; then exit 1; fi
sudo mkdir -p "$mnt"
if ! mountpoint -q "$mnt"; then
  # Initialize only a blank, unpartitioned, unmounted disk; never overwrite other data.
  tree=$(lsblk -nrpo NAME "$dev")
  [[ "$tree" != *$'\n'* ]]
  signature=$(sudo wipefs --noheadings --output TYPE "$dev")
  if [[ -z "$signature" ]]; then
    [[ -z "$(lsblk -dnro MOUNTPOINT "$dev")" ]]
    sudo mkfs.ext4 -L "$label" "$dev"
  fi
  [[ "$(sudo blkid -s LABEL -o value "$dev")" == "$label" ]]
  sudo mount "$dev" "$mnt"
fi
[[ "$(findmnt -nro MAJ:MIN --mountpoint "$mnt")" == "$(lsblk -dnro MAJ:MIN "$dev" | xargs)" ]]
[[ "$(sudo blkid -s LABEL -o value "$dev")" == "$label" ]]
sudo install -d -o "$(id -u)" -g "$(id -g)" "$work"
if [[ -e "$work/source-sha" ]]; then
  [[ "$(cat "$work/source-sha")" == "$sha" ]] || { echo "Source commit differs from existing run."; exit 1; }
else
  echo "$sha" > "$work/source-sha"
fi

exec >>"$work/setup.log" 2>&1
trap 'echo "FAILED on line $LINENO" > "$work/status"' ERR
df -h "$mnt"
echo 'Installing and verifying native TPU WeightWatcher' > "$work/status"
export HF_HOME="$work/huggingface" PJRT_DEVICE=TPU
export UV_PYTHON_INSTALL_DIR="$work/python-tools/cpython"
mkdir -p "$work/python-tools/bin"
uv="$work/python-tools/bin/uv"
if [[ ! -x "$uv" ]]; then
  installer=$(mktemp)
  curl -fsSL https://astral.sh/uv/install.sh -o "$installer"
  UV_UNMANAGED_INSTALL="$work/python-tools/bin" sh "$installer"
  rm -f "$installer"
fi
"$uv" python install 3.11
py=$("$uv" python find --managed-python 3.11)
export PATH="$(dirname "$py"):$PATH"
SGDM_WORK_DIR="$work" SGDM_MOUNT_ROOT="$mnt" PYTHON="$py" bash "$shared/setup_tpu.sh" install
cd "$shared"
"$py" -c 'import sys; from pathlib import Path; from run_speedrun import ensure_environment; ensure_environment(Path(sys.argv[1]))' "$work"
trainpy="$work/venv-tpu-xla26/bin/python"
wwpy="$work/venv-ww-native/bin/python"
"$trainpy" -m pip install transformers==4.46.3 pyarrow==18.1.0
"$trainpy" -m pip check
cd "$exp"
echo 'Checking eight-chip flash attention and preparing data' > "$work/status"
"$trainpy" -c 'import sys, tpu_backend; from runtime import attention_check; attention_check(sys.argv[1],32,n_head=8,head_dim=64)' "$work"
"$trainpy" -u run.py prepare --work "$work"
for batch in 64 128 256; do
  for arm in adamw sgdm; do
    run="$work/runs/$arm-b$batch"
    if [[ -f "$run/COMPLETE" ]]; then continue; fi
    echo "Training $arm batch $batch" > "$work/status"
    "$trainpy" -u run.py train --work "$work" --device tpu --microbatch 32 --arm "$arm" --batch "$batch"
    echo "WeightWatcher $arm batch $batch" > "$work/status"
    "$wwpy" -u spectra.py "$run" --native-tpu
    touch "$run/COMPLETE"
  done
done
"$trainpy" compare.py "$work"
echo 'COMPLETE: six runs. See comparison.csv' > "$work/status"
