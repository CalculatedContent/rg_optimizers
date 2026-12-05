#!/usr/bin/env bash
set -euo pipefail
arm=${1:?optimizer}
sha=${2:?source commit}
case "$arm" in adamw|sgdm) ;; *) exit 2;; esac
[[ "$sha" =~ ^[a-f0-9]{40}$ ]]
disk="fw-$arm-1206-data"
label="fw26-$arm"
mnt=/mnt/disks/rg-data
work="$mnt/fineweb-pair"
exp=$(cd "$(dirname "$0")" && pwd)
shared="$exp/../stock_gpt2_sgdm_december_20261204"
exec 9>"$HOME/.fineweb-$arm-setup.lock"
flock -n 9 || { echo "Setup already active for $arm"; exit 0; }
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
run="$work/runs/$arm"
if [[ -f "$run/LAUNCH.json" ]]; then
  pid=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["supervisor_pid"])' "$run/LAUNCH.json")
  if [[ -r "/proc/$pid/cmdline" ]] && tr '\0' '\n' < "/proc/$pid/cmdline" | grep -Fx _supervise >/dev/null; then
    echo "$arm supervisor $pid active."; exit 0
  fi
fi
if ! command -v python3.11 >/dev/null; then
  python3 -m venv "$work/bootstrap" || { sudo apt-get update && sudo apt-get install -y python3-venv; python3 -m venv "$work/bootstrap"; }
  "$work/bootstrap/bin/pip" install 'uv==0.8.22'
  export UV_PYTHON_INSTALL_DIR="$work/python"
  "$work/bootstrap/bin/uv" python install 3.11
  export PATH="$(dirname "$("$work/bootstrap/bin/uv" python find --managed-python 3.11)"):$PATH"
fi
cd "$shared"
python3.11 -c 'from pathlib import Path; from run_speedrun import ensure_environment; import sys; ensure_environment(Path(sys.argv[1]))' "$work"
py="$work/venv-tpu-xla26/bin/python"
if [[ -f "$run/TRAINING_DONE" ]] && python3 -c 'import json,sys;sys.exit(not json.load(open(sys.argv[1])).get("full_training_recipe_completed"))' "$run/TRAINING_STATUS.json"; then
  echo "$arm completed the token budget. Checking the remaining spectral exports."
  exec "$py" metrics.py --run-dir "$run" --watch --keep-snapshots --threads 2 --retry-failed
fi
prepared=false
for attempt in 1 2 3; do
  if "$py" prepare_data.py --data-dir "$work/fineweb"; then prepared=true; break; fi
  sleep "$((attempt * 5))"
done
"$prepared" || { echo "Data preparation failed"; exit 1; }
resume=()
[[ ! -e "$run" ]] || resume=(--resume)
"$py" launch.py start --config "$exp/configs/$arm.json" --run-dir "$run" --data-dir "$work/fineweb" \
  --device tpu --tracking-threads 2 --drain-timeout 10800 --min-free-gib 80 "${resume[@]}"
