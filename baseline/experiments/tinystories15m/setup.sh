#!/usr/bin/env bash
# On the existing TPU worker. Cloud Shell supplies the independently verified disk identity.
set -euo pipefail
action=${1:-help}
case "$action" in
  mount|setup|run|dispatch) shift ;;
  help|-h|--help) echo 'Use cloud.sh mount, setup, run, or status from Cloud Shell.'; exit 0 ;;
  *) echo "Unknown worker action: $action" >&2; exit 2 ;;
esac
disk=${1:?existing attached disk name}
disk_count=${2:?number of attached data disks}
sha=${3:?source revision}
shift 3
[[ "$disk" =~ ^[a-z][a-z0-9-]*$ && "$disk_count" =~ ^[1-9][0-9]*$ && "$sha" =~ ^[0-9a-f]{40}$ ]]
mnt=/mnt/disks/rg-data
work=$mnt/tinystories15m
exp=$(cd "$(dirname "$0")" && pwd)
shared=$exp/../stock_gpt2_sgdm_december_20261204
die() { echo "$*" >&2; exit 1; }

mount_existing() {
  local dev=/dev/disk/by-id/google-$disk boot own source
  if [[ ! -b "$dev" && "$disk_count" == 1 ]]; then dev=/dev/disk/by-id/google-persistent-disk-1; fi
  [[ -b "$dev" ]] || die "No existing block device matched the attached disk $disk."
  dev=$(readlink -f -- "$dev")
  [[ "$(lsblk -dnro TYPE "$dev")" == disk ]] || die "Expected a whole attached data disk."
  boot=$(findmnt -nro SOURCE /)
  local boot_chain
  boot_chain=$(lsblk -snrpo NAME "$boot") || die 'Cannot identify boot disk.'
  if grep -Fxq "$dev" <<< "$boot_chain"; then die "Selected disk is the boot disk."; fi
  # Accept either a whole-disk filesystem or one existing ext4 partition. Never initialize media.
  local -a candidates
  mapfile -t candidates < <(sudo -n lsblk -nrpo NAME,FSTYPE "$dev" | awk '$2=="ext4" {print $1}')
  (( ${#candidates[@]} == 1 )) || die "Expected exactly one existing ext4 filesystem on $disk."
  source=${candidates[0]}
  own=$(lsblk -dnro MAJ:MIN "$source" | xargs)
  if ! mountpoint -q "$mnt"; then
    [[ -z "$(lsblk -dnro MOUNTPOINT "$source" | xargs)" ]] || die "$source is already mounted elsewhere."
    sudo -n mkdir -p "$mnt"
    [[ -z "$(ls -A -- "$mnt")" ]] || die "$mnt contains files on the boot volume."
    sudo -n mount -t ext4 "$source" "$mnt"
  fi
  [[ "$(findmnt -nro MAJ:MIN --mountpoint "$mnt")" == "$own" ]] || die "Mount $mnt does not match $disk."
  case ",$(findmnt -nro OPTIONS --mountpoint "$mnt")," in *,rw,*) ;; *) die "Mount $mnt is read-only." ;; esac
  df -h "$mnt"
}
mount_existing
if [[ "$action" == mount ]]; then exit 0; fi
if [[ ! -d "$work" ]]; then sudo -n install -d -o "$(id -u)" -g "$(id -g)" "$work"; fi
[[ -w "$work" ]] || die "$work is not writable."
if [[ "$action" == dispatch ]]; then
  [[ -f "$work/setup-sha" && "$(cat "$work/setup-sha")" == "$sha" ]] ||
    die 'Run cloud.sh setup for this revision before starting training.'
  # Take the lock synchronously and hand its open descriptor to the detached process.
  exec 9>>"$work/worker.lock"
  flock -n 9 || die "A TinyStories setup or campaign is already active. Use cloud.sh status."
  TINYSTORIES_LOCK_HELD=1 nohup bash "$exp/setup.sh" run "$disk" "$disk_count" "$sha" "$@" \
    >>"$work/campaign.log" 2>&1 </dev/null &
  echo "Dispatched TinyStories worker PID $!. Check cloud.sh status for training progress."
  exit
fi
if [[ "${TINYSTORIES_LOCK_HELD:-0}" != 1 ]]; then
  exec 9>>"$work/worker.lock"
  flock -n 9 || die "A TinyStories setup or campaign is already active. Use cloud.sh status."
fi
status() { printf '%s  %s\n' "$(date -u +%FT%TZ)" "$*" > "$work/status.tmp"; mv -f "$work/status.tmp" "$work/status"; }
finish() {
  local code=$?
  if ((code)); then status "FAILED ($code) during $action. See the worker log."; fi
}
trap finish EXIT
# Another optimizer campaign may temporarily release libtpu between two arms.
# Check both device ownership and the known multi-arm supervisors.
wait_for_tpu() {
  local -a devices
  shopt -s nullglob
  devices=(/dev/accel[0-9]* /dev/vfio/[0-9]*)
  (( ${#devices[@]} > 0 )) || die 'No TPU accelerator device nodes found.'
  command -v fuser >/dev/null || die 'Install psmisc (fuser) to inspect accelerator ownership.'
  # Verify privilege separately: fuser also exits 1 when no device is open.
  sudo -n true || die 'Read-only TPU process checks require passwordless sudo on this VM.'
  while pgrep -f '(wikitext103_pythia70m/worker\.sh|/campaign\.py (start|resume)|scripts/restart_sgdm\.py|/run_ergo[^ ]*\.py|fineweb[^ ]*/worker\.sh)' >/dev/null ||
        sudo -n fuser "${devices[@]}" >/dev/null 2>&1; do
    status "Waiting for the existing TPU workload before $action"
    sleep 30
  done
}

unset PYTHONHOME PYTHONPATH PYTHONUSERBASE
export PYTHONNOUSERSITE=1 PJRT_DEVICE=TPU HF_HOME="$work/huggingface"
export UV_PYTHON_INSTALL_DIR="$work/python-tools/cpython"
trainpy="$work/venv-tpu-xla26/bin/python"
wwpy="$work/venv-ww-native/bin/python"
if [[ "$action" == setup ]]; then
  exec > >(tee -a "$work/setup.log") 2>&1
  status 'Preparing the TPU software environments'
  wait_for_tpu
  # Reuse the shared native 3.12 installer. It pins the PR 403 WeightWatcher commit
  # and verifies a known SVD on the actual TPU before returning.
  SGDM_WORK_DIR="$work" SGDM_MOUNT_ROOT="$mnt" bash "$shared/setup_tpu.sh" install
  uv="$work/python-tools/bin/uv"
  "$uv" python install 3.11
  py=$("$uv" python find --managed-python 3.11)
  export PATH="$(dirname "$py"):$PATH"
  (cd "$shared" && "$py" -c 'from pathlib import Path; import sys; from run_speedrun import ensure_environment; ensure_environment(Path(sys.argv[1]))' "$work")
  "$trainpy" -m pip install 'sentencepiece==0.2.1'
  "$trainpy" -m pip check
  "$trainpy" - <<'PY'
import torch_xla.runtime as xr
xr.use_spmd()
chips = (xr.global_runtime_device_count(), xr.addressable_runtime_device_count())
if chips != (8, 8):
    raise RuntimeError(f"Expected eight global and addressable TPU chips, saw {chips}")
print("TPU verified: eight global chips, eight addressable chips", flush=True)
PY
  status 'Preparing TinyStories token streams'
  "$trainpy" -u "$exp/prepare.py" --data-dir "$work/data"
  echo "$sha" > "$work/setup-sha.tmp"
  mv -f "$work/setup-sha.tmp" "$work/setup-sha"
  status 'Setup complete. Use cloud.sh run to start the campaign.'
else
  [[ -f "$work/setup-sha" && "$(cat "$work/setup-sha")" == "$sha" ]] || die 'Run cloud.sh setup for this revision first.'
  wait_for_tpu
  status 'Running the TinyStories campaign'
  "$trainpy" -u "$exp/campaign.py" --work "$work" --ww-python "$wwpy" "$@"
  status 'Campaign complete'
fi
