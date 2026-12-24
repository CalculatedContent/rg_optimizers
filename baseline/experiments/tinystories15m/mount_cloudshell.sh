#!/usr/bin/env bash
# Optional read-only Cloud Shell view of the persistent volume already on the TPU VM.
set -euo pipefail
target=${TINYSTORIES_LOCAL_MOUNT:-"$HOME/tpu-rg-data"}
action=${1:-help}
case "$action" in
  help|--help|-h)
    echo 'Usage: bash mount_cloudshell.sh mount|unmount|status'
    exit 0 ;;
  status) findmnt --mountpoint "$target"; exit ;;
  unmount)
    if mountpoint -q "$target"; then
      [[ "$(findmnt -nro FSTYPE --mountpoint "$target")" == fuse.sshfs &&
         "$(findmnt -nro SOURCE --mountpoint "$target")" == tpu-worker:/mnt/disks/rg-data ]] ||
        { echo "A different filesystem is mounted at $target" >&2; exit 1; }
      if command -v fusermount3 >/dev/null; then fusermount3 -u "$target"; else fusermount -u "$target"; fi
    fi
    exit ;;
  mount) ;;
  *) echo 'Use mount, unmount, or status.' >&2; exit 2 ;;
esac
if mountpoint -q "$target"; then findmnt --mountpoint "$target"; exit; fi
if ! command -v sshfs >/dev/null || [[ ! -c /dev/fuse || ! -w /dev/fuse ]]; then
  echo 'A local mount requires sshfs and a usable /dev/fuse in this Cloud Shell. Use cloud.sh status or gcloud compute tpus tpu-vm scp for files.' >&2
  exit 1
fi
node=${TPU_NAME:-wiki103-seed42-8}
project=${PROJECT:-tpu-builders-504820}
zone=${ZONE:-us-west4-a}
mkdir -p -- "$target"
if [[ -n "$(ls -A -- "$target")" ]]; then
  echo "Choose an empty TINYSTORIES_LOCAL_MOUNT directory: $target" >&2; exit 1
fi
# OpenSSH passes a subsystem request over the same authenticated connection.
# A short socket path also fits systems with the usual 108-byte socket limit.
socket_dir=$(mktemp -d)
socket="$socket_dir/s"
cleanup() {
  ssh -S "$socket" -O exit tpu-worker >/dev/null 2>&1 || true
  rm -f -- "$socket"; rmdir -- "$socket_dir" 2>/dev/null || true
}
trap cleanup EXIT
gcloud compute tpus tpu-vm ssh "$node" --project="$project" --zone="$zone" --worker=0 \
  --ssh-flag="-oControlMaster=auto" --ssh-flag="-oControlPath=$socket" \
  --ssh-flag="-oControlPersist=60" --command='mountpoint -q /mnt/disks/rg-data'
[[ -S "$socket" ]] || { echo 'The authenticated SSH control socket was unavailable.' >&2; exit 1; }
# Run in the foreground so the master lives exactly as long as the mount.
echo "Read-only TPU files at $target while this shell stays open. Ctrl-C unmounts."
sshfs -f -o "ssh_command=ssh -S $socket" -o ro,nodev,nosuid \
  tpu-worker:/mnt/disks/rg-data "$target"
