#!/usr/bin/env bash
# Run in Google Cloud Shell. Supply a replacement TPU node name as argument 1.
set -euo pipefail
node=${1:-nanogpt-sgdm-dec-8}
disk=ww-continuous8-pilot-20261002-s1337-data
flags=(--project=tpu-builders-504820 --zone=us-west4-a)
gcloud compute tpus tpu-vm describe "$node" "${flags[@]}" --format=json |
  jq -e --arg disk "$disk" '[.dataDisks[]? | (.sourceDisk // .source // "") | split("/")[-1]] == [$disk]' >/dev/null ||
  { echo "Attach $disk as the sole data disk on $node in us-west4-a before recovery." >&2; exit 1; }

gcloud compute tpus tpu-vm ssh "$node" "${flags[@]}" --worker=0 \
  --command="sudo bash -s -- '$disk'" <<'WORKER'
set -euo pipefail
mnt=/mnt/disks/rg-data
dev="/dev/disk/by-id/google-$1"
[[ -b "$dev" ]] || dev=/dev/disk/by-id/google-persistent-disk-1
[[ -b "$dev" ]] || { lsblk -f; exit 1; }
rootdev=$(findmnt -nro SOURCE /)
if lsblk -snrpo NAME "$rootdev" | grep -Fx "$(readlink -f "$dev")" >/dev/null; then
  echo "Resolved device belongs to the boot filesystem." >&2; exit 1
fi
mapfile -t fs < <(lsblk -nrpo NAME,FSTYPE "$dev" | awk '$2=="ext4" || $2=="xfs" {print $1}')
(( ${#fs[@]} == 1 )) || { lsblk -f "$dev"; exit 1; }
mkdir -p "$mnt"
mountpoint -q "$mnt" || mount -- "${fs[0]}" "$mnt"
[[ "$(findmnt -nro MAJ:MIN --mountpoint "$mnt")" == "$(lsblk -dnro MAJ:MIN "${fs[0]}" | xargs)" ]] ||
  { echo "Unexpected filesystem at $mnt." >&2; exit 1; }
echo "Verified $1 on $(hostname)"
df -h "$mnt"
WORKER
