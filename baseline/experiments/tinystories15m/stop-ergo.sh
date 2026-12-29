#!/usr/bin/env bash
# Run from the signed-in Google Cloud Shell.
set -euo pipefail
node=ww-ergo-followup-72h
flags=(--account=charles@calculatedcontent.com --project=tpu-builders-504820 --zone=us-west4-a)
info=$(gcloud compute tpus tpu-vm describe "$node" "${flags[@]}" --format=json)
jq -e '.acceleratorType=="v5litepod-1" and (.dataDisks|length)==1' <<<"$info" >/dev/null
disk=$(jq -er '.dataDisks[0].sourceDisk | split("/") | last' <<<"$info")
queue=$(jq -r '.queuedResource // empty' <<<"$info")
if [[ -n "$queue" ]]; then
  spec=$(gcloud alpha compute tpus queued-resources describe "${queue##*/}" "${flags[@]}" --format=json)
  jq -e --arg n "$node" '(.tpu.nodeSpec|length)==1 and .tpu.nodeSpec[0].nodeId==$n and (.tpu.nodeSpec[0].multiNodeParams==null)' <<<"$spec" >/dev/null
fi
[[ "$disk" =~ ^[a-z0-9-]+$ ]]
gcloud compute tpus tpu-vm ssh "$node" "${flags[@]}" --worker=0 --command="bash -s -- $disk" <<'REMOTE'
set -euo pipefail
mnt=/mnt/disks/rg-data
mountpoint -q "$mnt"
dev="/dev/disk/by-id/google-$1"
[[ -b "$dev" ]] || dev=/dev/disk/by-id/google-persistent-disk-1
[[ -b "$dev" ]]
src=$(findmnt -nro SOURCE --mountpoint "$mnt")
tree=$(lsblk -snrpo NAME "$src")
grep -Fx "$(readlink -f "$dev")" <<<"$tree" >/dev/null
test -d "$mnt/ergo-results/ww-ergo-pr403/full-moe"
sync -f "$mnt"
REMOTE
echo "Verified and flushed ERGO results on persistent disk $disk."
if [[ -n "$queue" ]]; then
  echo "Releasing ERGO's queued VM and boot environment: $node"
  gcloud alpha compute tpus queued-resources delete "${queue##*/}" "${flags[@]}" --force
else
  gcloud compute tpus tpu-vm stop "$node" "${flags[@]}"
fi
gcloud compute disks describe "$disk" "${flags[@]}" --format='table(name,status)'
gcloud compute tpus tpu-vm list "${flags[@]}" --format='table(name.basename(),state)'
