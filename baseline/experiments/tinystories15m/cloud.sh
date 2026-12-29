#!/usr/bin/env bash
# Run in Cloud Shell from the experiment checkout. Only "run" dispatches training.
set -euo pipefail
action=${1:-help}
case "$action" in
  mount|setup|run|status) shift ;;
  help|-h|--help) echo 'Usage: bash cloud.sh mount|setup|run [campaign options]|status'; exit 0 ;;
  *) echo "Unknown action: $action" >&2; exit 2 ;;
esac
if [[ "$action" != run && $# != 0 ]]; then echo "Unexpected arguments to $action" >&2; exit 2; fi
node=${TPU_NAME:-wiki103-seed42-8}
project=${PROJECT:-tpu-builders-504820}
zone=${ZONE:-us-west4-a}
flags=(--project="$project" --zone="$zone")
ssh_vm() { gcloud compute tpus tpu-vm ssh "$node" "${flags[@]}" --worker=0 --command="$1"; }
mnt=/mnt/disks/rg-data
work=$mnt/tinystories15m
if [[ "$action" == status ]]; then
  ssh_vm "if ! mountpoint -q $mnt; then echo 'TPU data volume is unmounted'; elif test -d $work; then
    df -h $work; if test -e $work/worker.lock && ! flock -n -s $work/worker.lock true; then echo 'Worker active'; else echo 'Worker idle'; fi
    cat $work/status 2>/dev/null || true; tail -n 10 $work/setup.log $work/campaign.log 2>/dev/null || true
  else echo 'TinyStories setup pending'; fi"
  exit
fi
# Only an already-attached read/write data disk on this running single-host slice is eligible.
metadata=$(gcloud compute tpus tpu-vm describe "$node" "${flags[@]}" --format=json)
selection=$(python3 -c '
import json,sys
node=json.load(sys.stdin)
if node.get("state") != "READY" or node.get("acceleratorType") != "v5litepod-8":
    sys.exit("Select a READY v5litepod-8 via TPU_NAME.")
attached=node.get("dataDisks") or []
wanted=sys.argv[1]
eligible=[d for d in attached if d.get("mode")=="READ_WRITE" and
          (not wanted or d["sourceDisk"].split("/")[-1]==wanted)]
if len(eligible)!=1:
    sys.exit("Select exactly one existing attached read/write data disk via TPU_DISK.")
print(eligible[0]["sourceDisk"].split("/")[-1],len(attached))
' "${TPU_DISK:-}" <<< "$metadata")
read -r disk count <<< "$selection"

exp=baseline/experiments/tinystories15m
shared=baseline/experiments/stock_gpt2_sgdm_december_20261204
root=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
sha=$(git -C "$root" rev-parse HEAD)
[[ "$sha" =~ ^[[:xdigit:]]{40}$ ]]
release=".tinystories15m-code/$sha"
if [[ "$action" == mount || "$action" == setup ]]; then
  tmp=$(mktemp -d)
  trap 'rm -rf -- "$tmp"' EXIT
  # Stage only source and configuration from this commit. Prior experiment results can be large.
  mapfile -t files < <(git -C "$root" ls-tree --name-only "$sha:$shared" |
    awk -v dir="$shared/" '/\.(py|txt)$/ { print dir $0 }')
  files+=("$shared/setup_tpu.sh" "$shared/scripts/live_campaign.py" "baseline/gpt2_small/muon_speedrun/runtime.py")
  git -C "$root" archive --format=tar.gz --output="$tmp/code.tgz" "$sha" "$exp" "${files[@]}"
  archive="tinystories-$sha-${tmp##*/}.tgz"
  gcloud compute tpus tpu-vm scp "${flags[@]}" --worker=0 "$tmp/code.tgz" "$node:~/$archive"
  # Each upload gets its own extraction directory. Installing the identical revision twice is safe.
  ssh_vm "set -e; mkdir -p ~/.tinystories15m-code; stage=\$(mktemp -d ~/.tinystories15m-code/.stage-XXXXXXXX); tar xzf ~/$archive -C \"\$stage\"; rm -f ~/$archive; if ! mv -T \"\$stage\" ~/$release 2>/dev/null; then test -f ~/$release/$exp/setup.sh; rm -rf -- \"\$stage\"; fi"
fi
printf -v selection_args '%q ' "$disk" "$count" "$sha"
if [[ "$action" == run ]]; then action=dispatch; fi
command="bash ~/$release/$exp/setup.sh $action $selection_args"
if (($#)); then printf -v extra '%q ' "$@"; command+="$extra"; fi
ssh_vm "$command"
