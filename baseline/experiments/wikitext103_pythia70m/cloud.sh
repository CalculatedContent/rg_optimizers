#!/usr/bin/env bash
# Run in an authenticated Cloud Shell from the cloned experiment branch.
set -euo pipefail
action=${1:-plan}
project=tpu-builders-504820
account=charles@calculatedcontent.com
zone=us-west4-a
node=wiki103-seed42-8
disk=wiki103-seed42-data
flags=(--project="$project" --zone="$zone" --account="$account")
root=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
cd "$root"
exp=baseline/experiments/wikitext103_pythia70m
shared=baseline/experiments/stock_gpt2_sgdm_december_20261204
sha=$(git rev-parse HEAD)
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
verify_disk() {
  gcloud compute disks describe "$disk" "${flags[@]}" --format=json |
    jq -e '.labels.experiment=="wiki103-seed42"' >/dev/null
}
queue_arm() {
  local existing queues
  existing=$(gcloud compute disks list --account="$account" --project="$project" --zones="$zone" --filter="name=$disk" --format='value(name)')
  if [[ -z "$existing" ]]; then
    gcloud compute disks create "$disk" "${flags[@]}" --size=256GB --type=pd-balanced \
      --labels="experiment=wiki103-seed42"
  fi
  verify_disk
  queues=$(gcloud alpha compute tpus queued-resources list "${flags[@]}" --format=json)
  if jq -e --arg name "$node" 'any(.[]; (.name|split("/")|last)==$name)' <<<"$queues" >/dev/null; then
    echo "$node already requested."
  else
    gcloud alpha compute tpus queued-resources create "$node" "${flags[@]}" --node-id="$node" \
      --accelerator-type=v5litepod-8 --runtime-version=v2-alpha-tpuv5-lite \
      --provisioning-model=flex-start --max-run-duration=120h --async \
      --data-disk="source=projects/$project/zones/$zone/disks/$disk,mode=read-write"
  fi
}
ssh_node() {
  gcloud compute tpus tpu-vm ssh "$node" "${flags[@]}" --worker=0 --command="$1"
}
verify_node() {
  verify_disk
  gcloud compute tpus tpu-vm describe "$node" "${flags[@]}" --format=json |
    jq -e --arg disk "$disk" '.state=="READY" and .acceleratorType=="v5litepod-8" and
      (.dataDisks|length)==1 and (.dataDisks[0].sourceDisk|split("/")|last)==$disk and
      .dataDisks[0].mode=="READ_WRITE"' >/dev/null
}
start_arm() {
  verify_node
  # Send the exact committed code including its two model/data dependencies.
  git archive --format=tar.gz --output="$tmp/code.tgz" "$sha" "$exp" "$shared" \
    baseline/gpt2_small/muon_speedrun baseline/gpt2_small/speedrun30
  local remote="wiki103-$sha" archive="wiki103-$sha-${tmp##*/}.tgz"
  gcloud compute tpus tpu-vm scp "${flags[@]}" --worker=0 "$tmp/code.tgz" "$node:~/$archive"
  ssh_node "set -e; mkdir -p ~/$remote; tar xzf ~/$archive -C ~/$remote; rm ~/$archive; cd ~/$remote; nohup bash $exp/worker.sh $sha >> ~/wiki103-bootstrap.log 2>&1 </dev/null &"
  echo "Worker dispatched. Use bash $exp/cloud.sh status to check preflight and training."
}

state() {
  gcloud alpha compute tpus queued-resources describe "$node" "${flags[@]}" --format='value(state.state)'
}
case "$action" in
  plan) echo "$node $zone v5litepod-8 | $disk | seed 42 | AdamW and SGDM x batches 64,128,256";;
  start)
    queue_arm
    while true; do
      current=$(state)
      echo "$node $current"
      case "$current" in
        ACTIVE) break;;
        FAILED|SUSPENDED|SUSPENDING|DELETING) exit 1;;
      esac
      sleep 30
    done
    start_arm;;
  status)
    current=$(state)
    echo "$node $current"
    if [[ "$current" == ACTIVE ]]; then
      ssh_node 'tail -4 ~/wiki103-bootstrap.log 2>/dev/null || true; cd /mnt/disks/rg-data/wiki103-seed42 || exit 0; df -h .; cat status; tail -8 setup.log; if test -f comparison.csv; then cat comparison.csv; fi'
    fi;;
  *) echo "Usage: $0 plan|start|status" >&2; exit 2;;
esac
