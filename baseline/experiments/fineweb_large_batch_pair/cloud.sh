#!/usr/bin/env bash
# Run on Cloud Shell from the experiment checkout.
set -euo pipefail
action=${1:-plan}
case "$action" in plan|queue|start|status|publish) ;; *) echo "Usage: $0 plan|queue|start|status|publish [adamw|sgdm]" >&2; exit 2;; esac
arms=(adamw sgdm)
if [[ $# -gt 1 ]]; then
  case "$2" in adamw|sgdm) arms=("$2");; *) exit 2;; esac
fi
project=tpu-builders-504820
zone=us-west4-a
flags=(--project="$project" --zone="$zone")
root=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
cd "$root"
exp=baseline/experiments/fineweb_large_batch_pair
shared=baseline/experiments/stock_gpt2_sgdm_december_20261204
sha=$(git rev-parse HEAD)
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT

verify_disk() {
  gcloud compute disks describe "$disk" "${flags[@]}" --format=json |
    jq -e --arg arm "$arm" '.labels.experiment=="fineweb-pair-1206" and .labels.optimizer==$arm' >/dev/null
}
queue_arm() {
  local existing queues
  existing=$(gcloud compute disks list --project="$project" --zones="$zone" --filter="name=$disk" --format='value(name)')
  if [[ -z "$existing" ]]; then
    gcloud compute disks create "$disk" "${flags[@]}" --size=256GB --type=pd-balanced \
      --labels="experiment=fineweb-pair-1206,optimizer=$arm"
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
  local remote="fineweb-pair-$sha" archive="fineweb-pair-$sha-${tmp##*/}.tgz"
  gcloud compute tpus tpu-vm scp "${flags[@]}" --worker=0 "$tmp/code.tgz" "$node:~/$archive"
  ssh_node "set -e; mkdir -p ~/$remote; tar xzf ~/$archive -C ~/$remote; rm ~/$archive; cd ~/$remote; nohup bash $exp/worker.sh $arm $sha >> ~/fineweb-$arm-setup.log 2>&1 </dev/null &"
  echo "$arm setup dispatched. Use 'bash $exp/cloud.sh status $arm' for preflight and training progress."
}
publish_arm() {
  verify_node
  # Copy only measurements. The shared writer lock keeps the CSV generation consistent.
  local arc="fineweb-export-$arm-${tmp##*/}.tgz" work=/mnt/disks/rg-data/fineweb-pair
  local dir="$tmp/$arm"
  mkdir "$dir"
  ssh_node "set -e; test \"\$(cat $work/source-sha)\" = '$sha'; cd $work/runs/$arm; bash ~/fineweb-pair-$sha/$exp/export.sh \"\$HOME/$arc\""
  gcloud compute tpus tpu-vm scp "${flags[@]}" --worker=0 "$node:~/$arc" "$dir/export.tgz"
  ssh_node "rm -f ~/$arc"
  tar xzf "$dir/export.tgz" -C "$dir"
  local args=(--repo CalculatedContent/rg_optimizers --branch fineweb-large-batch-results-20261206
      --prefix "$exp/results/pair-20261206" --source-sha "$sha" --campaign-id pair-20261206)
  python3 "$shared/publish_metrics.py" preflight "${args[@]}" >/dev/null
  local final=()
  if jq -e '.full_training_recipe_completed==true' "$dir/TRAINING_STATUS.json" >/dev/null &&
     jq -e '.complete==true' "$dir/TRACKING_STATUS.json" >/dev/null; then final=(--final); fi
  python3 "$shared/publish_metrics.py" once "${args[@]}" --run-dir "$dir" --run-key "$arm" "${final[@]}"
}
# Each arm runs in its own shell with errexit intact, so failure on one does not hide the other.
rc=0
for arm in "${arms[@]}"; do
  node="fw-$arm-1206"
  disk="$node-data"
  set +e
  (
    set -e
    case "$action" in
      plan) echo "$node | $zone | v5litepod-8 | $disk | seed 42 | 10,255,073,280 tokens";;
      queue) queue_arm;;
      start) start_arm;;
      status)
        state=$(gcloud alpha compute tpus queued-resources describe "$node" "${flags[@]}" --format='value(state.state)')
        echo "$node: $state"
        if [[ "$state" == ACTIVE ]]; then
          ssh_node "tail -8 ~/fineweb-$arm-setup.log 2>/dev/null || true; cd /mnt/disks/rg-data/fineweb-pair/runs/$arm || exit 0; for f in TRAINING_STATUS.json TRACKING_STATUS.json; do test ! -f \"\$f\" || cat \"\$f\"; done; tail -1 metrics.jsonl 2>/dev/null || true"
        fi;;
      publish) publish_arm;;
    esac
  )
  result=$?
  set -e
  if ((result != 0)); then echo "$action failed for $arm" >&2; rc=1; fi
done
exit "$rc"
