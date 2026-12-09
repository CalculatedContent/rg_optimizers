#!/usr/bin/env bash
# Run in Cloud Shell from a checkout of the overnight experiment branch.
set -Eeuo pipefail
action=${1:-plan}
mode=${2:-hybrid}
hours=${OVERNIGHT_HOURS:-8}
[[ $hours =~ ^[1-9][0-9]*$ ]] || { echo "OVERNIGHT_HOURS must be a positive whole number." >&2; exit 2; }
case "$action" in plan|status|verify|start|resume|pause) ;; *) echo "Usage: $0 {plan|status|verify|start|resume|pause} [hybrid|gated|full]" >&2; exit 2;; esac
case "$mode" in hybrid|gated|full) ;; *) echo "Unknown residual mode: $mode" >&2; exit 2;; esac
root=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
exp=baseline/experiments/wikitext103_modern_attnres
project=${TPU_PROJECT:-tpu-builders-504820}
zone=${TPU_ZONE:-us-west4-a}
node=${TPU_NAME:-wiki103-seed42-8}
if [[ $action == plan ]]; then
  echo "Existing TPU VM: $project/$zone/$node"
  exec bash "$root/$exp/overnight_tpu.sh" plan "$mode"
fi
flags=(--project="$project" --zone="$zone")
# Use gcloud's active user / SSH identity. Do not provision or replace machines.
gcloud compute tpus tpu-vm describe "$node" "${flags[@]}" --format=json |
  python3 -c '
import json, sys
vm = json.load(sys.stdin)
if vm.get("state") != "READY" or vm.get("acceleratorType") != "v5litepod-8":
    sys.exit("Expected a READY v5litepod-8. Found state={}, acceleratorType={}.".format(vm.get("state"), vm.get("acceleratorType")))
'
cd "$root"
sha=$(git rev-parse HEAD)
source_dirs=("$exp" baseline/experiments/wikitext103_pythia70m
             baseline/experiments/stock_gpt2_sgdm_december_20261204
             baseline/gpt2_small/muon_speedrun baseline/gpt2_small/speedrun30)
# Deploy just the committed runtime sources. No checkpoint, token data or Git history is transferred.
mapfile -t sources < <(git ls-tree -r --name-only "$sha" -- "${source_dirs[@]}" |
  awk '/[.](sh|py|txt|json)$/ && !/\/(results|tests|notebooks)\//')
git cat-file -e "$sha:$exp/overnight_tpu.sh"
remote="wiki103-overnight-code/$sha"
ssh_vm() { gcloud compute tpus tpu-vm ssh "$node" "${flags[@]}" --worker=0 --command="$1"; }
if ! ssh_vm "test -f ~/$remote/.unpacked"; then
  tmp=$(mktemp -d)
  trap 'rm -rf -- "$tmp"' EXIT
  archive="wiki103-29m-$sha-${tmp##*/}.tgz"
  git archive --format=tar.gz --output="$tmp/$archive" "$sha" "${sources[@]}"
  gcloud compute tpus tpu-vm scp "$tmp/$archive" "$node:~/$archive" "${flags[@]}" --worker=0
  # Concurrent copies publish a complete tree or reuse the copy installed first.
  ssh_vm "set -eu; mkdir -p ~/wiki103-overnight-code; cd ~/wiki103-overnight-code; staging=\$(mktemp -d unpack.XXXXXXXX); trap 'rm -rf -- \"\$staging\"; rm -f ~/$archive' EXIT; tar -xzf ~/$archive -C \"\$staging\"; touch \"\$staging/.unpacked\"; mv -T \"\$staging\" $sha 2>/dev/null || test -f $sha/.unpacked"
fi
ssh_vm "OVERNIGHT_HOURS=$hours OVERNIGHT_SOURCE_REV=$sha bash ~/$remote/$exp/overnight_tpu.sh $action $mode"
