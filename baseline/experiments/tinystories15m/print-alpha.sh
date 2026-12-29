#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
file=nanogpt-confidence-alpha-vs-ppl.csv
out="$HOME/$file"
work=/mnt/disks/rg-data/gpt2small/stock_gpt2_sgdm_december_20261204
campaign="$work/campaigns/sgdm-december-grid-v2"
shopt -s nullglob
archives=("$HOME"/nanogpt-export-*/nanogpt-results.tgz)
if [[ ${#archives[@]} -gt 0 && ${1:-} != live ]]; then
  arc=${archives[-1]}
  (cd "$(dirname "$arc")" && sha256sum -c SHA256SUMS >&2)
  python3 "$here/alpha_vs_ppl.py" "$arc" "$out"
  exit
fi
node=nanogpt-sgdm-dec-8
flags=(--project=tpu-builders-504820 --zone=us-west4-a --account=charles@calculatedcontent.com --worker=0)
gcloud compute tpus tpu-vm ssh "$node" "${flags[@]}" --command="mountpoint -q /mnt/disks/rg-data && python3 - '$campaign' '$campaign/$file' >/dev/null" < "$here/alpha_vs_ppl.py"
temp=$(mktemp "$HOME/.nanogpt-alpha.XXXXXX")
trap 'rm -f "$temp"' EXIT
gcloud compute tpus tpu-vm scp "$node:$campaign/$file" "$temp" "${flags[@]}"
mv "$temp" "$out"
echo "Cloud Shell copy: $out" >&2
cat "$out"
