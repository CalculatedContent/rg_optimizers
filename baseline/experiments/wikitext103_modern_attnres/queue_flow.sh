#!/usr/bin/env bash
# Run in an authenticated Google Cloud Shell. First argument pins all shipped files.
set -Eeuo pipefail
revision=${1:?Supply the full experiment commit SHA}
action=${2:-start}
[[ "$revision" =~ ^[a-f0-9]{40}$ ]] || { echo 'Expected a 40-character commit SHA.' >&2; exit 2; }
project=${TPU_PROJECT:-tpu-builders-504820}
zone=us-west4-a
node=wiki103-attnres-flow-5d
disk=wiki103-seed42-data
flags=(--project="$project" --zone="$zone")
queue=(gcloud alpha compute tpus queued-resources)
disk_path="projects/$project/zones/$zone/disks/$disk"
base="https://raw.githubusercontent.com/CalculatedContent/rg_optimizers/$revision/baseline/experiments/wikitext103_modern_attnres"

show_status() {
  local state
  state=$("${queue[@]}" describe "$node" "${flags[@]}" --format='value(state.state)')
  echo "$node: $state"
  case "$state" in
    ACTIVE)
      gcloud compute tpus tpu-vm describe "$node" "${flags[@]}" \
        --format='yaml(acceleratorType,state,terminationTimestamp,dataDisks)'
      gcloud compute tpus tpu-vm ssh "$node" "${flags[@]}" --worker=0 \
        --command='if test -r /var/log/attnres-flow.log; then tail -30 /var/log/attnres-flow.log; else echo "Waiting for the boot script"; fi'
      ;;
    FAILED|SUSPENDED|SUSPENDING|DELETING)
      "${queue[@]}" describe "$node" "${flags[@]}" --format='yaml(state)'
      return 1;;
  esac
}
case "$action" in
  status) show_status; exit;;
  results)
    remote_dir="/mnt/disks/rg-data/wiki103-modern-attnres/runs/adamw-modern-attnres-b128-lr0.001-e50/correlation-flow/4776-21612-${revision:0:12}"
    archive="attnres-flow-${revision:0:12}.tar.gz"
    temp_archive=$(mktemp "./${archive}.XXXXXX")
    trap 'rm -f -- "$temp_archive"' EXIT
    gcloud compute tpus tpu-vm ssh "$node" "${flags[@]}" --worker=0 \
      --command="set -o pipefail; sudo -n tar -C '$remote_dir' -czf - manifest.json edges.csv sequences.csv | base64 -w0" \
      | base64 -d > "$temp_archive"
    tar -tzf "$temp_archive" | grep -Fx manifest.json >/dev/null
    mv "$temp_archive" "$archive"
    echo "Downloaded $archive"
    exit;;
  start) ;;
  *) echo "Usage: bash $0 COMMIT [start|status|results]" >&2; exit 2;;
esac

# List first so a permissions or API failure is never interpreted as a missing request.
names=$("${queue[@]}" list "${flags[@]}" --format='value(name)')
if awk -F/ -v n="$node" '$NF==n {seen=1} END{exit !seen}' <<<"$names"; then
  info=$("${queue[@]}" describe "$node" "${flags[@]}" --format=json)
  jq -e --arg rev "$revision" --arg disk "$disk_path" '
    .provisioningModel=="FLEX_START" and .runDuration.maxRunDuration=="432000s" and
    (.tpu.nodeSpec[0].node | .acceleratorType=="v5litepod-8" and
      .metadata["flow-revision"]==$rev and (.dataDisks|length)==1 and
      (.dataDisks[0].sourceDisk|endswith($disk)) and .dataDisks[0].mode=="READ_WRITE")
  ' <<<"$info" >/dev/null || { echo "Existing request $node has a different configuration. Inspect it before reusing the name." >&2; exit 1; }
  show_status
  exit
fi

disk_json=$(gcloud compute disks describe "$disk" "${flags[@]}" --format=json)
users=$(jq -r '.users[]?' <<<"$disk_json")
if [[ -n "$users" ]]; then
  printf 'Disk %s already has the following attachment(s):\n%s\n' "$disk" "$users" >&2
  exit 1
fi

bundle=$(mktemp -d)
trap 'rm -rf -- "$bundle"' EXIT
for file in setup_tpu.sh model.py flow_probe.py flow_worker.sh; do
  curl --fail --silent --show-error --location --retry 3 "$base/$file" -o "$bundle/$file"
done
# Embed the small code bundle so the job starts even after Cloud Shell disconnects.
tar -C "$bundle" -czf "$bundle/payload.tgz" setup_tpu.sh model.py flow_probe.py flow_worker.sh
boot="$bundle/startup.sh"
{
  echo '#!/usr/bin/env bash'
  echo 'set -Eeuo pipefail'
  echo 'exec >>/var/log/attnres-flow.log 2>&1'
  printf 'dir=/opt/attnres-flow/%s\n' "$revision"
  echo 'install -d -m 755 "$dir"'
  echo "base64 -d <<'FLOW_PAYLOAD' | tar --no-same-owner -C \"\$dir\" -xz"
  base64 "$bundle/payload.tgz"
  echo 'FLOW_PAYLOAD'
  echo 'exec bash "$dir/flow_worker.sh"'
} > "$boot"
bash -n "$boot"
"${queue[@]}" create "$node" "${flags[@]}" --node-id="$node" \
  --accelerator-type=v5litepod-8 --runtime-version=v2-alpha-tpuv5-lite \
  --provisioning-model=flex-start --max-run-duration=120h --async \
  --data-disk="source=$disk_path,mode=read-write" \
  --metadata="flow-revision=$revision" --metadata-from-file="startup-script=$boot"
echo "Request submitted for $node. Check with: bash $0 $revision status"
