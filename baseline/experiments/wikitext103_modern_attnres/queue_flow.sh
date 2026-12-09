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
  *) echo "Usage: bash $0 COMMIT [start|status|results] [recovery-vm ...]" >&2; exit 2;;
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

# A caller may name the read-only recovery VMs whose attachments it wants to release.
# An empty list preserves the normal behavior for a disk still in use.
release_recovery_disks() {
  local users=$1 disk_link=$2 vm url info attachment status device current attempt
  shift 2
  local -A allowed=() devices=() states=()
  local -a holders=()
  for vm in "$@"; do
    [[ "$vm" =~ ^attnres-recovery-[a-z0-9-]+$ ]] || { echo "Invalid recovery VM: $vm" >&2; return 1; }
    allowed[$vm]=1
  done
  # Validate every attachment before changing any guest mounts.
  while IFS= read -r url; do
    vm=${url##*/}
    if [[ ! "$vm" =~ ^attnres-recovery-[a-z0-9-]+$ || -z "${allowed[$vm]:-}" ]]; then
      printf 'Disk %s already has the following attachment(s):\n%s\n' "$disk" "$users" >&2
      return 1
    fi
    info=$(gcloud compute instances describe "$vm" "${flags[@]}" --format=json)
    attachment=$(jq -ce --arg vm_link "$url" --arg disk_link "$disk_link" '
      select(.selfLink==$vm_link) |
      [.disks[] | select(.source==$disk_link and .boot==false and .mode=="READ_ONLY")] |
      select(length==1) | .[0]' <<<"$info") || {
        echo "Could not verify a read-only data disk $disk on $vm" >&2; return 1;
      }
    device=$(jq -er '.deviceName' <<<"$attachment")
    [[ "$device" =~ ^[a-zA-Z0-9_-]+$ ]] || { echo "Invalid device name on $vm" >&2; return 1; }
    status=$(jq -er '.status' <<<"$info")
    case "$status" in
      RUNNING|TERMINATED) ;;
      *) echo "$vm is $status. Retry once its state settles." >&2; return 1;;
    esac
    holders+=("$vm")
    devices[$vm]=$device
    states[$vm]=$status
  done <<<"$users"
  for vm in "${holders[@]}"; do
    device=${devices[$vm]}
    if [[ "${states[$vm]}" == RUNNING ]]; then
      echo "Checking mounts on $vm ($device)"
      gcloud compute ssh "$vm" "${flags[@]}" --command="cd / && sudo -n python3 - '$device'" <<'PY_GUEST'
import json
import os
import stat
import subprocess
import sys

alias = "/dev/disk/by-id/google-" + sys.argv[1]
if not os.path.exists(alias) or not stat.S_ISBLK(os.stat(alias).st_mode):
    sys.exit("Could not identify the attached block device: " + alias)
device = os.path.realpath(alias)
numbers = set(subprocess.check_output(
    ["lsblk", "-nr", "-o", "MAJ:MIN", device], text=True).split())
if not numbers:
    sys.exit("No block device numbers found for " + device)

def mounts():
    info = subprocess.check_output(
        ["findmnt", "--json", "--list", "--output", "MAJ:MIN,TARGET"], text=True)
    return [row["target"] for row in json.loads(info)["filesystems"]
            if row["maj:min"] in numbers]

targets = mounts()
if "/" in targets:
    sys.exit("Device is mounted as the root filesystem")
for path in sorted(targets, key=len, reverse=True):
    actual = subprocess.check_output(
        ["findmnt", "-n", "-o", "MAJ:MIN", "--target", path], text=True).strip()
    if actual not in numbers:
        sys.exit("Another filesystem covers mount " + path)
    print("Unmounting " + path, flush=True)
    subprocess.run(["umount", "--", path], check=True)
if mounts():
    sys.exit("Recovery device still has mounted filesystems")
PY_GUEST
    fi
    echo "Releasing $disk from $vm"
    gcloud compute instances detach-disk "$vm" "${flags[@]}" --device-name="$device"
  done
  for attempt in {1..15}; do
    current=$(gcloud compute disks describe "$disk" "${flags[@]}" --format=json)
    if jq -e '(.users // []) | length==0' <<<"$current" >/dev/null; then
      echo "$disk is available for the TPU"
      return 0
    fi
    sleep 2
  done
  printf 'Disk %s still reports attachments:\n' "$disk" >&2
  jq -r '.users[]?' <<<"$current" >&2
  return 1
}

disk_json=$(gcloud compute disks describe "$disk" "${flags[@]}" --format=json)
users=$(jq -r '.users[]?' <<<"$disk_json")
if [[ -n "$users" ]]; then
  release_recovery_disks "$users" "$(jq -er '.selfLink' <<<"$disk_json")" "${@:3}"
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
