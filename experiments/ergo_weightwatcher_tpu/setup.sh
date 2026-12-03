#!/usr/bin/env bash
# Run on the ERGO TPU VM. Reuse the pilot's persistent disk and filesystem.
set -euo pipefail

data_mount=${DATA_MOUNT:-/mnt/disks/rg-data}
data_device=${DATA_DEVICE:-}
disk_name=${RG_DATA_DISK:-ww-ergo-1day-work}
project=${TPU_PROJECT:-tpu-builders-504820}
zone=${TPU_ZONE:-us-west4-a}
node=${TPU_NAME:-ww-ergo-followup-72h}
if (( $# % 2 != 0 )); then
    echo "Usage: bash setup.sh [additional-device additional-mountpoint]..." >&2
    exit 2
fi

attachment_state() {
    # Return "absent" or the number of data disks on this single-worker TPU.
    local info
    info=$(gcloud alpha compute tpus tpu-vm describe "$node" --project="$project" --zone="$zone" --format=json) || return 1
    python3 -c '
import json, sys
node = json.load(sys.stdin)
source, ips = sys.argv[1:]
if not any(ep.get("ipAddress") in ips.split() for ep in node.get("networkEndpoints", [])):
    sys.exit("The requested TPU node does not match this VM. Check TPU_NAME, TPU_PROJECT and TPU_ZONE.")
disks = node.get("dataDisks", [])
for disk in disks:
    path = disk.get("sourceDisk") or disk.get("source", "")
    if path == source or path.endswith("/" + source):
        if disk.get("mode") == "READ_ONLY":
            sys.exit("The ERGO disk is attached read-only.")
        print(len(disks))
        break
else:
    print("absent")
' "projects/$project/zones/$zone/disks/$disk_name" "$(hostname -I)" <<<"$info"
}

resolve_data_device() {
    local named=/dev/disk/by-id/google-$disk_name state root_source root_disk before="" i
    local -a candidates
    state=$(attachment_state) || return 1
    if [[ $state == absent ]]; then
        before=$(lsblk -dnrpo NAME,TYPE) || return 1
        echo "Attaching existing disk $disk_name to $node in $zone ..." >&2
        if ! gcloud alpha compute tpus tpu-vm attach-disk "$node" --disk="$disk_name" \
                --project="$project" --zone="$zone" --mode=read-write >&2; then
            # An overlapping invocation may have attached it in the meantime.
            state=$(attachment_state) || return 1
            [[ $state != absent ]] || return 1
        fi
    fi
    # TPU guests can expose a generic disk name. Only infer it when exactly one
    # cloud data disk and one guest disk besides the root disk can be identified.
    root_source=$(findmnt -enro SOURCE /) || return 1
    root_disk=$(lsblk -snrpo NAME,TYPE "$root_source" | awk '$2=="disk" {print $1}') || return 1
    for ((i=0; i<60; i++)); do
        if [[ $state == absent ]]; then
            state=$(attachment_state) || return 1
        fi
        if [[ -b $named ]]; then
            echo "$named"
            return
        fi
        if [[ $state == 1 && -n $root_disk && $root_disk != *$'\n'* ]]; then
            mapfile -t candidates < <(lsblk -dnrpo NAME,TYPE | awk -v root="$root_disk" -v old="$before" '
                $2=="disk" && $1!=root && !index("\n" old "\n", "\n" $0 "\n") {print $1}')
            if (( ${#candidates[@]} == 1 )); then
                echo "${candidates[0]}"
                return
            fi
        fi
        sleep 2
    done
    echo "Attached $disk_name, but could not identify its guest device. Inspect lsblk and set DATA_DEVICE." >&2
    lsblk -o NAME,SIZE,FSTYPE,MOUNTPOINTS >&2
    return 1
}

mount_existing() {
    local device=$1 target=$2
    if [[ $target != /* ]]; then
        echo "Expected an absolute mount point: $target" >&2
        return 1
    fi
    if mountpoint -q "$target"; then
        if [[ -n $device ]]; then
            local mounted_id requested_id
            mounted_id=$(findmnt -n -o MAJ:MIN --mountpoint "$target")
            requested_id=$(lsblk -dnro MAJ:MIN "$device")
            if [[ $mounted_id != "$requested_id" ]]; then
                echo "$target is mounted from a different device than $device" >&2
                return 1
            fi
        fi
    else
        if [[ -z $device ]] || ! lsblk -dn "$device" >/dev/null 2>&1; then
            echo "Select the existing formatted data volume with DATA_DEVICE=/dev/... ." >&2
            lsblk -o NAME,SIZE,FSTYPE,LABEL,MOUNTPOINTS >&2
            return 1
        fi
        if [[ -z $(sudo blkid -o value -s TYPE "$device") ]]; then
            echo "No filesystem found on $device" >&2
            return 1
        fi
        sudo mkdir -p "$target"
        if [[ -n $(find "$target" -mindepth 1 -maxdepth 1 -print -quit) ]]; then
            echo "Refusing to cover files already present in $target" >&2
            return 1
        fi
        sudo mount "$device" "$target"
    fi
    findmnt --mountpoint "$target" -o SOURCE,TARGET,FSTYPE,OPTIONS
}

if [[ -z $data_device && -b /dev/disk/by-id/google-$disk_name ]]; then
    data_device=/dev/disk/by-id/google-$disk_name
elif [[ -z $data_device ]] && ! mountpoint -q "$data_mount"; then
    data_device=$(resolve_data_device)
fi
mount_existing "$data_device" "$data_mount"
while (( $# )); do
    mount_existing "$1" "$2"
    shift 2
done

results="$data_mount/ergo-results"
if [[ ! -d $results ]]; then
    sudo install -d -o "$(id -u)" -g "$(id -g)" "$results"
fi
mkdir -p "$results/ww-ergo-pr403/full-moe"

export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null; then
    curl -fsSL --retry 3 https://astral.sh/uv/install.sh | env UV_UNMANAGED_INSTALL="$HOME/.local/bin" sh
fi
UV_PYTHON_BIN_DIR="$HOME/.local/bin" uv python install 3.11
python_bin="$HOME/.local/bin/python3.11"
uv pip install --python "$python_bin" --prefix "$HOME/.local" --torch-backend cpu \
    'torch==2.15.0+cpu' 'torch_tpu==0.3.0' 'libtpu==0.0.54' \
    'weightwatcher @ git+https://github.com/CalculatedContent/WeightWatcher.git@6281edf7210060a3e0d3686b3f19b54801e3a728'

"$python_bin" - <<'PY'
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from safetensors.numpy import save_file
from weightwatcher import WeightWatcher
from weightwatcher import RMT_Util as rmt

if getattr(rmt._tpu_device, "type", None) != "tpu":
    raise SystemExit("WeightWatcher could not select a TorchTPU device.")
matrix = np.array([[0, 0, 3], [2, 0, 0]], dtype=np.float32)
s = rmt.svd_vals(matrix, method="fast")
np.testing.assert_allclose(s, [3, 2], atol=1e-5)
print(f"Python {sys.version.split()[0]} | WeightWatcher SVD on {rmt._tpu_device}: {s}")
with TemporaryDirectory() as folder:
    key = "layers.1.feed_forward.down_proj"
    save_file({key: np.zeros((2, 64, 96), dtype=np.float32)}, str(Path(folder) / "model.safetensors"))
    layers = WeightWatcher(model=folder).describe(include_moe_experts=True)
    assert layers.name.tolist() == [f"{key}.expert_000", f"{key}.expert_001"], layers
    print("WeightWatcher discovered both packed MoE expert projections.")
PY
