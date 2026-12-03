#!/usr/bin/env bash
# Run on a single TPU VM with an already-attached, formatted data disk.
set -euo pipefail

data_mount=${DATA_MOUNT:-/mnt/disks/rg-data}
data_device=${DATA_DEVICE:-}
if (( $# % 2 != 0 )); then
    echo "Usage: bash setup.sh [additional-device additional-mountpoint]..." >&2
    exit 2
fi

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
        if [[ ! -b $device ]]; then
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

if [[ -z $data_device ]] && ! mountpoint -q "$data_mount"; then
    data_device=/dev/disk/by-id/google-rg-data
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
mkdir -p "$results/ww-ergo-pr403"

export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null; then
    curl -fsSL --retry 3 https://astral.sh/uv/install.sh | env UV_UNMANAGED_INSTALL="$HOME/.local/bin" sh
fi
UV_PYTHON_BIN_DIR="$HOME/.local/bin" uv python install 3.11
python_bin="$HOME/.local/bin/python3.11"
uv pip install --python "$python_bin" --prefix "$HOME/.local" --torch-backend cpu \
    'torch==2.15.0+cpu' 'torch_tpu==0.3.0' 'libtpu==0.0.54' \
    'weightwatcher @ git+https://github.com/CalculatedContent/WeightWatcher.git@3a94743b2c14f70b9b0aa7f8f62ef7a0c930f707'

"$python_bin" - <<'PY'
import sys
import numpy as np
from weightwatcher import RMT_Util as rmt

if getattr(rmt._tpu_device, "type", None) != "tpu":
    raise SystemExit("WeightWatcher could not select a TorchTPU device.")
matrix = np.array([[0, 0, 3], [2, 0, 0]], dtype=np.float32)
s = rmt.svd_vals(matrix, method="fast")
np.testing.assert_allclose(s, [3, 2], atol=1e-5)
print(f"Python {sys.version.split()[0]} | WeightWatcher SVD on {rmt._tpu_device}: {s}")
PY
