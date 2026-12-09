#!/usr/bin/env bash
set -euo pipefail

action=${1:-plan}
case "$action" in plan|install|start|resume|status|verify|single|grid) ;; *) echo 'Usage: setup_tpu.sh [plan|install|start|resume|status|verify|single|grid]' >&2; exit 2 ;; esac
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
mount_root=${SGDM_MOUNT_ROOT:-/mnt/disks/rg-data}
work_dir=${SGDM_WORK_DIR:-$mount_root/gpt2small/stock_gpt2_sgdm_december_20261204}
if [[ "$action" == single || "$action" == grid ]]; then
  if [[ "${2:-start}" == plan && $# == 2 ]]; then
    exec "${PYTHON:-python3}" "$script_dir/scripts/restart_sgdm.py" "$action" plan "$work_dir"
  fi
  if (( $# > 2 )) || [[ "${2:-start}" != start && "${2:-start}" != status ]]; then
    echo "Usage: setup_tpu.sh $action [start|plan|status]" >&2
    exit 2
  fi
  unset PYTHONPATH PYTHONHOME PYTHONUSERBASE
  export PYTHONNOUSERSITE=1
  exec "$work_dir/venv-tpu-xla26/bin/python" -u "$script_dir/scripts/restart_sgdm.py" "$action" "${2:-start}" "$work_dir"
fi
args=(--work-dir "$work_dir")
if [[ "$action" == verify ]]; then
  exec "${PYTHON:-python3}" "$script_dir/scripts/live_campaign.py" verify "$work_dir" "$mount_root" "${@:2}"
fi
if (( $# > 1 )); then
  if [[ $# == 2 && ( "$action" == plan || "$action" == start ) && "$2" == --publish ]]; then
    args+=(--publish)
  else
    echo "Use --publish only with plan or start." >&2
    exit 2
  fi
fi

if [[ "$action" == start || "$action" == resume || "$action" == install ]]; then
  case "$(realpath -m -- "$work_dir")/" in
    "$(realpath -e -- "$mount_root")/"*) ;;
    *) echo "Campaign work directory must be on the mounted data volume." >&2; exit 1 ;;
  esac
  if ! mountpoint -q -- "$mount_root"; then
    echo "Mount the persistent data disk at $mount_root before starting or resuming." >&2
    exit 1
  fi
fi
if [[ "$action" == start || "$action" == resume || "$action" == install ]]; then
  mkdir -p "$work_dir"
  exec 9>"$work_dir/campaign-start.lock"
  flock -n 9 || { echo "Another launch is already in progress in $work_dir."; exit 0; }
fi
if [[ "$action" == start || "$action" == resume || "$action" == status || "$action" == install ]]; then
  live=$("${PYTHON:-python3}" "$script_dir/scripts/live_campaign.py" find "$work_dir")
  if [[ -n "$live" ]]; then
    read -r campaign_id owner <<< "$live"
    if [[ "$action" == install ]]; then
      echo "Campaign $campaign_id is using this TPU. Run verify to inspect its installed environment." >&2
      exit 1
    fi
    args+=(--campaign-id "$campaign_id")
    if [[ "$action" != resume || "$owner" == campaign ]]; then
      echo "Using live campaign $campaign_id." >&2
      action=status
    fi
  fi
fi
if [[ "$action" == install || "$action" == start ]]; then
  # Preflight the actual work volume before downloading packages.
  min_free_gib=100
  if [[ "$action" == install ]]; then min_free_gib=${SGDM_INSTALL_MIN_FREE_GIB:-100}; fi
  "${PYTHON:-python3}" - "$script_dir" "$work_dir" "$min_free_gib" <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from preflight import check_output
minimum = int(sys.argv[3])
if minimum <= 0:
    raise ValueError("Installation free-space threshold must be positive")
check_output(Path(sys.argv[2]), device="tpu", min_free_gib=minimum)
PY
  mkdir -p "$work_dir"
  tools_dir="$work_dir/python-tools"
  uv="$tools_dir/bin/uv"
  export UV_PYTHON_INSTALL_DIR="$tools_dir/cpython"
  if [[ "$action" == install || ! -x "$uv" ]]; then
    mkdir -p "$tools_dir/bin"
    installer=$(mktemp)
    trap 'rm -f "$installer"' EXIT
    curl -fsSL https://astral.sh/uv/install.sh -o "$installer"
    UV_UNMANAGED_INSTALL="$tools_dir/bin" sh "$installer"
  fi
  # The native WeightWatcher backend and XLA 2.6 have different Python wheels.
  minor=3.11
  if [[ "$action" == install ]]; then minor=3.12; fi
  "$uv" python install --upgrade "$minor"
  PYTHON=$("$uv" python find --managed-python "$minor")
  export PATH="$(dirname "$PYTHON"):$PATH"
  if [[ "$action" == install ]]; then
    native="$work_dir/venv-ww-native"
    "$PYTHON" -m venv "$native"
    ww_req=$(grep '^weightwatcher @ git+' "$script_dir/requirements-cpu.txt")
    "$native/bin/python" -m pip install --extra-index-url https://download.pytorch.org/whl/cpu \
      'torch_tpu==0.3.0' "$ww_req"
    "$native/bin/python" -m pip check
    "$native/bin/python" - "$ww_req" <<'PY'
import json, sys
from importlib.metadata import distribution, version
import numpy as np
from weightwatcher import RMT_Util as rmt
commit = json.loads(distribution("weightwatcher").read_text("direct_url.json"))["vcs_info"]["commit_id"]
if commit != sys.argv[1].rsplit("@", 1)[1]:
    raise RuntimeError(f"Unexpected WeightWatcher source: {commit}")
if getattr(rmt._tpu_device, "type", None) != "tpu":
    raise RuntimeError("WeightWatcher did not detect a native TPU")
w = np.array([[0, 0, 3], [2, 0, 0]], dtype=np.float32)
np.testing.assert_allclose(rmt.svd_vals(w, "fast"), [3, 2], atol=1e-5)
print(f"PASS: Python {sys.version.split()[0]}, WeightWatcher {version('weightwatcher')} @ {commit}, TorchTPU {version('torch_tpu')}, device {rmt._tpu_device}, SVD [3, 2]")
PY
    exit 0
  fi
fi
if [[ "$action" == plan || "$action" == start ]]; then
  args+=(--github-branch "${SGDM_RESULTS_BRANCH:-sgdm-december-20261204-results}")
fi
exec "${PYTHON:-python3}" "$script_dir/run_speedrun.py" "$action" "${args[@]}"
