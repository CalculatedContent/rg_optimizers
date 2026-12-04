#!/usr/bin/env bash
set -euo pipefail

action=${1:-plan}
case "$action" in plan|start|resume|status) ;; *) echo 'Usage: setup_tpu.sh [plan|start|resume|status]' >&2; exit 2 ;; esac
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
mount_root=${SGDM_MOUNT_ROOT:-/mnt/disks/rg-data}
work_dir=${SGDM_WORK_DIR:-$mount_root/gpt2small/stock_gpt2_sgdm_december_20261204}
args=(--work-dir "$work_dir")

if [[ "$action" == start || "$action" == resume ]]; then
  if ! mountpoint -q -- "$mount_root"; then
    echo "Mount the persistent data disk at $mount_root before starting or resuming." >&2
    exit 1
  fi
fi
if [[ "$action" == plan || "$action" == start ]]; then
  args+=(--github-branch "${SGDM_RESULTS_BRANCH:-sgdm-december-20261204-results}")
fi
exec "${PYTHON:-python3}" "$script_dir/run_speedrun.py" "$action" "${args[@]}"
