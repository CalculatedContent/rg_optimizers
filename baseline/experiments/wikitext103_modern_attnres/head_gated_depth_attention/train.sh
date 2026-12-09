#!/usr/bin/env bash
# Manual launch after setup.sh passes. Default eight-hour training window.
set -Eeuo pipefail
here=$(cd "$(dirname "$0")" && pwd)
parent=$(dirname "$here")
action=${1:-status}
work=/mnt/disks/rg-data/wiki103-modern-head-gated-depth-overnight
case "$action" in
  start|resume)
    mountpoint -q /mnt/disks/rg-data
    expected=$(printf '%s\n%s' "$(git -C "$here" rev-parse HEAD)" "$(cat /proc/sys/kernel/random/boot_id)")
    if [[ ! -f "$work/setup-ready" ]] || [[ "$(cat "$work/setup-ready")" != "$expected" ]]; then
      echo "Run setup.sh successfully on this boot and revision before launching training." >&2
      exit 1
    fi
    ;;
  status|pause) ;;
  *) echo "Usage: bash train.sh {start|resume|status|pause}" >&2; exit 2 ;;
esac
exec bash "$parent/overnight_tpu.sh" "$action" head-gated-depth
