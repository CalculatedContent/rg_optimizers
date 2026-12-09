#!/usr/bin/env bash
# Run manually on a READY single-host v5e-8. No experiment starts here.
set -Eeuo pipefail
here=$(cd "$(dirname "$0")" && pwd)
parent=$(dirname "$here")
mnt=/mnt/disks/rg-data
work="$mnt/wiki103-modern-head-gated-depth-overnight"
bash "$parent/setup_tpu.sh" mount
sudo install -d -o "$(id -u)" -g "$(id -g)" "$work"
rm -f "$work/setup-ready"
# Do not start a new run if the shared volume cannot fit even its first epoch.
[[ $(df -Pk "$mnt" | awk 'END{print $4}') -ge $((8*1024*1024)) ]] || { echo "Less than 8 GiB free: expand the data disk before training (do not delete checkpoints)." >&2; exit 1; }
bash "$parent/overnight_tpu.sh" verify head-gated-depth
printf '%s\n%s\n' "$(git -C "$here" rev-parse HEAD)" "$(cat /proc/sys/kernel/random/boot_id)" > "$work/setup-ready.tmp"
mv "$work/setup-ready.tmp" "$work/setup-ready"
echo "SETUP COMPLETE: verified disk, pinned Python environments, WeightWatcher TPU PR 403, and eight-chip model forward/backward."
echo "Training has NOT started. Next: bash $here/train.sh start"
