#!/usr/bin/env bash
# No provisioning, disk mounting, checkpoint modification, or training.
set -Eeuo pipefail
here=$(cd "$(dirname "$0")" && pwd)
disk=$(realpath "$1"); backend="$2"; shift 2
[[ "$backend" == cpu || "$backend" == tpu || "$backend" == jax_cpu || "$backend" == gpu ]] || exit 2
mountpoint -q "$disk" || { echo "Persistent data disk not mounted: $disk"; exit 1; }
envdir=$(realpath -m "${WW091_ENV:-$disk/wiki103-29m-ww091-envs/venv-$backend}")
[[ "$envdir" == "$disk/wiki103-29m-ww091-envs/"* ]] || { echo "Invalid dedicated environment path"; exit 1; }
[[ -x "$envdir/bin/python" ]] || { echo "Run setup.sh $disk $backend first"; exit 1; }
exec 9>>"$HOME/.wiki103-seed42.lock"
flock -n 9 || { echo "Original training or another replay is active; refusing to interfere"; exit 1; }
exec 8>"$envdir.setup.lock"
flock -n 8 || { echo "Setup in progress"; exit 1; }
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS="${WW_THREADS:-1}" OPENBLAS_NUM_THREADS="${WW_THREADS:-1}" MKL_NUM_THREADS="${WW_THREADS:-1}" MPLBACKEND=Agg
# Preserve full command and log independently of any output-directory override.
logdir="$disk/wiki103-29m-ww091-logs"
mkdir -p "$logdir"
log="$logdir/$(date -u +%Y%m%dT%H%M%SZ)-$backend.log"
"$envdir/bin/python" "$here/replay.py" --doctor --backend "$backend"
"$envdir/bin/python" -u "$here/replay.py" --disk "$disk" --backend "$backend" "$@" 2>&1 | tee "$log"
echo "Log: $log"
