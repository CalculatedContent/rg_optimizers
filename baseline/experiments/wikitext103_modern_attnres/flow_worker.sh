#!/usr/bin/env bash
# Invoked by the queued resource startup script, once the TPU VM boots.
set -Eeuo pipefail
trap 'echo "FLOW FAILED at line $LINENO (status $?)" >&2' ERR
code=$(cd "$(dirname "$0")" && pwd)
revision=$(basename "$code")
mount=/mnt/disks/rg-data
work="$mount/wiki103-modern-attnres"
run="$work/runs/adamw-modern-attnres-b128-lr0.001-e50"
out="$run/correlation-flow/4776-21612-${revision:0:12}"
echo "Starting correlation-flow probe at $(date -Is)"
udevadm settle --timeout=60
bash "$code/setup_tpu.sh" mount
for required in "$run/protocol.json" "$work/data/validation.bin" \
    "$run/step-00004776.pt" "$run/step-00021612.pt"; do
  if [[ ! -r "$required" ]]; then
    echo "Missing $required. Available weight checkpoints:" >&2
    find "$run" -maxdepth 1 -name 'step-*.pt' -printf '%f\n' | sort >&2
    exit 1
  fi
done
if [[ -s "$out/manifest.json" && -s "$out/edges.csv" && -s "$out/sequences.csv" ]]; then
  echo "FLOW COMPLETE (existing result): $out"
  exit 0
fi
# Run user-owned checkpoints and on-disk Python with the original run owner's privileges.
owner=$(stat -c '%u' "$run")
group=$(stat -c '%g' "$run")
runner=(setpriv --reuid="$owner" --regid="$group" --clear-groups)
unset PYTHONPATH PYTHONHOME LD_PRELOAD PJRT_DEVICE
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
"${runner[@]}" mkdir -p "$out"
python_ok() {
  "${runner[@]}" "$1" -c 'import numpy, torch; assert torch.__version__.split("+")[0] == "2.6.0"' >/dev/null 2>&1
}
trainpy=''
for prefix in "$work" "$mount/wiki103-seed42"; do
  candidate="$prefix/venv-tpu-xla26/bin/python"
  if [[ -x "$candidate" ]] && python_ok "$candidate"; then
    trainpy=$candidate
    break
  fi
done
if [[ -z "$trainpy" ]]; then
  # The new boot image can lack the old venv's interpreter. Build an isolated CPU fallback.
  envdir=/opt/attnres-flow/cpu-env-2.6
  if [[ ! -x "$envdir/bin/python" ]]; then
    if ! python3 -m venv "$envdir"; then
      apt-get -qq update
      DEBIAN_FRONTEND=noninteractive apt-get -qy install python3-venv
      python3 -m venv "$envdir"
    fi
  fi
  if ! python_ok "$envdir/bin/python"; then
    "$envdir/bin/python" -m pip install 'numpy<2'
    "$envdir/bin/python" -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.6.0'
  fi
  trainpy="$envdir/bin/python"
fi
echo "Using $trainpy on the host CPU. Results: $out"
"${runner[@]}" "$trainpy" -u "$code/flow_probe.py" "$run" --output "$out"
echo "FLOW COMPLETE: $out"
