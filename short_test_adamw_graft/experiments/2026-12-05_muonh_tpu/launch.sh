#!/usr/bin/env bash
# Launch from an already allocated TPU VM, or inspect the same run later.
set -euo pipefail
branch=shakespeare-muonh-tpu-200k-20261204
exp_root=short_test_adamw_graft/experiments
name=2026-12-05_muonh_tpu
frozen=2026-11-24_five_seeds
script=$(realpath "${BASH_SOURCE[0]}")
state=${SHAKESPEARE_STATE:-"$HOME/shakespeare-muonh-200k"}
state=$(realpath -m "$state")
run="$state/seed_1340"
log="$state/training.log"

show_status() {
  if [[ -f "$state/launcher.lock" ]] && ! flock -n "$state/launcher.lock" true; then
    echo "Launcher or trainer is active."
  else
    echo "Launcher and trainer are idle."
  fi
  echo "Run directory: $run"
  if [[ -f "$run/progress.json" ]]; then
    python3 -c 'import json,sys; print("Saved step:", json.load(open(sys.argv[1]))["step"])' "$run/progress.json"
  fi
  if [[ -f "$log" ]]; then tail -n 5 "$log"; fi
}

check_device() {
  local devices=() candidate
  for candidate in /dev/accel[0-9]* /dev/accel/accel[0-9]* /dev/vfio/[0-9]*; do
    if [[ -c "$candidate" ]]; then devices+=("$candidate"); fi
  done
  if ((${#devices[@]} == 0)); then
    echo 'No local TPU accelerator device found. Start from the existing TPU VM shell.' >&2
    return 1
  fi
  if command -v systemctl >/dev/null && systemctl is-active --quiet rg-continuous8.service 2>/dev/null; then
    echo 'The existing rg-continuous8 training service is active.' >&2
    return 1
  fi
  # Check for open device handles without changing ownership, terminating jobs or
  # overriding libtpu's own exclusive lock. fuser is absent on some VM images.
  if command -v fuser >/dev/null; then
    local inspect=(fuser)
    if command -v sudo >/dev/null && sudo -n true 2>/dev/null; then inspect=(sudo -n fuser); fi
    if "${inspect[@]}" -s "${devices[@]}"; then
      echo 'An accelerator is in use on this VM. Existing work is still running.' >&2
      return 1
    fi
  fi
}

experiment_path() {
  local here checkout tmp
  here=$(dirname "$script")
  if [[ -f "$here/train.py" && -d "$here/../$frozen/frozen_source" ]]; then
    echo "$here"
    return
  fi
  checkout="$state/source"
  if [[ ! -d "$checkout/.git" ]]; then
    tmp=$(mktemp -d "$state/checkout.XXXXXX")
    git clone --filter=blob:none --no-checkout --depth 1 --single-branch --branch "$branch" \
      https://github.com/CalculatedContent/rg_optimizers.git "$tmp" >&2 || return 1
    git -C "$tmp" sparse-checkout set --no-cone --stdin >&2 <<PATTERNS || return 1
/$exp_root/$name/
/$exp_root/$frozen/experiment_inputs.zip
/$exp_root/$frozen/run_additional_seed.py
/$exp_root/$frozen/frozen_source/
/$exp_root/2026-12-04_scale_optimizers/*.py
/$exp_root/2026-12-04_scale_optimizers/arms.json
/$exp_root/2026-12-04_adamh/analyze.py
/$exp_root/2026-12-04_adamh/runs/seed_1340/execution.json
PATTERNS
    git -C "$tmp" checkout --quiet >&2 || return 1
    mv -T "$tmp" "$checkout" || return 1
  fi
  echo "$checkout/$exp_root/$name"
}

train() {
  local exp previous py venv backend module upstream_site
  exp=$(experiment_path)
  previous="$exp/../$frozen"
  python3 - "$previous" <<'PY'
from pathlib import Path
import sys
import zipfile

root = Path(sys.argv[1])
with zipfile.ZipFile(root / "experiment_inputs.zip") as archive:
    for entry in ("data/input.txt", "existing_seed1340/design.json"):
        target = root / entry
        if not target.is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            temp = target.with_suffix(target.suffix + ".tmp")
            temp.write_bytes(archive.read(entry))
            temp.replace(target)
PY
  py=${SHAKESPEARE_PYTHON:-python3}
  venv="$state/venv"
  if [[ -x "$venv/bin/python" ]]; then py="$venv/bin/python"; fi
  if [[ -f "$run/design.json" ]]; then
    backend=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["identity"]["backend"])' "$run/design.json")
  elif "$py" -c 'import importlib.util as u; assert u.find_spec("torch_xla")' >/dev/null 2>&1; then
    backend=xla
  elif "$py" -c 'import importlib.util as u; assert u.find_spec("torch_tpu")' >/dev/null 2>&1; then
    backend=torch-tpu
  else
    backend=xla
  fi
  case "$backend" in
    xla) module=torch_xla ;;
    torch-tpu) module=torch_tpu ;;
    *) echo "Unknown recorded backend: $backend" >&2; return 1 ;;
  esac
  # Keep the installed accelerator stack when available. Install missing analysis
  # packages in a private environment, leaving the VM's shared Python untouched.
  local has_backend='import importlib.util as u, sys; assert u.find_spec(sys.argv[1])'
  local has_analysis='import numpy, scipy; import importlib.metadata as m; assert m.version("weightwatcher") == "0.7.7" and m.version("powerlaw") == "2.0.0"'
  if ! "$py" -c "$has_backend" "$module" >/dev/null 2>&1; then
    if [[ "$backend" != xla ]]; then
      echo 'The checkpoint requires the Google TorchTPU Python environment.' >&2
      return 1
    fi
    [[ -x "$venv/bin/python" ]] || "$py" -m venv "$venv"
    py="$venv/bin/python"
    # This is the matched wheel pair used by the repository's XLA TPU experiment.
    "$py" -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.9.0'
    "$py" -m pip install -f https://storage.googleapis.com/libtpu-releases/index.html \
      'torch==2.9.0' 'torch_xla[tpu]==2.9.0' 'numpy==2.2.6'
  fi
  if ! "$py" -c "$has_analysis" >/dev/null 2>&1; then
    if [[ ! -x "$venv/bin/python" ]]; then
      "$py" -m venv --system-site-packages "$venv"
      # A venv's system site packages may omit an upstream venv's own packages.
      upstream_site=$("$venv/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
      "$py" -c 'import sys; print("\n".join(p for p in sys.path if p.endswith(("site-packages", "dist-packages"))))' >"$upstream_site/accelerator.pth"
    fi
    py="$venv/bin/python"
    "$py" -m pip install scipy 'weightwatcher==0.7.7' 'powerlaw==2.0.0'
  fi
  check_device
  # One process, one chip, global batch size 12. The v4 XLA single-device
  # example uses TPU_PROCESS_BOUNDS and TPU_VISIBLE_CHIPS for this topology.
  export TPU_VISIBLE_CHIPS=0
  if [[ "$backend" == xla ]]; then
    export PJRT_DEVICE=TPU TPU_PROCESS_BOUNDS=1,1,1 TPU_CHIPS_PER_PROCESS_BOUNDS=1,1,1
  fi
  export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
  echo "Starting MuonH, seed 1340, target 200000 steps. State: $run"
  exec "$py" -u "$exp/train.py" --backend "$backend" --seed 1340 --steps 200000 --state "$run"
}

case "${1:-start}" in
  status) show_status ;;
  start)
    mkdir -p "$state"
    exec 9>>"$state/launcher.lock"
    if ! flock -n 9; then show_status; exit 0; fi
    check_device
    # The background process inherits FD 9 so repeated starts are idempotent.
    nohup bash "$script" _train 9>&9 >>"$log" 2>&1 </dev/null &
    echo "Launcher PID $!, log $log"
    echo "Check progress with: bash \"$script\" status"
    ;;
  _train)
    if ! { true >&9; } 2>/dev/null; then echo 'Use the start command.' >&2; exit 2; fi
    train ;;
  *) echo "Usage: bash $script [start|status]" >&2; exit 2 ;;
esac
