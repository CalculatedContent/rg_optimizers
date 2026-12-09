#!/usr/bin/env bash
# Run on the existing single-host v5e-8. start and resume detach from the SSH session.
set -Eeuo pipefail
action=${1:-plan}
mode=${2:-hybrid}
hours=${OVERNIGHT_HOURS:-8}
[[ $hours =~ ^[1-9][0-9]*$ ]] || { echo "OVERNIGHT_HOURS must be a positive whole number." >&2; exit 2; }
case "$mode" in hybrid|gated|full|depth|head-gated-depth) ;; *) echo "Unknown residual mode: $mode" >&2; exit 2;; esac
case "$action" in plan|status|start|resume|pause|verify|worker) ;; *) echo "Usage: $0 {plan|status|start|resume|pause|verify} [hybrid|gated|full|depth|head-gated-depth]" >&2; exit 2;; esac
exp=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
mount_root=/mnt/disks/rg-data
data_root="$mount_root/wiki103-seed42"
work="$mount_root/wiki103-modern-${mode}-overnight"
if [[ $action == plan ]]; then
  echo "WikiText-103, 29M-class decoder, residual mode $mode, one v5litepod-8, AdamW seed 42, up to 50 epochs. Each start/resume targets $hours hours from training launch, pausing at the next analyzed epoch boundary. Outputs: $work"
  exit 0
fi
if [[ $action == status ]]; then
  mountpoint -q "$mount_root" || { echo "WikiText disk is unmounted"; exit 1; }
  [[ -d $work ]] || { echo "No overnight $mode run"; exit 0; }
  if [[ -f $work/supervisor.lock ]] && ! flock -n "$work/supervisor.lock" true; then
    echo "Supervisor active for $mode"
  else
    echo "Supervisor inactive for $mode"
  fi
  if [[ -f $work/status ]]; then cat "$work/status"; fi
  if [[ -f $work/stop-at-unix ]]; then
    deadline=$(cat "$work/stop-at-unix")
    display_deadline=$(date -u -d "@$deadline" '+%Y-%m-%d %H:%M UTC' 2>/dev/null || echo "$deadline (Unix time)")
    echo "Last scheduled training deadline: $display_deadline; pause at the next analyzed epoch boundary."
  fi
  if [[ -f $work/supervisor.log ]]; then tail -5 "$work/supervisor.log"; fi
  for log in "$work"/runs/*/{training.log,epoch_reports.csv}; do
    if [[ -f $log ]]; then tail -3 "$log"; fi
  done
  exit 0
fi
if [[ $action != worker ]]; then
  bash "$exp/setup_tpu.sh" mount
  sudo install -d -o "$(id -u)" -g "$(id -g)" "$work"
fi
set_status() {
  printf '%s\n' "$*" > "$work/status.$$"
  mv -f "$work/status.$$" "$work/status"
}
if [[ $action == pause ]]; then
  touch "$work/pause.request"
  echo "Pause requested at the next analyzed checkpoint boundary."
  exit 0
fi
revision=${OVERNIGHT_SOURCE_REV:-}
if [[ -z $revision ]]; then revision=$(git -C "$exp" rev-parse HEAD); fi
[[ $revision =~ ^[0-9a-f]{40}$ ]] || { echo "Invalid source revision" >&2; exit 2; }
if [[ $action != worker ]]; then
  exec 8>>"$work/supervisor.lock"
  if ! flock -n 8; then
    if [[ $action == verify ]]; then echo "Campaign already using $work" >&2; exit 1; fi
    echo "An overnight $mode supervisor already owns this run."
    exit 0
  fi
fi
if [[ $action == start || $action == resume ]]; then
  if [[ -f $work/complete.json ]]; then echo "Already complete: $work/complete.json"; exit 0; fi
  if [[ -f $work/source-sha && $(cat "$work/source-sha") != "$revision" ]]; then
    echo "Resume from the recorded source revision $(cat "$work/source-sha")." >&2
    exit 1
  fi
  rm -f "$work/pause.request"
  set_status "Dispatched $mode at revision $revision"
  OVERNIGHT_HOURS="$hours" OVERNIGHT_SOURCE_REV="$revision" nohup bash "$exp/overnight_tpu.sh" worker "$mode" \
    >>"$work/supervisor.log" 2>&1 </dev/null &
  echo "Dispatched $mode supervisor, PID $!, log $work/supervisor.log"
  exit 0
fi

# The supervising shell holds the per-mode lock across SSH disconnects and child exits.
# Existing WikiText campaigns take this same machine-level lock before touching the TPU.
if [[ $action == worker ]]; then
  trap 'code=$?; if ((code)); then set_status "FAILED (exit $code) — see $work/supervisor.log"; fi' EXIT
fi
exec 9>>"$HOME/.wiki103-seed42.lock"
if ! flock -n 9; then
  if [[ $action == verify ]]; then echo "TPU in use by a WikiText campaign" >&2; exit 1; fi
  set_status "Queued for TPU while an existing WikiText campaign holds its lock"
  flock 9
fi
if [[ $action == worker && -e $work/pause.request ]]; then set_status "PAUSED before training"; exit 0; fi
if [[ $action == worker ]]; then set_status "Checking $mode training, data and WeightWatcher environments"; fi

if [[ ! -L $work/data && ! -e $work/data ]]; then ln -s "$data_root/data" "$work/data"; fi
[[ $(realpath -e "$work/data") == "$(realpath -e "$data_root/data")" ]]
unset PYTHONHOME PYTHONPATH PYTHONUSERBASE
export PJRT_DEVICE=TPU PYTHONNOUSERSITE=1 HF_HOME="$work/huggingface" UV_PYTHON_INSTALL_DIR="$work/python-tools/cpython"

# Use existing validated venvs without changing them. On a freshly reattached disk
# install into this run's own directory using the same PR 403 and TPU/XLA pins.
shared="$exp/../stock_gpt2_sgdm_december_20261204"
envroot=
for candidate in "$work" "$mount_root/wiki103-modern-attnres" "$mount_root/wiki103-modern-depth-overnight" "$data_root"; do
  if [[ -x $candidate/venv-tpu-xla26/bin/python && -x $candidate/venv-ww-native/bin/python ]] &&
      "$candidate/venv-tpu-xla26/bin/python" -c 'import torch, torch_xla, transformers, pyarrow; from importlib.metadata import version; import sys; assert sys.version_info[:2] == (3, 11) and version("torch").split("+")[0] == version("torch-xla").split("+")[0] == "2.6.0" and transformers.__version__ == "4.46.3"' &&
      "$candidate/venv-ww-native/bin/python" -c 'import json, sys; from importlib.metadata import distribution, version; assert sys.version_info[:2] == (3,12); assert version("torch_tpu") == "0.3.0"; assert json.loads(distribution("weightwatcher").read_text("direct_url.json"))["vcs_info"]["commit_id"] == "ed0ea2a308ca052588c700d2a4b774934111c2b1"'; then
    envroot="$candidate"
    break
  fi
done
if [[ -z $envroot ]]; then
  SGDM_INSTALL_MIN_FREE_GIB=20 SGDM_MOUNT_ROOT="$mount_root" SGDM_WORK_DIR="$work" bash "$shared/setup_tpu.sh" install
  uv="$work/python-tools/bin/uv"
  "$uv" python install 3.11
  base_python=$("$uv" python find --managed-python 3.11)
  export PATH="$(dirname "$base_python"):$PATH"
  "$base_python" - "$shared" "$work" <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from run_speedrun import ensure_environment
ensure_environment(Path(sys.argv[2]))
PY
  "$work/venv-tpu-xla26/bin/python" -m pip install transformers==4.46.3 pyarrow==18.1.0
  envroot="$work"
fi
trainpy="$envroot/venv-tpu-xla26/bin/python"
wwpy="$envroot/venv-ww-native/bin/python"
echo "Training and WeightWatcher environments: $envroot"
"$trainpy" -c 'import sys, torch, torch_xla, transformers, pyarrow, matplotlib; from importlib.metadata import version; assert sys.version_info[:2] == (3,11); assert version("torch").split("+")[0] == version("torch-xla").split("+")[0] == "2.6.0"; assert version("transformers") == "4.46.3"; print("TRAIN", sys.version, torch.__version__, torch_xla.__version__, transformers.__version__)'
"$wwpy" -c 'import sys, json; from importlib.metadata import distribution, version; assert sys.version_info[:2] == (3,12); assert version("torch_tpu") == "0.3.0"; commit = json.loads(distribution("weightwatcher").read_text("direct_url.json"))["vcs_info"]["commit_id"]; assert commit == "ed0ea2a308ca052588c700d2a4b774934111c2b1"; print("WEIGHTWATCHER", sys.version, version("weightwatcher"), commit, version("torch_tpu"))'
"$trainpy" "$exp/run.py" protocol --work "$work" --residual-mode "$mode"
"$wwpy" - <<'PY'
import numpy as np
from weightwatcher import RMT_Util as rmt
assert getattr(rmt._tpu_device, "type", None) == "tpu", "WeightWatcher TPU unavailable"
np.testing.assert_allclose(rmt.svd_vals(np.array([[0,0,3],[2,0,0]], dtype=np.float32), "fast"), [3,2], atol=1e-5)
print("PASS: WeightWatcher PR 403 TPU SVD")
PY
"$trainpy" - "$exp" "$work" "$mode" <<'PY'
import sys
from pathlib import Path
import torch
exp, work, mode = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
sys.path[:0] = [str(exp), str(exp.parent / "wikitext103_pythia70m")]
from model import config
from residual_model import build_decoder
from tpu_backend import setup
c = config()
rt = setup(work)  # checks 8 global and 8 addressable chips
model = build_decoder(c, mode).to(rt.device)
for tensor in (*model.parameters(), *model.buffers()):
    rt.replicate(tensor)
ids = rt.put(torch.arange(32 * 1024).reshape(32, 1024) % c.vocab_size)
with rt.autocast():
    logits = model(ids).logits
    loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), ids.flatten())
loss.backward()
rt.step(wait=True)
assert torch.isfinite(loss).item()
assert all(p.grad is not None for p in model.parameters())
assert torch.stack([p.grad.float().square().sum() for p in model.parameters()]).isfinite().all().item()
print(f"PASS: {mode} eight-chip forward/backward, loss {loss.item():.5f}")
PY
if [[ $action == verify ]]; then
  if [[ $mode == depth ]]; then
    "$trainpy" "$exp/depth_attention/test_depth.py"
  elif [[ $mode == head-gated-depth ]]; then
    "$trainpy" "$exp/head_gated_depth_attention/test_model.py"
  fi
  exit 0
fi
printf '%s\n' "$revision" > "$work/source-sha.tmp"
mv -f "$work/source-sha.tmp" "$work/source-sha"
# The budget starts after queueing, installation and preflight. Both attempts
# share the same absolute deadline. Each explicit resume opens a fresh window.
stop_at=$(python3 -c 'import sys, time; print(int(time.time()) + 3600 * int(sys.argv[1]))' "$hours")
printf '%s\n' "$stop_at" > "$work/stop-at-unix.tmp"
mv -f "$work/stop-at-unix.tmp" "$work/stop-at-unix"
args=(start --work "$work" --ww-python "$wwpy" --residual-mode "$mode" --stop-at-unix "$stop_at")
"$trainpy" -u "$exp/run.py" "${args[@]}" && exit 0
code=$?
# Allow one checkpoint-based retry for a transient accelerator/service interruption.
shopt -s nullglob
logs=("$work/supervisor.log" "$work"/runs/*/{training,spectra,activations}.log)
if tail -n 18 "${logs[@]}" | grep -Ei 'UNAVAILABLE:|DeadlineExceeded|Connection reset by peer|TPU.*(unavailable|preempted)' >/dev/null; then
  set_status "Retrying after a transient TPU failure from the latest saved checkpoint"
  sleep 20
  "$trainpy" -u "$exp/run.py" "${args[@]}"
else
  exit "$code"
fi
