#!/usr/bin/env bash
# Run on the EXISTING TPU VM, after stopping the 70M campaign.
# Never provision a TPU, format a disk, or kill another job.
set -Eeuo pipefail
action=${1:-plan}
case "$action" in plan|mount|install|verify|start|resume|status|pause|analyze) ;; *) echo "Usage: $0 plan|mount|install|verify|start|resume|status|pause|analyze" >&2; exit 2;; esac
exp=$(cd "$(dirname "$0")" && pwd)
p70="$exp/../wikitext103_pythia70m"
shared="$exp/../stock_gpt2_sgdm_december_20261204"
mnt=/mnt/disks/rg-data
old="$mnt/wiki103-seed42"
work="$mnt/wiki103-modern-attnres"
run="$work/runs/adamw-modern-attnres-b128-lr0.001-e50"
if [[ "$action" == plan ]]; then
  echo "Modern-29M Full AttnRes / WikiText-103 | 8 v5e chips | AdamW seed 42 | global batch 128 | context 1024 | 50 epochs | 10% warmup | LR .001 | $work"
  exit 0
fi

# Verify the already attached WikiText disk, including the exact filesystem label.
# Never initialize or format a disk. Refuse an ambiguous or unrelated volume.
mount_data() {
  local dev src
  sudo mkdir -p "$mnt"
  if ! mountpoint -q "$mnt"; then
    dev=/dev/disk/by-id/google-wiki103-seed42-data
    if [[ ! -b "$dev" ]]; then
      dev=/dev/disk/by-id/google-persistent-disk-1
    fi
    [[ -b "$dev" ]] && [[ "$(lsblk -dnro TYPE "$dev")" == disk ]]
    [[ "$(sudo blkid -s LABEL -o value "$dev")" == wiki103seed42 ]]
    [[ "$(sudo blkid -s TYPE -o value "$dev")" == ext4 ]]
    [[ -z "$(lsblk -dnro MOUNTPOINT "$dev")" ]]
    if lsblk -snrpo NAME "$(findmnt -nro SOURCE /)" | grep -Fxq "$(readlink -f "$dev")"; then
      echo "Refusing to mount boot disk" >&2; exit 1
    fi
    sudo mount "$dev" "$mnt"
  fi
  src=$(findmnt -nro SOURCE --mountpoint "$mnt")
  [[ -b "$src" ]]
  [[ "$(sudo blkid -s LABEL -o value "$src")" == wiki103seed42 ]]
  [[ "$(sudo blkid -s TYPE -o value "$src")" == ext4 ]]
  if [[ -b /dev/disk/by-id/google-wiki103-seed42-data ]]; then
    [[ "$(readlink -f "$src")" == "$(readlink -f /dev/disk/by-id/google-wiki103-seed42-data)" ]]
  fi
  [[ -f "$old/data/data.json" ]]
  df -h "$mnt"
}
if [[ "$action" == status ]]; then
  mountpoint -q "$mnt" || { echo "Persistent disk is not mounted"; exit 1; }
  if [[ -f "$work/status" ]]; then cat "$work/status"; else echo "No modern AttnRes campaign status"; fi
  [[ ! -f "$run/training.log" ]] || tail -6 "$run/training.log"
  [[ ! -f "$run/epoch_reports.csv" ]] || tail -3 "$run/epoch_reports.csv"
  exit 0
fi
mount_data
[[ "$action" != mount ]] || exit 0
sudo install -d -o "$(id -u)" -g "$(id -g)" "$work"
if [[ "$action" == pause ]]; then
  touch "$work/pause.request"
  echo "Pause requested; the modern AttnRes supervisor will stop at a saved, analyzed epoch boundary."
  exit 0
fi

# Match the 70M reproduction's own locks and the original worker's lock.
# Keep locks open for the entire foreground campaign.
exec 8>"$HOME/.wiki103-seed42.lock"
flock -n 8 || { echo "Original WikiText TPU worker still running" >&2; exit 1; }
for prior in "$mnt/wiki103-instrumented" "$mnt/wiki103-sieber2024" "$mnt/wiki103-adamw-annealing" "$mnt/wiki103-pythia14m" "$work"; do
  [[ -d "$prior" ]] || continue
  exec {fd}>"$prior/campaign.lock"
  flock -n "$fd" || { echo "Active campaign: $prior. Stop it cleanly before using the TPU." >&2; exit 1; }
done
if ps -eo comm=,args= | awk '$1 ~ /^python/ && $0 ~ /(reproduce_sieber2024[.]py|tuned_train[.]py|adamw_annealing[.]py|tuned_spectra[.]py|offline_activations[.]py)/ {found=1; print} END {exit !found}'; then
  echo "A WikiText Python process remains active; refusing concurrent TPU use." >&2
  exit 1
fi
trap 'printf "FAILED on setup line %s\n" "$LINENO" > "$work/status"' ERR

# No copied/overwritten token files or model config inside the 70M data directory.
if [[ ! -e "$work/data" && ! -L "$work/data" ]]; then
  ln -s "$old/data" "$work/data"
fi
[[ -L "$work/data" && "$(readlink -f "$work/data")" == "$(readlink -f "$old/data")" ]]
unset PYTHONPATH PYTHONHOME PYTHONUSERBASE
export PYTHONNOUSERSITE=1 PJRT_DEVICE=TPU HF_HOME="$work/huggingface"
export UV_PYTHON_INSTALL_DIR="$work/python-tools/cpython"

if [[ "$action" == install ]]; then
  # Use the standard pinned TPU setup, but install in the isolated modern directory.
  SGDM_MOUNT_ROOT="$mnt" SGDM_WORK_DIR="$work" bash "$shared/setup_tpu.sh" install
  uv="$work/python-tools/bin/uv"
  "$uv" python install 3.11
  py=$("$uv" python find --managed-python 3.11)
  export PATH="$(dirname "$py"):$PATH"
  "$py" - "$shared" "$work" <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from run_speedrun import ensure_environment
ensure_environment(Path(sys.argv[2]))
PY
  "$work/venv-tpu-xla26/bin/python" -m pip install transformers==4.46.3 pyarrow==18.1.0
fi

# Reuse the known working 70M environments by default; never modify them.
envroot="$old"
if [[ -x "$work/venv-tpu-xla26/bin/python" && -x "$work/venv-ww-native/bin/python" ]]; then
  envroot="$work"
fi
trainpy="$envroot/venv-tpu-xla26/bin/python"
wwpy="$envroot/venv-ww-native/bin/python"
[[ -x "$trainpy" && -x "$wwpy" ]] || { echo "Missing pinned environments; run install" >&2; exit 1; }

# Pin the source revision for resume; refuse changed training code.
sha=$(git -C "$exp" rev-parse HEAD)
if [[ -f "$work/source-sha" ]]; then
  [[ "$(cat "$work/source-sha")" == "$sha" ]] || { echo "Source revision changed; preserve the previous run and checkout its commit" >&2; exit 1; }
else
  : # Pin only after a successful preflight, immediately before training.
fi
bash -n "$exp/setup_tpu.sh"
"$trainpy" -m py_compile "$exp/run.py" "$exp/analysis.py" "$exp/model.py" "$exp/modern_spectra.py" "$exp/offline_activations.py"
"$trainpy" -c 'import sys; from importlib.metadata import version; assert sys.version_info[:2]==(3,11); assert version("torch").split("+")[0]=="2.6.0"; assert version("torch-xla").split("+")[0]=="2.6.0"; assert version("transformers")=="4.46.3"'
"$trainpy" "$exp/model.py"
"$wwpy" - <<'PY'
import json
from importlib.metadata import distribution
import numpy as np
from weightwatcher import RMT_Util as rmt
commit = json.loads(distribution("weightwatcher").read_text("direct_url.json"))["vcs_info"]["commit_id"]
assert commit == "ed0ea2a308ca052588c700d2a4b774934111c2b1", commit
assert getattr(rmt._tpu_device, "type", None) == "tpu"
np.testing.assert_allclose(rmt.svd_vals(np.array([[0,0,3],[2,0,0]],dtype=np.float32),"fast"),[3,2],atol=1e-5)
print("PASS: native TPU WeightWatcher PR 403", commit)
PY
if [[ "$action" != analyze ]]; then
  # Six query heads, head dimension 64.
  # Do not begin training if real eight-chip forward/backward fails.
  "$trainpy" - "$p70" "$work" <<'PY'
import sys
sys.path.insert(0, sys.argv[1])
import tpu_backend
from runtime import attention_check
attention_check(sys.argv[2], 32, n_head=6, head_dim=64)
PY
  "$trainpy" - "$exp" "$p70" "$work" <<'PY'
import sys
from pathlib import Path
sys.path.insert(0,sys.argv[2])
sys.path.insert(0,sys.argv[1])
import torch
from model import Decoder,config
from tpu_backend import setup
rt=setup(Path(sys.argv[3]))
c=config()
m=Decoder(c).to(rt.device)
for t in (*m.parameters(),*m.buffers()): rt.replicate(t)
ids=rt.put(torch.arange(32*1024,dtype=torch.long).view(32,1024)%c.vocab_size)
with rt.autocast():
    logits=m(ids).logits
    loss=torch.nn.functional.cross_entropy(logits.flatten(0,1),ids.flatten())
loss.backward()
rt.step(wait=True)
assert torch.isfinite(loss).item()
assert all(p.grad is not None for p in m.parameters())
assert torch.stack([p.grad.float().square().sum() for p in m.parameters()]).isfinite().all().item()
print("PASS: actual AttnRes eight-chip forward/backward",float(loss.item()))
PY

fi
"$trainpy" "$exp/run.py" protocol --work "$work"
case "$action" in
  install|verify) echo "Preflight passed";;
  start|resume)
    echo "$sha" > "$work/source-sha"
    rm -f "$work/pause.request"
    "$trainpy" -u "$exp/run.py" start --work "$work" --ww-python "$wwpy";;
  analyze)
    "$trainpy" -u "$exp/run.py" analyze --work "$work" --ww-python "$wwpy";;
esac
