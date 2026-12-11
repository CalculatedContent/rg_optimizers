#!/usr/bin/env bash
# Run on the existing TPU VM, not the Cloud Shell boot disk.
set -Eeuo pipefail
here=$(cd "$(dirname "$0")" && pwd)
disk="$1"
action="$2"
device="$3"
shift 3
[[ "$action" == fit || "$action" == svd || "$action" == all ]] || { echo "action must be fit, svd or all"; exit 2; }
[[ "$device" == cpu || "$device" == tpu ]] || { echo "device must be cpu or tpu"; exit 2; }
mountpoint -q "$disk" || { echo "Persistent disk is not mounted: $disk"; exit 1; }
full="$disk/wiki103-modern-attnres/runs/adamw-modern-attnres-b128-lr0.001-e50"
depth="$disk/wiki103-modern-depth-overnight/runs/adamw-modern-depth-b128-lr0.001-e50"
if [[ -n "${FULL_RUN:-}" ]]; then full="${FULL_RUN:-}"; fi
if [[ -n "${DEPTH_RUN:-}" ]]; then depth="${DEPTH_RUN:-}"; fi
[[ -d "$full" && -d "$depth" ]] || { printf 'Run not found:\n%s\n%s\n' "$full" "$depth"; exit 1; }
out="$disk/wiki103-29m-sharp-mp-audit"
if [[ -n "${AUDIT_OUT:-}" ]]; then out="${AUDIT_OUT:-}"; fi
mkdir -p "$out/sources"
exec 8>"$out/audit.lock"
flock -n 8 || { echo "Audit is already running"; exit 1; }
# Same machine-wide lock as original training, even for CPU analysis.
exec 9>>"$HOME/.wiki103-seed42.lock"
flock -n 9 || { echo "Original WikiText campaign holds the TPU lock; refusing to interfere"; exit 1; }
repo=https://github.com/CalculatedContent/rg_optimizers.git
get_source() {
    local dest="$1" pin="$2"
    shift 2
    if [[ ! -d "$dest/.git" ]]; then
        git init "$dest"
        git -C "$dest" remote add origin "$repo"
        git -C "$dest" config remote.origin.promisor true
        git -C "$dest" config remote.origin.partialclonefilter blob:none
        git -C "$dest" sparse-checkout init --cone
        git -C "$dest" sparse-checkout set "$@"
    fi
    if [[ "$(git -C "$dest" rev-parse HEAD 2>/dev/null || true)" != "$pin" ]]; then
        git -C "$dest" fetch --depth=1 --filter=blob:none origin "$pin"
        git -C "$dest" checkout --detach FETCH_HEAD
    fi
    [[ "$(git -C "$dest" rev-parse HEAD)" == "$pin" ]]
}
get_source "$out/sources/estimator" 214f973dbe8a2e0b9d0c2cd7512dfccce3ef3d67 experiments/power_law_fit
get_source "$out/sources/training" ed77a73aa3e6906b076c4ba47bc8c4a122ab67e0 baseline/experiments/wikitext103_modern_attnres baseline/experiments/wikitext103_pythia70m baseline/experiments/stock_gpt2_sgdm_december_20261204 baseline/gpt2_small/muon_speedrun
wwpy="${WW_PYTHON:-}"
trainpy="${TRAIN_PYTHON:-}"
for candidate in "$disk/wiki103-modern-attnres" "$disk/wiki103-modern-depth-overnight" "$disk/wiki103-seed42" "$disk/wiki103-modern-full-overnight"; do
    if [[ -z "$wwpy" && -x "$candidate/venv-ww-native/bin/python" ]]; then wwpy="$candidate/venv-ww-native/bin/python"; fi
    if [[ -z "$trainpy" && -x "$candidate/venv-tpu-xla26/bin/python" ]]; then trainpy="$candidate/venv-tpu-xla26/bin/python"; fi
done
[[ -x "$wwpy" && -x "$trainpy" ]] || { echo "Original environments not found; specify WW_PYTHON and TRAIN_PYTHON"; exit 1; }
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONNOUSERSITE=1
common=(--sources "$out/sources" --out "$out" --full-run "$full" --depth-run "$depth")
"$wwpy" "$here/audit.py" selftest
if [[ "$action" == fit || "$action" == all ]]; then
    "$wwpy" -u "$here/audit.py" fit "${common[@]}" --workers "${FIT_WORKERS:-4}" "$@" 2>&1 | tee -a "$out/fit.log"
    "$wwpy" "$here/audit.py" plots --out "$out"
fi
if [[ "$action" == svd || "$action" == all ]]; then
    if [[ "$device" == tpu ]]; then export PJRT_DEVICE=TPU; fi
    "$trainpy" -u "$here/audit.py" svd "${common[@]}" --device "$device" --micro "${EVAL_MICRO:-8}" --conditions "${SVD_CONDITIONS:-base,sharp,erg,r25,r50,e88}" "$@" 2>&1 | tee -a "$out/svd.log"
fi
