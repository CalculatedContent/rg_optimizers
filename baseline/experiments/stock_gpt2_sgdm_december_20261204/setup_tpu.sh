#!/usr/bin/env bash
set -euo pipefail

ACTION="${1:-plan}"
case "$ACTION" in
  plan|start|status|resume) ;;
  *) echo "Usage: $0 [plan|start|status|resume]" >&2; exit 2 ;;
esac

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/../../.." && pwd)"
MOUNT_ROOT="${SGDM_MOUNT_ROOT:-/mnt/disks/rg-data}"
WORK_DIR="${SGDM_WORK_DIR:-$MOUNT_ROOT/gpt2small/stock_gpt2_sgdm_december_20261204}"
RESULT_BRANCH="${SGDM_RESULTS_BRANCH:-sgdm-december-20261204-results}"
RUNNER="$SCRIPT_DIR/run_speedrun.py"

if [[ ! -f "$RUNNER" ]]; then
  echo "Run this from a complete rg_optimizers checkout." >&2
  exit 2
fi
if ! mountpoint -q "$MOUNT_ROOT"; then
  echo "Persistent disk is not mounted at $MOUNT_ROOT; refusing to write campaign data to ephemeral storage." >&2
  exit 2
fi
FREE_GIB="$(df -Pk "$MOUNT_ROOT" | awk 'NR==2 {printf "%.0f", $4/1048576}')"
if (( FREE_GIB < 100 )); then
  echo "Only ${FREE_GIB} GiB free on $MOUNT_ROOT; need at least 100 GiB."
  echo "Expand the attached disk and grow its filesystem, then rerun. See TPU_SETUP.md."
  exit 2
fi
if [[ -z "${GH_TOKEN:-}${GITHUB_TOKEN:-}" ]] && ! command -v gh >/dev/null 2>&1; then
  echo "GitHub Contents-write credentials are not available (GH_TOKEN/GITHUB_TOKEN or gh auth)." >&2
  exit 2
fi
mkdir -p "$WORK_DIR"

ARGS=(--work-dir "$WORK_DIR" --github-repo CalculatedContent/rg_optimizers
      --github-branch "$RESULT_BRANCH" --tracking-threads 2
      --min-free-gib 30 --max-full-budget-multiplier 2)
if [[ "$ACTION" == "start" ]]; then
  "$(${PYTHON:-python3})" "$RUNNER" start "${ARGS[@]}"
elif [[ "$ACTION" == "plan" ]]; then
  "$(${PYTHON:-python3})" "$RUNNER" plan "${ARGS[@]}"
else
  "$(${PYTHON:-python3})" "$RUNNER" "$ACTION" "${ARGS[@]}"
fi
