#!/usr/bin/env bash
# Restore or atomically publish seed 1340. Only the two data-only refs may be replaced.
set -euo pipefail
: "${GITHUB_REF_NAME:?}" "${EXP:?}" "${STATE:?}" "${RUNNER_TEMP:?}" "${ARM:?}"
[[ "$GITHUB_REF_NAME" == shakespeare-two-long-20261204 ]]
[[ "$ARM" == kronh || "$ARM" == muonh ]]
seed=1340
code_ref="refs/heads/$GITHUB_REF_NAME"
state_ref="refs/heads/shakespeare-two-state-$ARM-$seed"
root=$(git rev-parse --show-toplevel)
relative_exp=$(realpath --relative-to="$root" "$EXP")
[[ "$relative_exp" != ../* && "$relative_exp" != . && "$relative_exp" != .. ]]
ledger="$relative_exp/long_results/$ARM/seed_$seed"
scratch="$RUNNER_TEMP/long-handoff-$ARM"
prior="$scratch/previous"
mkdir -p "$STATE" "$scratch"
work=$(mktemp -d "$scratch/work.XXXXXXXX")
trap 'rm -rf "$work"' EXIT
cd "$root"
git_author() {
  git -c user.name='github-actions[bot]' -c user.email='41898282+github-actions[bot]@users.noreply.github.com' "$@"
}
remote_commit() {
  local result rc
  if result=$(git ls-remote --exit-code --refs origin "$1"); then
    cut -f1 <<< "$result"
  else
    rc=$?
    [[ "$rc" == 2 ]] || return "$rc"
  fi
}
fetch_ref() {
  git fetch --quiet --no-tags --depth=1 origin "$1"
  git rev-parse FETCH_HEAD
}
validate_state() {
  python - "$1" "$ARM" "$seed" <<'PY'
import hashlib, json, pathlib, sys
folder, arm, seed = pathlib.Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
receipt = json.loads((folder / 'progress.json').read_bytes())
provenance = (folder / 'provenance.json').read_bytes()
info = json.loads(provenance)
digest = hashlib.file_digest if hasattr(hashlib, "file_digest") else None
with (folder / 'last.pt').open('rb') as checkpoint:
    actual = digest(checkpoint, 'sha256').hexdigest() if digest else hashlib.sha256(checkpoint.read()).hexdigest()
if (len(actual) != 64 or actual != receipt.get('checkpoint_sha256')
        or (receipt.get('arm'), receipt.get('seed')) != (arm, seed)
        or (info.get('arm'), info.get('seed')) != (arm, seed)
        or hashlib.sha256(provenance).hexdigest() != receipt.get('design_sha256')
        or type(receipt.get('step')) is not int or type(receipt.get('segment_start_step')) is not int
        or not (0 <= receipt['segment_start_step'] < receipt['step'])):
    raise SystemExit('Invalid long-seed identity, checkpoint, or progress receipt')
print(receipt['step'])
PY
}
restore() {
  local old actual step code
  old=$(remote_commit "$state_ref")
  if [[ -n "$old" ]]; then
    actual=$(fetch_ref "$state_ref")
    [[ "$actual" == "$old" ]] || { echo "Rolling ref changed during restore" >&2; exit 1; }
    local names
    names=$(git ls-tree --name-only "$old")
    [[ "$names" == $'last.pt\nprogress.json\nprovenance.json' ]] || { echo "Unrecognized rolling tree" >&2; exit 1; }
    for name in last.pt progress.json provenance.json; do git show "$old:$name" >"$work/$name"; done
    step=$(validate_state "$work")
    [[ "$(git show -s --format=%s "$old")" == "Shakespeare rolling state ($ARM/$seed) at $step" ]]
    code=$(fetch_ref "$code_ref")
    git show "$code:$ledger/receipts/step-$step.json" | cmp - "$work/progress.json"
    for name in last.pt progress.json provenance.json; do mv "$work/$name" "$STATE/$name"; done
    echo "Verified and restored $ARM seed $seed at update $step"
  else
    code=$(fetch_ref "$code_ref")
    if git cat-file -e "$code:$ledger/receipts" 2>/dev/null; then
      echo "Rolling ref is missing for an already published trajectory" >&2; exit 1
    fi
    [[ ! -e "$STATE/last.pt" && ! -e "$STATE/progress.json" && ! -e "$STATE/provenance.json" ]]
    mkdir -p "$RUNNER_TEMP/old-state"
    gh run download 47445266146 -R "${GITHUB_REPOSITORY:?}" \
      -n "scale-long-${ARM}-40000-$seed" -D "$RUNNER_TEMP/old-state"
    for name in last.pt provenance.json; do test -s "$RUNNER_TEMP/old-state/$name"; done
    echo "Restoring the saved $ARM seed $seed from run 47445266146"
  fi
  printf '%s\n' "$old" >"$prior"
}
publish() {
  local step start old remote code candidate state_commit state_tree code_tree file hash existing previous_step
  local receipt object path index attempt
  [[ -f "$prior" ]] || { echo "Missing verified predecessor from restore" >&2; exit 1; }
  old=$(cat "$prior")
  step=$(validate_state "$STATE")
  start=$(python -c 'import json,sys;print(json.load(open(sys.argv[1]))["segment_start_step"])' "$STATE/progress.json")
  if [[ -n "$old" ]]; then
    previous_step=$(git show "$old:progress.json" | python -c 'import json,sys;print(json.load(sys.stdin)["step"])')
    [[ "$previous_step" == "$start" ]] || { echo "Discontinuous checkpoint segment ($previous_step != $start)" >&2; exit 1; }
    git show "$old:provenance.json" | cmp - "$STATE/provenance.json"
  else
    previous_step=$(python -c 'import json,sys;print(json.load(open(sys.argv[1]))["imported_at_step"])' "$STATE/provenance.json")
    [[ "$previous_step" == "$start" ]] || { echo "Initial segment lacks matching import" >&2; exit 1; }
  fi
  remote=$(remote_commit "$state_ref")
  [[ "$remote" == "$old" ]] || { echo "Rolling ref has advanced independently" >&2; exit 1; }
  # Never embed checkpoint history in the publication branch. A leased, single
  # orphan holds the resumable model, optimizer, RNG and exact measurement state.
  index="$work/state-index"
  for file in last.pt progress.json provenance.json; do
    hash=$(git hash-object -w -- "$STATE/$file")
    GIT_INDEX_FILE="$index" git update-index --add --cacheinfo "100644,$hash,$file"
  done
  state_tree=$(GIT_INDEX_FILE="$index" git write-tree)
  state_commit=$(printf 'Shakespeare rolling state (%s/%s) at %s\n' "$ARM" "$seed" "$step" | git_author commit-tree "$state_tree")
  local -a sources=() paths=() blobs=()
  shopt -s nullglob
  for file in "$STATE"/metrics*.jsonl "$STATE"/spectra*.json "$STATE"/spectra*.jsonl "$STATE"/segment-*.log; do
    local base="${file##*/}"
    case "$base" in
      metrics*) path="metrics/$base.gz" ;;
      spectra*) path="spectra/$base.gz" ;;
      segment-*.log) path="logs/step-$step-$base.gz" ;;
    esac
    hash=$(gzip -n -c -- "$file" | git hash-object -w --stdin)
    sources+=("$file"); paths+=("$ledger/$path"); blobs+=("$hash")
  done
  receipt="$ledger/receipts/step-$step.json"
  paths+=("$receipt"); blobs+=("$(git hash-object -w -- "$STATE/progress.json")")
  for attempt in {1..12}; do
    code=$(fetch_ref "$code_ref")
    remote=$(remote_commit "$state_ref")
    if [[ "$remote" == "$state_commit" ]]; then
      git show "$code:$receipt" | cmp - "$STATE/progress.json"
      break
    fi
    [[ "$remote" == "$old" ]] || { echo "Rolling ref has advanced independently" >&2; exit 1; }
    index="$work/code-index"
    GIT_INDEX_FILE="$index" git -c core.sparseCheckout=false read-tree "$code"
    for ((i=0; i<${#paths[@]}; i++)); do
      path=${paths[i]}; object=${blobs[i]}
      if existing=$(git rev-parse --verify "$code:$path" 2>/dev/null); then
        [[ "$existing" == "$object" ]] || { echo "Refusing to overwrite published $path" >&2; exit 1; }
      else
        GIT_INDEX_FILE="$index" git -c core.sparseCheckout=false update-index --add --cacheinfo "100644,$object,$path"
      fi
    done
    code_tree=$(GIT_INDEX_FILE="$index" git -c core.sparseCheckout=false write-tree)
    candidate=$(printf 'Archive %s seed %s through update %s\n' "$ARM" "$seed" "$step" | git_author commit-tree "$code_tree" -p "$code")
    if git push --atomic --force-with-lease="$state_ref:$old" origin "$state_commit:$state_ref" "$candidate:$code_ref"; then
      break
    fi
    [[ "$attempt" != 12 ]] || { echo "Could not atomically publish rolling checkpoint and measurements" >&2; exit 1; }
    sleep $((attempt * 2))
  done
  printf '%s\n' "$state_commit" >"$prior"
  for file in "${sources[@]}"; do rm -- "$file"; done
  echo "Published $ARM seed $seed at update $step; rolling state $state_commit"
}
case "${1:-}" in
  restore) restore ;;
  publish) publish ;;
  *) echo "Usage: $0 restore|publish" >&2; exit 2 ;;
esac
