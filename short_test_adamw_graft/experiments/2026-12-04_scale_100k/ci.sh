#!/usr/bin/env bash
set -euo pipefail

source_run=47439551590
source_branch=shakespeare-scale-optimizers-20261204
source_dir=short_test_adamw_graft/experiments/2026-12-04_scale_optimizers
case "$ARM" in kronh|muonh) ;; *) exit 2 ;; esac

wait_source() {
  local jobs ready terminal all_archived seed file
  jobs=$(mktemp)
  for (( attempt=0; attempt<330; attempt++ )); do
    if ! gh api "repos/$GITHUB_REPOSITORY/actions/runs/$source_run/jobs?filter=latest&per_page=100" > "$jobs"; then
      sleep 60
      continue
    fi
    ready=$(jq --arg arm "$ARM" '[.jobs[] | select(.name | startswith($arm + " seed ")) | select(.conclusion == "success")] | length' "$jobs")
    if (( ready == 5 )); then
      echo "All five $ARM source jobs completed successfully."
      return
    fi
    echo "$ready of five $ARM source jobs ready"
    terminal=$(jq --arg arm "$ARM" '[.jobs[] | select(.name | startswith($arm + " seed ")) | select(.status == "completed" and .conclusion != "success")] | length' "$jobs")
    if (( terminal > 0 )); then
      all_archived=true
      for seed in 1340 1341 1342 1343 1344; do
        file="$source_dir/runs/$ARM/seed_$seed/execution.json"
        if ! gh api --silent "repos/$GITHUB_REPOSITORY/contents/$file?ref=$source_branch"; then
          all_archived=false
          break
        fi
      done
      if [[ "$all_archived" == true ]]; then return; fi
      echo "Source job failed; waiting for its recovery run."
    fi
    sleep 60
  done
  echo "Timed out waiting for all five $ARM source checkpoints." >&2
  return 1
}

wait_priority() {
  local jobs count failures
  jobs=$(mktemp)
  for (( attempt=0; attempt<330; attempt++ )); do
    if ! gh api --paginate --slurp "repos/$GITHUB_REPOSITORY/actions/runs/$GITHUB_RUN_ID/jobs?filter=latest&per_page=100" > "$jobs"; then
      sleep 60
      continue
    fi
    # Jobs in nested reusable workflows carry their parent arm name.
    count=$(jq '[.[].jobs[] | select((.name | ascii_downcase | contains("psgd")) and (.name | contains("to 40000"))) |
      select(any(.steps[]?; .name == "Continue the saved optimizer and evaluate every 500 updates" and
        (.status == "in_progress" or .conclusion == "success" or .conclusion == "failure")))] | length' "$jobs")
    if (( count >= 5 )); then
      echo "All five PSGD continuations entered training. MuonH can start."
      return
    fi
    failures=$(jq '[.[].jobs[] | select(.name | ascii_downcase | contains("psgd")) |
      select(.conclusion == "failure" or .conclusion == "cancelled" or .conclusion == "timed_out")] | length' "$jobs")
    if (( failures > 0 )); then
      echo "::warning::A PSGD job needs recovery. Allowing the independent MuonH seeds to continue."
      return
    fi
    echo "$count of five PSGD 40k jobs have entered training."
    sleep 60
  done
  echo "Timed out waiting for the PSGD training steps." >&2
  return 1
}

restore_seed() {
  local work="$EXP/runs/$ARM/seed_$SEED" origin="$source_dir/runs/$ARM/seed_$SEED" file
  mkdir -p "$work"
  if [[ -s "archive/$work/last.pt" ]]; then
    cp -a "archive/$work/." "$work/"
    test -s "$work/provenance.json"
    return
  fi
  if [[ "$END" != 40000 ]]; then
    echo "The preceding stage did not publish a usable state for $ARM seed $SEED." >&2
    return 1
  fi
  mkdir -p "$origin"
  if ! gh run download "$source_run" --repo "$GITHUB_REPOSITORY" --name "scale-$ARM-$SEED" --dir "$origin"; then
    # The parent archive remains usable after the run's artifacts expire.
    git fetch --depth=1 --no-tags --filter=blob:none origin "refs/heads/$source_branch"
    for file in design.json checkpoint_hashes.json checkpoints.zip result.json execution.json; do
      git show "FETCH_HEAD:$origin/$file" > "$origin/$file"
    done
  fi
  for file in design.json checkpoint_hashes.json checkpoints.zip result.json execution.json; do
    test -s "$origin/$file"
  done
}

publish() {
  if git diff --cached --quiet; then return; fi
  git config user.name 'github-actions[bot]'
  git config user.email '41898282+github-actions[bot]@users.noreply.github.com'
  git commit -m "Archive $1 (run $GITHUB_RUN_ID)"
  # The other arm owns disjoint paths and can publish at the same time.
  for attempt in 1 2 3 4 5; do
    git fetch --no-tags --filter=blob:none origin "refs/heads/$GITHUB_REF_NAME"
    git rebase FETCH_HEAD
    if git push origin "HEAD:refs/heads/$GITHUB_REF_NAME"; then return; fi
    sleep "$(( attempt * 3 ))"
  done
  return 1
}

archive_seeds() {
  local src dst seed got=0 previous current
  for seed in 1340 1341 1342 1343 1344; do
    src="$RUNNER_TEMP/stage-artifacts/scale-long-$ARM-$END-$seed"
    if [[ ! -s "$src/last.pt" || ! -s "$src/provenance.json" ]]; then continue; fi
    dst="$EXP/runs/$ARM/seed_$seed"
    mkdir -p "$dst"
    previous=0
    current=20000
    if [[ -s "$dst/progress.json" ]]; then previous=$(jq -er '.step' "$dst/progress.json"); fi
    if [[ -s "$src/progress.json" ]]; then current=$(jq -er '.step' "$src/progress.json"); fi
    if (( current >= previous )); then cp -a "$src/." "$dst/"; fi
    if (( current >= END || previous >= END )); then got=$(( got + 1 )); fi
    git add --sparse -f "$dst"
  done
  publish "$ARM seed checkpoints through stage $END"
  if [[ "$TRAIN_STATUS" == success && "$got" -ne 5 ]]; then
    echo "Only $got of five checkpoint artifacts reached $END." >&2
    return 1
  fi
}

case "${1:-}" in
  wait) wait_source ;;
  priority) wait_priority ;;
  restore) restore_seed ;;
  archive) archive_seeds ;;
  publish) publish "${2:?commit description required}" ;;
  *) exit 2 ;;
esac
