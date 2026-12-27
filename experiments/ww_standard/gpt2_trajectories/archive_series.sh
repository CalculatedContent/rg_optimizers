#!/usr/bin/env bash
set -euo pipefail
cd experiments/ww_standard/gpt2_trajectories
python run_series.py summary
(cd series && sha256sum -c SHA256SUMS --quiet)
git config user.name "github-actions[bot]"
git config user.email "41898282+github-actions[bot]@users.noreply.github.com"
git add -f -- series/
if ! git diff --cached --quiet; then
  git commit -m "Archive GPT2 series records from $GITHUB_RUN_ID-$GITHUB_RUN_ATTEMPT"
  git push origin "HEAD:refs/heads/$GITHUB_REF_NAME"
fi
python publish_series.py
