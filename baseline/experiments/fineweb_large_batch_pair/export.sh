#!/usr/bin/env bash
# Called with the run as the current directory. Serialize one committed observer generation.
set -euo pipefail
destination=${1:?archive path}
test -f tracking/EXPORTS.json
exec 8< tracking/.collect.lock
flock -s 8
files=(config.json manifest.json data_receipts.json TRAINING_STATUS.json TRACKING_STATUS.json
       tracking/layers.csv tracking/summary.csv tracking/groups.csv tracking/EXPORTS.json
       tracking/measurements tracking/receipts)
[[ ! -f tracking/EXPECTED_STEPS.json ]] || files+=(tracking/EXPECTED_STEPS.json)
[[ ! -f TRAINING_DONE ]] || files+=(TRAINING_DONE metrics.jsonl)
tar czf "$destination" "${files[@]}"
