#!/usr/bin/env bash
# Run within this checkout. "local" never uses gcloud or pushes results.
set -Eeuo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
action=${1:-local}
if [[ "$action" != local && "$action" != worker ]]; then
    exec bash "$here/cloud.sh" "$@"
fi
job="$here/.work"
mkdir -p "$job" "$here/results"
exec 8>>"$job/analysis.lock"
flock -n 8 || { echo "This analysis is already running."; exit 1; }
ww_exit_status() {
    local result=$?
    if (( result )); then echo "FAILED (exit $result)" > "$job/STATE"; fi
}
trap ww_exit_status EXIT
echo RUNNING > "$job/STATE"
exec 9>>"$HOME/.wiki103-seed42.lock"
flock -n 9 || { echo "Training or another replay is active."; exit 1; }
disk=/mnt/disks/rg-data
if [[ $action == worker ]]; then
    bash "$here/mount-data.sh" "$job/disk"
    disk=$(cat "$job/disk")
fi
root=${2:-"$disk/wiki103-modern-attnres/runs/adamw-modern-attnres-b128-lr0.001-e50"}
[[ -d "$root" ]] || { echo "Missing checkpoint directory $root"; exit 1; }
root=$(realpath "$root")
echo "Source $root"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONNOUSERSITE=1 MPLBACKEND=Agg
unset PYTHONPATH PYTHONHOME
bash "$here/setup.sh"
py="$job/venv/bin/python"
out=$(mktemp -d "$job/results.XXXXXXXX")
"$py" -m pip list --format=freeze > "$out/versions.txt"
git -C "$here" rev-parse HEAD > "$out/rg_revision.txt"
"$py" -u "$here/analysis.py" "$root" "$out"
(
    cd "$out"
    for file in layers.csv vectors.csv modes.csv.gz matched.csv coverage.json refits.csv.gz spectra.npz attention.pdf appendix.tex provenance.json; do
        [[ -s "$file" ]] || { echo "Missing $file"; exit 1; }
    done
    gzip -t refits.csv.gz modes.csv.gz
    sha256sum -- * > "$job/manifest.tmp"
    mv "$job/manifest.tmp" SHA256SUMS
    sha256sum --check --quiet SHA256SUMS
)
step=$("$py" -c 'import json,sys; print("step-%08d" % json.load(open(sys.argv[1]))["step"])' "$out/coverage.json")
dest="$here/results/$step"
if [[ -e "$dest" ]]; then
    dest="$dest-$(date -u +%Y%m%dT%H%M%SZ)"
fi
mv -T "$out" "$dest"
echo "Verified local results in $dest"
if [[ $action == worker ]]; then
    tar -czf "$job/transfer.tmp" -C "$here/results" "$(basename "$dest")"
    mv "$job/transfer.tmp" "$job/ww29m-results.tar.gz"
    (cd "$job"; sha256sum ww29m-results.tar.gz > ww29m-results.tar.gz.sha256)
fi
echo COMPLETE > "$job/STATE"
echo COMPLETE
