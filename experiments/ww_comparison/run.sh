#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
python analysis.py
python viewer.py & view_pid=$!
python distance.py & distance_pid=$!
python pair_check.py && python synthesis.py
wait "$view_pid"
wait "$distance_pid"
python draw.py
python validate.py
