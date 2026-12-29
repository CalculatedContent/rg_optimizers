#!/bin/bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
grep -q avx512f /proc/cpuinfo || { echo "Need AVX512F for SkylakeX"; exit 1; }
export OPENBLAS_CORETYPE=SkylakeX
old=(env OPENBLAS_CORETYPE=Haswell NPY_DISABLE_CPU_FEATURES=AVX512F,AVX512_SKX,AVX512_CLX,AVX512_CNL,AVX512_ICL)
for s in A B; do
    "${old[@]}" python diagnose.py A "$s" &
    pid=$!
    python diagnose.py B "$s"
    wait "$pid"
done
"${old[@]}" python sweep.py A &
pid=$!
python sweep.py B
wait "$pid"
python sweep.py sweep
python profile.py
python controls.py
python score.py
"${old[@]}" python precision.py A &
pid=$!
python precision.py B
wait "$pid"
python verify.py
