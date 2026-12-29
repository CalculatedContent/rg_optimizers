#!/usr/bin/env bash
# Execute on the VM with the existing persistent disk already mounted.
set -Eeuo pipefail
here=$(cd "$(dirname "$0")" && pwd)
disk=$(realpath "$1")
backend="$2"
[[ "$backend" == cpu || "$backend" == tpu || "$backend" == jax_cpu || "$backend" == gpu ]] || { echo "backend: cpu, tpu, jax_cpu, gpu"; exit 2; }
mountpoint -q "$disk" || { echo "Persistent data disk not mounted: $disk"; exit 1; }
envdir=$(realpath -m "${WW091_ENV:-$disk/wiki103-29m-ww091-envs/venv-$backend}")
[[ "$envdir" == "$disk/"* ]] || { echo "Environment must live on mounted data disk"; exit 1; }
[[ "$envdir" == "$disk/wiki103-29m-ww091-envs/"* ]] || { echo "Use a dedicated environment under $disk/wiki103-29m-ww091-envs"; exit 1; }
mkdir -p "$(dirname "$envdir")"
exec 9>>"$HOME/.wiki103-seed42.lock"
flock -n 9 || { echo "Original training lock held; refusing to interfere"; exit 1; }
exec 8>"$envdir.setup.lock"
flock -n 8 || { echo "Setup already active"; exit 1; }
python_bin="${PYTHON_BIN:-python3}"
"$python_bin" -c 'import sys; assert (3,11) <= sys.version_info[:2] <= (3,12), "Use Python 3.11 or 3.12"'
if [[ ! -x "$envdir/bin/python" ]]; then
    "$python_bin" -m venv "$envdir"
fi
py="$envdir/bin/python"
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
"$py" -m pip install --upgrade pip
"$py" -m pip install "torch==2.6.0" --index-url https://download.pytorch.org/whl/cpu
"$py" -m pip install "numpy>=2.0,<2.3" "scipy>=1.14,<1.16" \
    "weightwatcher @ git+https://github.com/CalculatedContent/WeightWatcher.git@bc8ce561b4952fbee1d4a0ac1bea52e3ad594645"
case "$backend" in
  tpu) "$py" -m pip install "${JAX_SPEC:-jax[tpu]==0.4.38}" -f https://storage.googleapis.com/jax-releases/libtpu_releases.html ;;
  gpu) "$py" -m pip install "${JAX_SPEC:-jax[cuda12]==0.4.38}" ;;
  jax_cpu) "$py" -m pip install "${JAX_SPEC:-jax[cpu]==0.4.38}" ;;
esac
"$py" -m pip check
"$py" "$here/replay.py" --doctor --backend "$backend"
WW091_TEST_BACKEND="$backend" "$py" -m unittest discover -s "$here" -p 'test_replay.py' -v
"$py" -m pip freeze > "$envdir/requirements.resolved.txt"
echo "WW 0.9.1 setup verified: $envdir"
