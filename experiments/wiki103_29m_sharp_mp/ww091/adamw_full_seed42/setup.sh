#!/usr/bin/env bash
# Isolated CPU environment, including PyTorch for safe checkpoint loading.
set -Eeuo pipefail
here=$(cd "$(dirname "$0")" && pwd)
job="$here/.work"
disk=/mnt/disks/rg-data
mkdir -p "$job"
exec 7>>"$job/setup.lock"
flock 7
export PYTHONNOUSERSITE=1 PIP_DISABLE_PIP_VERSION_CHECK=1
unset PYTHONPATH PYTHONHOME
pin=bc8ce561b4952fbee1d4a0ac1bea52e3ad594645
py="$job/venv/bin/python"
if [[ ! -f "$job/installed-$pin" || ! -x "$py" ]]; then
    if [[ ${WW29M_HOST_KIND:-local} == cpu ]]; then
        sudo apt-get -o DPkg::Lock::Timeout=240 -o Acquire::Retries=3 update -qq
        sudo env DEBIAN_FRONTEND=noninteractive apt-get -o DPkg::Lock::Timeout=240 -o Acquire::Retries=3 install -y -qq git python3-venv ca-certificates
    fi
    python_bin=''
    for candidate in python3.12 python3.11 python3 "$disk/wiki103-modern-attnres/venv-tpu-xla26/bin/python" "$disk/wiki103-seed42/venv-tpu-xla26/bin/python"; do
        if "$candidate" -c 'import sys,venv,ensurepip; assert (3,11)<=sys.version_info[:2]<=(3,12)' 2>/dev/null; then
            python_bin="$candidate"; break
        fi
    done
    if [[ -n "$python_bin" ]] && "$python_bin" -m venv "$job/venv"; then
        echo "Using $python_bin"
    else
        # TPU images can lack a recent Python with venv support.
        python3 -m pip install --target "$job/uv-tool" uv
        "$job/uv-tool/bin/uv" venv --python 3.12 --seed --allow-existing "$job/venv"
    fi
    "$py" -m pip install -q --upgrade pip
    "$py" -m pip install --retries 5 'torch==2.6.0' --index-url https://download.pytorch.org/whl/cpu
    mkdir -p "$job/ww-src"
    (
        cd "$job/ww-src"
        git init -q
        git config remote.origin.url https://github.com/CalculatedContent/WeightWatcher.git
        git fetch --depth=1 --filter=blob:none origin "$pin"
        [[ $(git rev-parse FETCH_HEAD) == "$pin" ]]
        git checkout FETCH_HEAD -- weightwatcher setup.py setup.cfg pyproject.toml README.md
    )
    "$py" -m pip install --retries 5 -r "$here/requirements.txt" "$job/ww-src"
    "$py" -m pip check
    "$py" -c 'import torch,weightwatcher as w; assert w.__version__=="0.9.1"; print(w.__version__,torch.__version__)'
    touch "$job/installed-$pin"
fi

"$py" -c 'import weightwatcher as w; assert w.__version__ == "0.9.1"'
