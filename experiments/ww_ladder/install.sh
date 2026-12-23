#!/usr/bin/env bash
set -euo pipefail
python -m pip install --disable-pip-version-check --retries 5 --index-url https://download.pytorch.org/whl/cpu torch==2.9.1
python -m pip install --disable-pip-version-check --retries 5 --prefer-binary -r requirements.txt
python -m pip freeze > environment.txt
python - <<'PY'
from ladder.metrics import ww,WW_SHA
from pathlib import Path
import os
assert ww.__version__=='0.9.4' and WW_SHA==os.environ['WW_REF']
assert Path(ww.__file__).resolve().is_relative_to(Path(os.environ['PYTHONPATH']).resolve())
print(ww.__file__,ww.__version__,WW_SHA)
PY
