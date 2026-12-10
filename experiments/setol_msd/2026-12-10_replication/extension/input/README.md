# Frozen Tiny Shakespeare transfer checkpoints

This directory contains ten full-model NPZ exports and their source records. Each export has all 28 state-dict tensors, including the separately stored copy of the tied embedding in lm_head. Each seed folder has the original design.json, a checks.json metadata record, and final.npz. The seed IDs 1340 through 1344 are paired with the SGDM 20,000-step reference. They do not represent ten independent seeds.

- [AdamW endpoints at step 20,000](https://github.com/CalculatedContent/rg_optimizers/actions/runs/45393623223) come from commit 4b36ca8ec66db48f165a0060090e2cd70265cb4e. Each original artifact contains checkpoints.zip with checkpoint_20000.pt. The architecture and training design file match the SGDM reference, with the optimizer selected by arm. These are scheduled endpoints regardless of the validation-best checkpoint.
- [SGDM at step 100,000](https://github.com/CalculatedContent/rg_optimizers/actions/runs/46210513189) comes from commit 3a67296322a77b023fbcf0b609d88d6e1366526a. Each original artifact contains checkpoint_latest.zip with last.pt. These models continue training from the corresponding 20,000-step SGDM checkpoint. They retain the parent training history.

## Data split and checks

Both cohorts use four blocks, four heads, width 128, context length 64, a 65-character vocabulary and a fixed contiguous 90/5/5 split. The SHA-256 of the original text is 86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed. The last 5% was held out of training. The upstream authors already scored full models on this text. The AdamW archive records these values in endpoint.metrics.test and the long SGDM archive records them in the last history row under test. Both are copied into checks.json under final.test. The field final.loss records validation cross-entropy, which is distinct from the test loss.

The export script verifies each GitHub artifact SHA-256 checksum and each inner PyTorch file against the archived checksum. It parses a fixed tensor layout directly, without executing the checkpoint pickle, and compares the largest squared singular value of each recorded matrix to its training log. Every relative discrepancy was below 3.37 × 10⁻¹¹. The NumPy validation reconstruction in validation_check.csv covers all 55,769 validation targets per model. The absolute loss error was at most 2.38 × 10⁻⁸ nats per target, with all correct counts matching. The validation check uses validation text only.

## Rebuilding the exports

Each entry in artifacts.json includes the GitHub artifact ID, name, run, commit and SHA-256. The NPZs can be used directly after artifact expiration. To restore them from GitHub while the original artifacts remain available, run these commands from the directory containing export_archives.py using authenticated GitHub CLI, Python 3.12 and NumPy 2.3.5.

```bash
mkdir -p raw
python - <<'PY'
import json
from pathlib import Path
import subprocess
for entry in json.loads(Path('input/artifacts.json').read_text()):
    number = entry['artifact']
    with Path(f'raw/{number}.zip').open('wb') as out:
        subprocess.run(['gh', 'api', f'repos/CalculatedContent/rg_optimizers/actions/artifacts/{number}/zip'], stdout=out, check=True)
PY
python export_archives.py raw
```

To verify the full validation loss, run python input/verify_validation.py with MODEL_PATH set to the shakespeare directory from SETOL_replication.zip. It uses model.py and validation_ids.npy and requires SciPy and pandas in addition to NumPy.
