"""Replay the 120 validation-selected Shakespeare K/Q observations directly."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path('experiments/estimator_paper_093/boot').resolve()))
from runner import load, observe, csvwrite

rows, spectra = load()
keys = sorted(k for k,r in rows.items() if r['group'] in ('AdamW', 'SGDM', 'Muon')
              and int(k.split('_')[3]) in (2,3,8,9,14,15,20,21))
assert len(keys) == 120 and all(rows[k]['m']==rows[k]['n']==128 for k in keys)
attempts = [item for k in keys for item in observe((rows[k],spectra[k]))]
assert len(attempts)==360
csvwrite(Path('results/observed.csv'), attempts)
