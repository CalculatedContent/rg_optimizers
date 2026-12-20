"""Independently check the archived fit formulas and paired coverage."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def audit(root):
    counts = Counter()
    keys = set()
    ww_errors = []
    for group in sorted((root/'shards').glob('*')):
        sig = json.loads((group/'complete.json').read_text())
        with (group/'fits.csv').open() as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == sig['n']
        with np.load(group / "spectra.npz", allow_pickle=False) as z:
            assert len(rows) == len(z.files)
            for r in rows:
                key = r['key'], r['matrix']
                assert key not in keys
                keys.add(key)
                counts['matrices'] += 1
                x = z[r['spectrum']]
                assert hashlib.sha256(x.tobytes()).hexdigest() == r['spectrum_sha256']
                assert x.shape == (min(int(r['rows']), int(r['cols'])),)
                assert np.isfinite(x).all() and x[0]>=0 and (x[1:]>=x[:-1]).all()
                y = x[x > 1e-12 * max(1e-300, x[-1])]
                assert y.size == int(r['numerical_rank'])
                ww_ok = r['ww_status']=='ok'
                slope_ok = r['slope_status']=='ok'
                counts['ww_ok'] += int(ww_ok)
                counts['slope_ok'] += int(slope_ok)
                counts['slope_nonconverged'] += int(r['slope_status']=='nonconverged')
                if ww_ok:
                    c = float(r['ww_cutoff'])
                    tail = y[y>=c]
                    assert tail.size==int(r['ww_k'])
                    # Small-N fits use a different correction. Tied minima
                    # can make the stored threshold include extra values.
                    if len(y)>=20 and np.sum(tail==c)==1:
                        a = 1 + tail.size / np.log(tail/c).sum()
                        ww_errors.append(abs(a - float(r['ww_alpha'])))
                        if not np.isclose(a, float(r['ww_alpha']), rtol=1e-7, atol=1e-9):
                            raise ValueError(f"MLE discrepancy {key}, {a}, {r['ww_alpha']}")
                        counts['ww_formula_checked'] += 1
                if r.get('slope_cutoff'):
                    edge = float(r['slope_mu'])*(1+np.sqrt(float(r['slope_q'])))**2
                    assert np.isclose(float(r['slope_edge']), edge)
                    u = max(float(r['slope_onset']), edge)
                    assert np.isclose(float(r['slope_cutoff']), u)
                    assert int(r['slope_h']) == int((y>=u).sum())
                    counts['slope_cutoff_checked'] += 1
                selected = ww_ok and slope_ok and int(r['slope_k'])>=1 and int(r['slope_h'])>=10
                assert (r['paired']=='True') == selected
                counts['paired'] += int(selected)
    if not counts:
        raise ValueError("No shards")
    print(json.dumps({**counts,'max_absolute_mle_difference':max(ww_errors, default=None)},indent=2))


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
