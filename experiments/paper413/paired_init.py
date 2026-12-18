"""Same-process control for hardware-dependent synthetic input hashes.

Run beside run.py after pin_replay.py and full_ad_replay.py sim. Copy
the pinned default run.py to default_run.py before the latter command.
"""
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
import hashlib
from pathlib import Path
import sys

import run
import default_run
import pandas as pd


def one(key):
    data = run.make(key)
    original = data[0]['spectrum_sha256']
    out = []
    for engine, label in [(default_run, 'sharp_mp'), (run, 'full_ad')]:
        assert hashlib.sha256(data[1].tobytes()).hexdigest() == original
        row = engine.evaluate("Silverstein", *data)
        if row['status']=='ok':
            assert row['init_source']==label
        if label=='full_ad':
            assert row['grid_candidates']==13300 and row['n_starts']==1
        out.append(dict(row, initializer=label))
    return out


if __name__=='__main__':
    run.check_code()
    default_run.check_code()
    dest = Path(sys.argv[1])
    dest.mkdir(parents=True, exist_ok=True)
    tasks = sorted(run.design(), key=lambda k: k[1]/k[2])
    for aspect in {k[1]/k[2] for k in tasks}:
        run.ss._ad_bank(aspect)
    rows = []
    with ProcessPoolExecutor(max_workers=int(sys.argv[2]),mp_context=mp.get_context('fork')) as pool:
        for i,records in enumerate(pool.map(one,tasks,chunksize=2),1):
            rows.extend(records)
            if i%100==0:
                print(i, len(tasks), flush=True)
    d=pd.DataFrame(rows)
    assert len(d)==11640 and d.matrix_id.nunique()==5820
    assert not d.duplicated(['matrix_id','initializer']).any()
    print(pd.crosstab(d.initializer,d.status))
    d.to_csv(dest/'initializer_pairs.csv.gz',index=False)
