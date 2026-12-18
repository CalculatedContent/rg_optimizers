"""Rebuild atlas.json and atlas.csv from the archived K/Q atlas.

python collect_atlas.py /path/to/rg_optimizers/experiments/kq_atlas/results
Repository CalculatedContent/rg_optimizers, branch experiment/kq-atlas-093.
digest = SHA-256 over ascending little-endian float64 eigenvalues exactly as stored.
No filtering. near_zero counts x <= 1e-12 * max(x), including exact zeros.
raw_min is the pre-clipping minimum reported by each saved spectrum.
The first record with a given digest is canonical; later records reference it
via duplicate_of. Matrix labels K0,...,Q3 are the eight Muon-control finals.
"""
import argparse
import collections
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

BRANCH = 'experiment/kq-atlas-093'
PREFIX = 'experiments/kq_atlas/results'
FIELDS = 'group seed stage step block role n m source ppl raw_min zeros'.split()
KEYS = 'group seed stage step block role n m'.split()
GROUPS = ['AdamW','JEPA-1k','JEPA-22k','Modern29M','Muon-control',
          'Muon-hold005','Muon-hold010','Muon-hold020','Muon-momentum99','SGDM']


def key(record):
    return tuple(str(record[k]) for k in KEYS)


def collect(root):
    ref = collections.defaultdict(list)
    with (root/'report'/'measurements.csv').open() as f:
        for r in csv.DictReader(f):
            ref[key(r)].append((r['method'],r['digest']))
    arrays, manifest, seen = {}, [], {}
    for group in GROUPS:
        name = group+'.jsonl'
        with (root/name).open() as f:
            for line,text in enumerate(f,1):
                rec = json.loads(text)
                assert rec['group']==group and rec['role'] in ('K','Q')
                short = f"{rec['role']}{rec['block']}"
                label = (short if group=='Muon-control' and rec['stage']=='final' else
                         f"{group}_{rec['seed']}_{rec['stage']}_{short}")
                assert label not in arrays
                x = np.asarray(rec['x'],dtype='<f8')
                assert x.shape == (min(rec['m'],rec['n']),) and np.isfinite(x).all()
                assert np.all(np.diff(x)>0) and x[0]>=0 and (x==0).sum()==rec['zeros']
                digest = hashlib.sha256(x.tobytes()).hexdigest()
                matches = ref.pop(key(rec))
                assert len(matches)==3 and set(matches)=={(m,digest) for m in ('MLE','Slope-MP','Silverstein')}, label
                arrays[label] = x.tolist()
                manifest.append(dict(label=label, **{k:rec[k] for k in FIELDS},
                                     near_zero=int(np.sum(x<=1e-12*x[-1])),
                                     digest=digest, duplicate_of=seen.get(digest,''),
                                     branch=BRANCH,path=f'{PREFIX}/{name}',line=line))
                seen.setdefault(digest,label)
    assert not ref and len(arrays)==392
    return arrays,manifest


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('results_dir',type=Path)
    arrays,rows=collect(p.parse_args().results_dir)
    out=Path(__file__).resolve().parent
    with (out/'atlas.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out/'atlas.json').write_text(json.dumps(arrays,separators=(',',':'),allow_nan=False)+'\n')
    print(len(arrays),'spectra,',sum(len(x) for x in arrays.values()),'eigenvalues,',
          sum(bool(r['duplicate_of']) for r in rows),'duplicates')
