"""Check exact projection counts and identities, including predictor and latent KV."""
from collections import Counter
import csv
import json
from pathlib import Path
import re
import sys


def check(root):
    specification = json.loads(Path(__file__).with_name('new.json').read_text())
    lock = json.loads((root/'models.lock.json').read_text())
    with (root/'matrices.csv').open() as f:
        rows = list(csv.DictReader(f))
    for key, entry in lock.items():
        repo, label, blocks = specification[key]
        if entry['repo'] != repo or not entry.get('sha'):
            raise ValueError(f'Missing or inconsistent {key} revision')
        sel = [r for r in rows if r['key'] == key]
        expected = ('Q','KV_A','KV_B') if key=='moon-instruct' else ('Q','K')
        for role in expected:
            projections = [r for r in sel if r['role']==role]
            if len(projections) != blocks:
                raise ValueError(f'{label}: {len(projections)} {role} matrices, expected {blocks}')
            groups = Counter()
            for r in projections:
                block = int(re.search(r'\.(\d+)\.', r['matrix']).group(1))
                groups[(r['matrix'].startswith("predictor."),block)] += 1
            want = Counter((False,i) for i in range(40 if key=='vjepag' else blocks))
            if key=='vjepag':
                want.update((True,i) for i in range(12))
            if groups != want:
                raise ValueError(f'Incomplete or duplicate block identities for {label} {role}')
            print(label, role, blocks, 'verified')
        if key == 'moon-instruct' and any(r['role']=='K' for r in sel):
            raise ValueError('Unexpected standalone key')
    print('Checked',len(lock),'new checkpoints')


if __name__=='__main__':
    check(Path(sys.argv[1]))
