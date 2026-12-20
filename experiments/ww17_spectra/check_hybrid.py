"""Require complete attention coverage for each architecture."""
import csv
from collections import Counter
import json
from pathlib import Path
import re
import sys
from decoder import HYBRID, KIMI_MLA


def check(path):
    specs = json.loads(Path(__file__).with_name('hybrid.json').read_text())
    locks = json.loads((path/'models.lock.json').read_text())
    with (path/'matrices.csv').open() as f:
        rows = list(csv.DictReader(f))
    for key,meta in locks.items():
        repo,label,n = specs[key]
        if meta.get('repo') != repo or 'error' in meta:
            raise ValueError(f'Unexpected or missing repository {key}')
        matrix = [r for r in rows if r['key']==key]
        want = Counter()
        for i in range(n):
            if repo in HYBRID:
                width,heads,kv,_ = HYBRID[repo]
                if i%4==3:
                    dims = {'Q':heads*256, 'K':kv*256, 'attention_gate':heads*256}
                else:
                    dims = {'Q':2048,'K':2048}
            elif key=='kimi-48b':
                width=2304
                dims = ({'Q':6144,'KV_A':576,'KV_B':8192} if i in KIMI_MLA
                        else {'K':4096,'Q':4096})
            elif key=='q3-8b':
                width=4096
                dims={'Q':4096,'K':1024}
            else:
                raise ValueError(key)
            for role,size in dims.items():
                want[i,role,size,512 if role=='KV_B' else width] += 1
        found=Counter()
        for r in matrix:
            if r['role'] not in ('Q','K','KV_A','KV_B','attention_gate'):
                continue
            i=int(re.search(r'layers\.(\d+)\.', r['matrix']).group(1))
            found[i,r['role'],int(r['rows']),int(r['cols'])] += 1
        if found!=want:
            raise ValueError(f'{label}: missing {list((want-found).items())[:5]}, extra {list((found-want).items())[:5]}')
        print(label, n, 'blocks with expected dimensions. Routed expert matrices:',
              sum(r['role']=='expert' for r in matrix))
    print('Checked all',len(locks),'checkpoints')


if __name__=='__main__':
    check(Path(sys.argv[1]))
