"""Validate matched streams, pre-repetition controls and aligned alpha data."""
import json,csv,collections
from pathlib import Path
def merge(name):
    paths=sorted(Path('repetition').glob(name+'_*.csv'))
    assert len(paths)==10
    r=[a for p in paths for a in csv.DictReader(p.open())]
    with open(name+'.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(r[0]));w.writeheader();w.writerows(r)
    return r
def key(r):return (r['seed'],r['arm'],int(r['step']))
rows=merge('points')
points={key(r):r for r in rows}
assert len(rows)==len(points)==110
for seed in map(str,range(1340,1345)):
    rep,fresh=[json.load(open(f'repetition/order_{seed}_{a}.json')) for a in ['repeat','fresh']]
    assert rep[:500]==fresh[:500] and len(set(fresh))==8000 and len(set(rep))==500
    for st in [16,31]:
        left,right=[points[seed,a,st] for a in ['repeat','fresh']]
        assert left['base_sha']==right['base_sha']
        for k in ('shared_acc','val_acc','blind_acc'):
            assert abs(float(left[k])-float(right[k]))<1e-6
    for arm in ['repeat','fresh']:
        assert int(points[seed,arm,32]['repeats'])==(12 if arm=='repeat' else 0)
fits=merge('fits')
assert len(fits)==5720
cnt=collections.Counter((key(r),r['comparison']) for r in fits)
assert len(cnt)==220 and set(cnt.values())=={26}
assert all(r['kind']=='dW' and r['api']=='base_model' and r['weight_sha']==points[key(r)]['weight_sha'] for r in fits)
print('Matched guard comparison verified.',len(points),'checkpoints,',len(fits),'matrix updates.')
