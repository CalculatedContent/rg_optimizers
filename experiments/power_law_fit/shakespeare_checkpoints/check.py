"""Ensure all baseline checkpoints and all exported architecture states were fit."""
from pathlib import Path
import csv, collections,sys
d=Path(sys.argv[1])
g=collections.defaultdict(list)
with (d/'sharp_mp.csv').open() as f:
    for r in csv.DictReader(f):
        g[(r['arm'],int(r['seed']),int(r['step']))].append(r)
assert all(len(rows)==len(set(r['matrix'] for r in rows))==26 for rows in g.values())
for seed in range(1340,1345):
    for arm,steps in [('AdamW',[0,2000,*range(20000,100001,20000)]),('SGDM',[0,2000,*range(20000,100001,10000),200000])]:
        for step in steps:assert (arm,seed,step) in g,(arm,seed,step)
        assert any(k[:2]==(arm,seed) and v[0]['kind']=='best' for k,v in g.items())
for arm,best in [('m3_qk',19000),('m3_full',16000),('realformer',16000),('bounded_streams',19000),('qk_projection_mix',17500)]:
    for step in (0,best,20000):assert (arm,1340,step) in g
assert ('SGDM',1344,19000) in g
print('Verified coverage by arm',collections.Counter(k[0] for k in g))
print('Trained fit status',collections.Counter(r['status'] for k,v in g.items() if k[2]>0 for r in v))
