"""Prepare distinct rank interventions from sibling benchmark outputs or a supplied rank table."""
import csv, gzip
from weights import HERE
from plan import groups
from collections import defaultdict,Counter

def rows(p):
    with (gzip.open(p,'rt') if str(p).endswith('.gz') else open(p)) as f:
        yield from csv.DictReader(f)

def proposals(files=()):
    ref={r['label']:int(r['m']) for rr in groups().values() for r in rr}
    out=defaultdict(dict)
    def add(label,method,value):
        if label not in ref or not value or str(value).lower()=='nan':return
        rank=round(float(value))
        if not 0<=rank<=ref[label]: raise ValueError((label,method,rank))
        if method in out[label] and out[label][method]!=rank: raise ValueError(('duplicate',label,method))
        out[label][method]=rank
    if files:
        for p in files:
            for r in rows(p):
                if r.get('status','ok')=='ok':add(r['label'],r['method'],r['rank'])
        return out
    root=HERE.parent
    for p in sorted((root/'tail/out').glob('*.csv.gz')):
        if not p.name.startswith(('MLE_','Slope_')):continue
        for r in rows(p):
            if r['status']=='ok':add(r['label'],r['method'],r['rank'])
    for p in sorted((root/'out').glob('matrices_*.csv')):
        for r in rows(p):add(r['label'],'grid_'+r['rule'],r['k'])
    p=root/'out/square.csv'
    if p.exists():
        for r in rows(p):add(r['label'],'dense_'+r['rule'],r['k'])
    p=root/'logbands/fits.csv.gz'
    if p.exists():
        for r in rows(p):
            if r['method'].startswith('log_'):add(r['label'],'grid_'+r['method'],r['k'])
    p=root/'logbands/dense_muon.csv.gz'
    if p.exists():
        for r in rows(p):
            if r['method'].startswith('log_'):add(r['label'],'dense_'+r['method'],r['k'])
    # Fixed rank controls give each family reference distortions at common budgets.
    for k,n in ref.items():
        add(k,'fixed_eighth',max(1,round(n/8)))
        add(k,'fixed_half',max(1,round(n/2)))
    sol={}
    for p in sorted((root/'starts/out').glob('starts_*.csv.gz')):
        for r in rows(p):
            if r['status']=='ok':
                sol[r['label'],r['method']]=r['rank']
                add(r['label'],'refine_'+r['method'],r['rank'])
    p=root/'starts/out/pooled_choices.csv.gz'
    if p.exists():
        for r in rows(p):
            if r['status']=='ok' and (r['label'],r['source']) in sol:
                add(r['label'],'refine_'+r['method'],sol[r['label'],r['source']])
    return out

if __name__=='__main__':
    import sys
    d=proposals(sys.argv[1:])
    print(len(d),'matrices',sum(map(len,d.values())),'proposals',sum(len(set(m.values())) for m in d.values()),'distinct interventions')
    print(Counter(k for v in d.values() for k in v))
    with gzip.open(HERE/'ranks.csv.gz','wt') as f:
        w=csv.writer(f);w.writerow(['label','method','rank'])
        for label,m in sorted(d.items()):
            for k,v in sorted(m.items()):w.writerow([label,k,v])
