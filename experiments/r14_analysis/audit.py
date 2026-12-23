"""Run python audit.py <directory containing unpacked R14 artifacts>."""
import csv, math, sys
from pathlib import Path
import numpy as np

counts={'gpt2':(72,2),'smol':(210,1),'tiny':(154,2),'llama':(112,1),'gemma':(182,1)}
def audit(folder):
    key=folder.name
    targets=np.load(folder/'ids.npy')[:,1:]
    assert targets.shape==(64,256)
    rows=list(csv.DictReader(open(folder/'scores.csv')))
    assert len({r['name'] for r in rows})==len(rows)==sum(counts[key])+3
    assert tuple(sum(r['kind']==g for r in rows) for g in ('block','external'))==counts[key]
    windows={}
    for row in rows:
        n=row['name']
        with np.load(folder/(n+'.npz')) as data:
            x=data['loss']
            assert x.shape==targets.shape and np.isfinite(x).all()
            assert int((data['prediction']==targets).sum())==int(row['correct'])
            assert abs(x.mean()-float(row['loss']))<1e-9
            assert abs(math.log(float(row['ppl']))-x.mean())<1e-9
            windows[n]=x.mean(1)
    b=windows['dense']
    for scope in ('blocks','full'):
        group=[r for r in rows if r['kind']=='block' or (scope=='full' and r['kind']=='external')]
        changes=np.stack([windows[r['name']]-b for r in group])
        s=changes.sum(0)
        j=windows[scope]-b
        resid=j-s
        lo,hi=np.quantile(np.random.default_rng(1340).choice(resid,(10000,64)).mean(1),[.025,.975])
        top=group[changes.mean(1).argmax()]
        yield dict(model=key,scope=scope,matrices=len(group),dense_loss=b.mean(),dense_ppl=np.exp(b.mean()),
                   sum_delta=s.mean(),additive_ppl=np.exp((b+s).mean()),joint_loss=windows[scope].mean(),
                   joint_ppl=np.exp(windows[scope].mean()),joint_delta=j.mean(),ratio=j.mean()/s.mean() if abs(s.mean())>1e-10 else '',
                   residual=resid.mean(),lo95=lo,hi95=hi,positive_windows=int((resid>0).sum()),
                   largest_single=top['name'],largest_single_delta=top['delta'],largest_single_ppl=top['ppl'])
if __name__=='__main__':
    found={}
    for file in Path(sys.argv[1]).rglob('scores.csv'):
        if file.parent.name in counts:
            assert file.parent.name not in found
            found[file.parent.name]=list(audit(file.parent))
    assert set(found)==set(counts),set(counts)-set(found)
    writer=csv.DictWriter(sys.stdout,fieldnames=found['gpt2'][0])
    writer.writeheader()
    for key in counts: writer.writerows(found[key])
