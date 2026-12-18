"""Load hashed spectra and pair-level controls from the same sources as Silverstein."""
import contextlib, csv, io, sys, hashlib
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run as common
from weightwatcher import WW_powerlaw as ww, WW_sharp_mp as mp
for mod,digest in [(ww,'5d36c6aab9cdf41b4432d395c50eba34cce57e0b0cc0f83d20284f8679a5e43e'),
                   (mp,'f9a896e1c4d69fa76cea12cbcc9d87314914d0d5d19ee2e1d79b72b125e4bdc9')]:
    assert hashlib.sha256(Path(mod.__file__).read_bytes()).hexdigest()==digest

HERE=Path(__file__).resolve().parent
OUT=HERE/'out'
OUT.mkdir(exist_ok=True)
def additive(rng,a,k,t):
    m=128-k
    b=rng.normal(size=(m,m))/np.sqrt(m)
    return np.sort(np.r_[np.linalg.eigvalsh(b@b.T),t*(1+rng.pareto(a-1,k))])
def cases():
    inputs={k:v for part in ['test','extra'] for k,v in common.inputs(part).items()}
    assert len(inputs)==1768
    for file in ['atlas','extra']:
        with (common.D/(file+'.csv')).open() as f:
            for r in csv.DictReader(f):
                label=r['label']
                yield label,inputs.pop(label),(int(r['m']),int(r['n'])),None,None
    assert not inputs
    for label,(x,held) in common.simulation().items():
        yield label,x,(128,128),held,common.TRUTHS[label.split(':')[1]]
    for i,(kind,a,k,t) in enumerate([('separated',2.5,32,6.),('overlap',2.,16,1.2),('sparse',2.,6,1.2)]):
        for j in range(32):
            rng=np.random.default_rng(930400+32*i+j)
            yield f'add:{kind}:{j}',additive(rng,a,k,t),(128,128),additive(rng,a,k,t),(a,k,t)
def baseline(job):
    label,x,shape,held,truth=job
    y=x[x>1e-12*np.max(x)]
    assert np.all(np.diff(y)>0)
    with contextlib.redirect_stdout(io.StringIO()):
        mle=ww.WWFit(y)
    base={k:float(mle.__dict__[k]) for k in ('alpha','xmin','D')}
    assert base['alpha']>1
    base.update(rank=len(mle.data))
    slope=None
    if len(y)>=12:
        s=mp.fit_sharp_mp(x,shape)
        slope={k:s[k] for k in ['q','alpha','tail_onset','bulk_mean','tail_weight','k','posterior_k','converged','score','overlap','alpha_at_bound']}
    return label,base,slope,mle.alphas,mle.Ds
