"""Verify the frozen report data or an independent run. No WW import required."""
import json,hashlib
from pathlib import Path
import pandas as pd
import numpy as np
out=Path('out')
def read(name):
    return pd.read_csv(out/(name+'.csv'),float_precision='round_trip')
x=read('spectrum').eigenvalue.to_numpy(dtype='<f8')
assert np.all(np.diff(x)>0) and len(x)==128
digest=hashlib.sha256(x.tobytes()).hexdigest()
assert digest=='c5ed3eed0e3ed96b2bde28f273c30ff5ed47bee518fe86928908ec8472ac5ee3'
s=read('solutions')
assert len(s)==32 and not s.duplicated(['run','no']).any()
p=read('paths')
f=np.load(out/'curves.npz')
ix=np.searchsorted(f['lambda'],x)
np.testing.assert_array_equal(f['lambda'][ix],x)
def ks(F):
    c=(F[1:]-F[0])/(1-F[0])
    n=len(c)
    return max(np.max(np.arange(1,n+1)/n-c),np.max(c-np.arange(n)/n))
for key,d in s.groupby('run'):
    record=json.load(open(out/(key+'.json')))
    assert record['digest']==digest and record['winner']==2
    assert len(d)==8 and d.converged.all()
    assert d[d.winner].no.tolist()==[3] and d.loc[d.tail_ks.idxmin(),'no']==3
    w=d[d.winner].iloc[0]
    assert w.k==(6 if key[1]=='A' else 122)
    print(key, 'start',w.no,'alpha',w.alpha,'KS',w.tail_ks,'k',w.k)
    for r in d.itertuples():
        name=key+str(r.no)
        best=p[(p.run==key)&(p.no==r.no)].iloc[-1]
        assert abs(best.alpha-r.alpha)<1e-8
        assert round(128*r.population_fraction)==r.k
        assert abs(ks(f[name][ix][-14:])-r.tail_ks)<1e-9
        err=4*(f[name+'_fit'][ix]-(np.arange(128)+.5)/128)
        assert abs((np.sqrt(1+err**2)-1).sum()-r.cost)<1e-8
r=read('comparison').set_index('model')
for m in r.index:
    F=f[m][ix]
    for h in [13,14]:
        assert abs(ks(F[-h-1:])-r.loc[m,'ks'+str(h)])<1e-8
assert r.loc['AA3','ks13'] < r.loc['BB3','ks13']
assert r.loc['AA3','ks14'] > r.loc['BB3','ks14']
assert r.loc['two','cost'] < r.loc['BB3','cost'] < r.loc['AA3','cost']
assert len(read('profile'))==60 and len(read('controls'))==10000
assert len(read('sweep_sweep'))==49
for setting in 'AB':
    d=read('precision_'+setting)
    assert len(d)==44 and d.groupby(['bisections','step_floor']).size().eq(11).all()
    for t,seed in enumerate('AB'):
        v=d[(d.bisections==34)&(d.step_floor==0)&(d.t==t)].iloc[0]
        w=s[s.winner&(s.run==setting+seed)].iloc[0]
        assert abs(v.alpha-w.alpha)<1e-7
        print('precision control',setting,seed,d[d.t==t].alpha.to_list())
print('All checks passed.')
