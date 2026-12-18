"""Optional MLE+MP hybrid. Fix q=1 and select an observed threshold via full-mixture scores."""
from pathlib import Path
import json
import numpy as np
from mle import candidates
from mp_ad import mp,AD,KS,write
from concurrent.futures import ProcessPoolExecutor

def hybrid(item):
    name,values=item
    x=np.array(values)
    info=[row for row in candidates(x) if row['h']>=10]
    u=np.array([row['cutoff'] for row in info])
    a=np.array([row['alpha'] for row in info])
    tail=-np.expm1((1-a[:,None])*np.maximum(0,np.log(x/u[:,None])))
    s=np.median(x)*np.geomspace(.02,8.,121)
    bulk=mp.mp_values(x[None,:],1.,s[:,None])[0]
    n=len(x)
    idx=(np.arange(n)+.5)/n
    weights=np.r_[.0001,.002,.005,.01,.02,.03,.04,.05,.075,np.arange(1,19)/20.]
    weights=np.unique(weights)
    scores=[]
    for f in weights:
        c=(1-f)*bulk[None,:,:]+f*tail[:,None,:]
        ks=np.max(np.abs(c-idx),axis=2)+.5/n
        z=np.clip(c,1e-12,1-1e-12)
        ad=-1-2*np.mean(np.log(z)*idx+np.log1p(-z)*(1-idx),axis=2)
        for measure,D in [('full_KS',ks),('full_AD',ad)]:
            i,j=np.unravel_index(np.argmin(D),D.shape)
            assert np.isclose(AD(c[i,j]),ad[i,j]) and np.isclose(KS(c[i,j]),ks[i,j])
            scores.append(dict(matrix=name,measure=measure,alpha=a[i],cutoff=u[i],h=info[i]['h'],mu=s[j],
                               weight=f,full_KS=ks[i,j],full_AD=ad[i,j],scale_bound=j in [0,len(s)-1],
                               weight_bound=f in [weights[0],weights[-1]]))
    return [min((row for row in scores if row['measure']==m),key=lambda r:r[m]) for m in ('full_KS','full_AD')]
if __name__=='__main__':
    data=json.loads(Path('../spectra.json').read_text())
    with ProcessPoolExecutor(4) as pool:
        write('hybrid.csv',sum(pool.map(hybrid,data.items()),[]))
