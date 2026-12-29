"""Check scale discretization for KS, grid sensitivity, and historical K1 fits."""
from pathlib import Path
import csv
import json
import numpy as np
from bank import N,MODELS,ALPHAS,COUNTS,RATIOS,forward
from search import OUT,RULES,scores,ks,save,OFFSETS

def ks_scale(x,z,F):
    """Minimum two-sided KS in scale via crossing of its monotone sides."""
    n=x.shape[-1]
    right=np.arange(1,n+1)/n
    anchor=np.median(x,axis=-1)/np.interp(.5,F,z)
    l,u=anchor*np.exp(-8),anchor*np.exp(8)
    for _ in range(36):
        m=np.sqrt(l*u)
        p=np.interp(x/m[...,None],z,F,left=0.,right=1.)
        diff=right-p
        up=diff.max(axis=-1)<1/n-diff.min(axis=-1)
        l=np.where(up,m,l)
        u=np.where(up,u,m)
    return m,ks(p)

def scale_check():
    raw=json.loads(Path('spectra.json').read_text())
    x=np.array(list(raw.values()))
    values=[]
    for i,params in enumerate(MODELS):
        z,F=np.load(f'bank/{i}.npy')
        s,d=ks_scale(x,z,F)
        values.append((s,d))
    ss,ds=map(np.array,zip(*values))
    A,K,R=np.array(MODELS).T
    rows=[]
    for j,name in enumerate(raw):
        for a in [*ALPHAS,0.,-1.]:
            index=np.argmin(np.where(A==a,ds[:,j],np.inf))
            rows.append(dict(matrix=name,family='Pareto' if a>0 else 'two_atom' if a==0 else 'MP',
                             alpha=a if a>0 else '',k=int(K[index]),ratio=R[index],scale=ss[index,j],
                             KS=ds[index,j]))
    save('continuous_scale.csv',rows)

def sensitivity():
    data=np.load('grid.npz')
    A,K,R=np.array(MODELS).T
    rows=[]
    for j,name in enumerate(data['names'][:8]):
        for d,rule in enumerate(RULES):
            loss=data['vals'][:,j,d]
            for label,mask in [('all',A>1),('k>=2',K>=2),('k>=10',K>=10),
                               ('coarse',np.isin(A,ALPHAS[::2])&np.isin(K,COUNTS[::2])&np.isin(R,(*RATIOS[::2],RATIOS[-1])))]:
                i=np.argmin(np.where(mask&(A>1),loss,np.inf))
                s=data['anchors'][i,j]*np.exp(OFFSETS[data['ix'][i,j,d]])
                rows.append(dict(matrix=name,rule=rule,grid=label,alpha=A[i],k=int(K[i]),ratio=R[i],scale=s,
                                 pop_onset=s*R[i],loss=loss[i]))
    save('sensitivity.csv',rows)

def historical():
    x=np.array(json.loads(Path('spectra.json').read_text())['K1'])
    rows=[]
    # Saved muon_l1k/out/solutions.csv, runs AA and BB, start 3
    for label,a,f,s,r in [('AA',1.96215734109674,.04673300788626466,7.434200635649625,1.0883100902954372),
                          ('BB',6.499999992552978,.9520268646287084,.38138829875579827,17.851582157797225)]:
        z,F=forward((a,f*N,r))
        v=scores(np.interp(x/s,z,F,left=0.,right=1.))
        rows.append(dict(id=label,alpha=a,k=f*N,scale=s,ratio=r,**dict(zip(RULES,v))))
    save('historical.csv',rows)

if __name__=='__main__':
    historical()
    scale_check()
    sensitivity()
