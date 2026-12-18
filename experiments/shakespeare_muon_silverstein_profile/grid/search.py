"""Select all four parameters jointly. No optimized starts or alpha targets."""
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from bank import N, MODELS, ALPHAS, COUNTS, RATIOS, forward

RULES=['KS','AD','tailKS','balancedKS','jointAD']
WINDOWS=(13,26,39)
POS=np.r_[np.arange(1,21)/200,.12,.15,.20,.30,.50,.80,1.6]
OFFSETS=np.r_[-POS[::-1],0.,POS]
OUT=Path('results')
REPS=16
TRUTHS={'separated':(2.5,32,6.),'offgrid':(3.25,29,4.7),'overlap':(2.,6,1.2),
        'MP':(-1.,0,1.),'two_atom':(0.,32,6.)}

def wishart(rng,truth):
    a,k,r=truth
    tau=np.ones(N)
    if k:
        t=(np.arange(k)+.5)/k
        tau[-k:]=r*(1-t)**(-1/(a-1)) if a>1 else r
    w=rng.standard_normal((N,N))*np.sqrt(tau/N)
    return np.linalg.eigvalsh(w@w.T)

def sample():
    real=json.loads(Path('spectra.json').read_text())
    assert len(real)==8 and all(len(x)==N and min(x)>0 and np.all(np.diff(x)>0) for x in real.values())
    data={name:(x,None) for name,x in real.items()}
    rng=np.random.default_rng(934202)
    for label,t in TRUTHS.items():
        for j in range(REPS):
            data[f'{label}:{j}']=(wishart(rng,t),wishart(rng,t))
    return list(data),np.array([x for x,_ in data.values()]),[y for _,y in data.values()]

def ks(p):
    n=p.shape[-1]
    return np.max(np.abs(p-(np.arange(n)+.5)/n),axis=-1)+.5/n

def ad(p):
    n=p.shape[-1]
    q=np.clip(p,1e-12,1-1e-12)
    return -1.-np.sum((2*np.arange(n)+1)*(np.log(q)+np.log1p(-q[...,::-1])),axis=-1)/n**2

def scores(p,windows=WINDOWS):
    """KS and AD/n at all points and on the same strict exceedances."""
    dk,da=ks(p),ad(p)
    tk,weight,ta=0.,0.,0.
    for h in windows:
        base=p[...,-h-1]
        prob=1.-base
        q=(p[...,-h:]-base[...,None])/np.maximum(prob[...,None],1e-12)
        d=np.where(prob>1e-12,ks(q),np.inf)
        tk=tk+d/len(windows)
        weight=weight+d*np.sqrt(h/N)/len(windows)
        ta=ta+np.where(prob>1e-12,ad(q),np.inf)/len(windows)
    return np.stack([dk,da,tk,.5*(dk+weight),da+ta],axis=-1)

def search_one(i):
    z,F=np.load(f'bank/{i}.npy')
    # Scale equivariance: match the medians, then vary log scale on both sides.
    anchor=MED/np.interp(.5,F,z)
    scales=anchor[:,None]*np.exp(OFFSETS)
    p=np.interp(X[:,None,:]/scales[:,:,None],z,F,left=0.,right=1.)
    s=scores(p)
    j=s.argmin(axis=1)
    return s.min(axis=1),j.astype('uint8'),anchor

def setup(Xall):
    global X,MED
    X=Xall
    MED=np.median(X,axis=1)

def search(workers):
    names,x,held=sample()
    with ProcessPoolExecutor(workers,initializer=setup,initargs=(x,)) as pool:
        res=[]
        for i,r in enumerate(pool.map(search_one,range(len(MODELS)),chunksize=8)):
            res.append(r)
            if i%200==0: print('scored',i,flush=True)
    vals,ix,anchors=map(np.array,zip(*res))
    np.savez('grid.npz',vals=vals,ix=ix,anchors=anchors,names=names)
    summarize()

def save(name,rows):
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

def summarize():
    OUT.mkdir(exist_ok=True)
    names,Xall,held=sample()
    data=np.load('grid.npz')
    assert names==list(data['names'])
    vals,ix,anchors=[data[key] for key in ('vals','ix','anchors')]
    A,K,R=np.array(MODELS).T
    pl=A>1
    winners,profiles,controls,windows=[],[],[],[]
    for j,name in enumerate(names):
        x=Xall[j]
        for d,rule in enumerate(RULES):
            loss=vals[:,j,d]
            def choose(mask):
                return int(np.argmin(np.where(mask,loss,np.inf)))
            best=choose(pl)
            null=choose(~pl)
            assert np.isfinite(loss[best]) and np.isfinite(loss[null])
            def detail(i):
                a,k,r=MODELS[i]
                b=ix[i,j,d]
                s=anchors[i,j]*np.exp(OFFSETS[b])
                z,F=np.load(f'bank/{i}.npy')
                def compare(y):
                    return np.interp(y/s,z,F,left=0.,right=1.)
                p=compare(x)
                v=scores(p)
                assert np.isclose(v[d],loss[i],atol=1e-11)
                row=dict(matrix=name,rule=rule,family='Pareto' if a>1 else 'MP' if a<0 else 'two_atom',
                         alpha=a if a>1 else '',k=k,ratio=r,scale=s,pop_onset=s*r if a>1 else '',
                         rank_proxy=x[-k] if k and a>1 else '',scale_offset=OFFSETS[b],
                         edge_alpha=a in (ALPHAS[0],ALPHAS[-1]),edge_k=k in (COUNTS[0],COUNTS[-1]),
                         edge_ratio=r in (RATIOS[0],RATIOS[-1]),edge_scale=b in (0,len(OFFSETS)-1),
                         **dict(zip(RULES,v)))
                if held[j] is not None:
                    row.update({'test_'+key:value for key,value in zip(RULES,scores(compare(held[j])))})
                return row,p
            win,p=detail(best)
            alt,_=detail(null)
            if held[j] is not None:
                truth=TRUTHS[name.split(':')[0]]
                controls.append(dict(**win,truth_alpha=truth[0] if truth[0]>1 else '',truth_k=truth[1],
                                     truth_ratio=truth[2],null_family=alt['family'],null_score=alt[rule],
                                     null_test_KS=alt['test_KS'],null_test_tailKS=alt['test_tailKS'],
                                     pareto_wins=loss[best]<loss[null]))
                continue
            for mask in [pl,A==0,A<0]:
                i=choose(mask)
                row,_=detail(i)
                near=mask&(loss<=1.05*loss[i])
                row.update(best_family=win['family'] if loss[best]<loss[null] else alt['family'],
                           near_shapes=int(near.sum()),a_min=A[near].min() if mask[i] and A[i]>1 else '',
                           a_max=A[near].max() if A[i]>1 else '',k_min=int(K[near].min()),k_max=int(K[near].max()))
                winners.append(row)
            for a in ALPHAS:
                i=choose(A==a)
                k=MODELS[i][1]
                profiles.append(dict(matrix=name,rule=rule,alpha=a,loss=loss[i],percent_over_best=100*(loss[i]/loss[best]-1),
                                     k=k,ratio=R[i],scale=anchors[i,j]*np.exp(OFFSETS[ix[i,j,d]])))
            for h in WINDOWS:
                base=p[-h-1]
                windows.append(dict(matrix=name,rule=rule,h=h,threshold=x[-h-1],predicted_count=N*(1-base),
                                    conditional_KS=ks((p[-h:]-base)/(1-base)) if base<1-1e-12 else ''))
    for fname,rows in [('winners',winners),('profiles',profiles),('controls',controls),('windows',windows)]:
        save(fname+'.csv',rows)

if __name__=='__main__':
    if sys.argv[1]=='summary':summarize()
    else:search(int(sys.argv[1]))
