"""Score every winner again in NumPy. Handle unsupported windows explicitly."""
import numpy as np
import sys, csv, json, functools
from run import D,RULES,MODELS,OFFSETS,inputs,simulation,TRUTHS,windows
from search import ks,ad
from pathlib import Path
from functools import lru_cache
R=D/'out'
R.mkdir(exist_ok=True)
@lru_cache(maxsize=800)
def read(folder,i):
    return np.load(Path(folder)/f'{i}.npy')

def calc(p):
    full=ad(p)
    hs=windows(len(p))
    def cond(h):
        b=p[-h-1]
        if 1.-b<=1e-12:return float('inf')
        return ad((p[-h:]-b)/(1-b))
    v=np.array([cond(h) for h in hs])
    def avg(hs,w=False):
        h=np.unique(hs)
        dic=dict(zip(windows(len(p)),v))
        return np.average([dic[hh] for hh in h],weights=h if w else None)
    return np.array([ks(p),full,full+avg(hs[:3]),full+avg(hs[3:]),full+avg(hs[5:]),full+avg(hs[3:],True)]),v

def write(name,rows):
    if not rows:return
    with (R/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
def fam(a):
    return 'MP' if a==-1 else ('two_atom' if a==0 else 'Pareto')
def report(part):
    data=inputs(part)
    held=simulation() if part.endswith('square') else {}
    raw=np.load(D/(part+'.npz'))
    loss=raw['loss']; idx=raw['idx']; names=raw['names']; folder=str(raw['folder'])
    model_ids=raw['model_ids'] if 'model_ids' in raw else np.arange(len(MODELS))
    offsets=raw['offsets'] if 'offsets' in raw else OFFSETS
    assert set(names)==set(data) and len(names)==len(data)
    A,K,B=np.array(MODELS)[model_ids].T
    loss[loss>1e45]=np.inf
    assert not np.isnan(loss).any()
    records=[]; controls=[]; tails=[];profiles=[]
    for j,name in enumerate(names):
        x=data[name]; n=len(x)
        for d,rule in enumerate(RULES):
            v=loss[:,j,d]
            def choose(mask):
                return int(np.argmin(np.where(mask,v,np.inf)))
            pl=choose(A>1)
            null=choose(A<=0)
            supported=(A[pl]>1 and np.isfinite(v[pl]))
            if not supported:
                assert not np.isfinite(v[A>1]).any()
            def details(i):
                z,F=read(folder,int(model_ids[i]))
                sc=np.median(x)/np.interp(.5,F,z)*np.exp(offsets[idx[i,j,d]])
                def score(y):
                    return calc(np.interp(y/sc,z,F,left=0.,right=1.))
                scores,win=score(x)
                if not np.isclose(scores[d],v[i],atol=2e-8,rtol=1.e-5):
                    raise AssertionError((name,rule,d,model_ids[i],sc,scores[d],v[i]))
                return sc,scores,win,score
            mask=(A>1)&(v<=1.05*v[pl])&np.isfinite(v)
            sc,scores,win,score=details(pl) if supported else (np.nan,np.full(len(RULES),np.nan),[],None)
            nullOK=np.isfinite(v[A<=0]).any()
            if nullOK:details(null)
            record=dict(label=name,rule=rule,n=n,alpha=A[pl] if supported else None,k=n*K[pl]/128 if supported else None,
                        ratio=B[pl] if supported else None,scale=sc,onset=sc*B[pl],loss=v[pl] if supported else np.inf,
                        alt=fam(A[null]) if nullOK else 'unsupported',alt_loss=v[null] if nullOK else np.inf,
                        win=int(supported and (not nullOK or v[pl]<v[null])),
                        alpha_edge=int(supported and A[pl] in [min(A[A>1]),max(A)]),
                        fraction_edge=int(supported and K[pl] in [min(K[A>1]),max(K)]),
                        scale_edge=int(supported and idx[pl,j,d] in [0,len(offsets)-1]),
                        near_lo=A[mask].min() if supported else None,near_hi=A[mask].max() if supported else None,
                        k_lo=K[mask].min()*n/128 if supported else None,k_hi=K[mask].max()*n/128 if supported else None,
                        full_KS=scores[0],full_AD=scores[1],dyadic_AD=scores[3])
            if name in held:
                suite,kind,rep=name.split(':'); a,k,r=TRUTHS[kind]
                test=score(held[name][1])[0] if supported else np.full(len(RULES),np.nan)
                record.update(suite=suite,kind=kind,rep=rep,true_alpha=a if a>1 else None,true_k=k,
                              true_onset=r if a>1 else None,test_KS=test[0],test_AD=test[1],test_dyadic_AD=test[3])
                controls.append(record)
            else:
                records.append(record)
                if supported and rule=='dyadic':
                    for h,adval in dict(zip(windows(n)[3:],win[3:])).items():
                        tails.append(dict(label=name,h=h,threshold=x[-h-1],AD=adval))
                if name in ['K0','Q0','K1','Q1','K2','Q2','K3','Q3']:
                    for a in sorted(set(A[A>1])):
                        i=choose(A==a)
                        if np.isfinite(v[A==a]).any():
                            profiles.append(dict(label=name,rule=rule,alpha=a,k=n*K[i]/128,loss=v[i],above_pct=100*(v[i]/v[pl]-1)))
    write(part+'.csv',records);write(part+'_windows.csv',tails)
    prefix='screen_' if part.startswith('screen_') else '';write(prefix+'controls.csv',controls);write(prefix+'profiles.csv',profiles)
    print(part,len(records),len(controls),flush=True)
if __name__=='__main__':
    for part in sys.argv[1:]:report(part)
