"""Paired ECS diagnostics, real singular vectors only. No fit uses localization labels."""
from functools import lru_cache
from pathlib import Path
import hashlib,json,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"estimator_paper_silverstein"),str(ROOT/"estimator_paper_cpu"),str(ROOT/"power_law_fit")]
from compare import compare
from run import write,save_csv
METHODS=("MLE_KS10","Slope_MP","Silverstein")
METRICS=("entropy","ww_participation","ww_localization","ipr","pr_normalized","max_mass")
LABELS=("entropy_high","entropy_low","participation_low","participation_high","localization_low","localization_high","ipr_high","ipr_low","max_mass_high","max_mass_low","localized_any")
def entropy_of(p):
    return -np.sum(p*np.log(np.maximum(p,1e-300)),axis=-1)
def simple_stats(v):
    p=np.asarray(v,dtype=np.float64)**2
    z=p.sum(axis=1); good=z>0
    p=np.divide(p,z[:,None],out=np.zeros_like(p),where=good[:,None])
    d=p.shape[1]; ipr=np.sum(p*p,axis=1); peak=p.max(axis=1)
    def div(a,b):
        return np.divide(a,b,out=np.full(len(z),np.nan),where=good&(b>0))
    return dict(entropy=np.where(good,entropy_of(p)/np.log(d),np.nan),
        ww_participation=div(np.ones(len(z)),ipr**.25),
        ww_localization=div(np.sqrt(p).sum(axis=1),np.sqrt(peak)),ipr=np.where(good,ipr,np.nan),
        pr_normalized=div(np.ones(len(z)),d*ipr),max_mass=np.where(good,peak,np.nan))
@lru_cache(maxsize=64)
def null_thresholds(d,draws=4096):
    rng=np.random.default_rng(np.random.SeedSequence([81731,int(d),draws]))
    vals={m:[] for m in METRICS if m!="ww_entropy"}
    # Reproduce the previous entropy reference exactly: batches of 128,
    # same RNG seed, same two-sided dimensional normalization.
    for start in range(0,draws,128):
        a=rng.standard_normal((min(128,draws-start),d))
        for key,v in simple_stats(a).items(): vals[key].append(v)
    return {m:np.quantile(np.concatenate(x),[.05,.95]).tolist() for m,x in vals.items()}
def label_stats(stats,d):
    q=null_thresholds(d)
    labels=dict(entropy_high=stats["entropy"]>q["entropy"][1],
        entropy_low=stats["entropy"]<q["entropy"][0],
        participation_low=stats["ww_participation"]<q["ww_participation"][0],
        localization_low=stats["ww_localization"]<q["ww_localization"][0],
        participation_high=stats["ww_participation"]>q["ww_participation"][1],
        localization_high=stats["ww_localization"]>q["ww_localization"][1],
        ipr_low=stats["ipr"]<q["ipr"][0],max_mass_low=stats["max_mass"]<q["max_mass"][0],
        ipr_high=stats["ipr"]>q["ipr"][1],max_mass_high=stats["max_mass"]>q["max_mass"][1])
    # The primary flag is an OR, not an independent calibrated 5% joint test.
    labels["localized_any"]=labels["entropy_low"]|labels["participation_low"]|labels["localization_low"]|labels["max_mass_high"]
    return labels,q
def gram_profiles(w,block=512):
    """Exact Gram eigensystem plus blockwise right-vector moments; no full V allocated."""
    m,n=w.shape
    if m>n: raise ValueError("gram_profiles expects rows <= columns")
    g=np.zeros((m,m),dtype=np.float64)
    for j in range(0,n,block):
        a=w[:,j:j+block].astype(np.float64);g+=a@a.T
    lam,u=np.linalg.eigh(g);lam=lam[::-1].copy();u=u[:,::-1].copy()
    if lam[-1]<-1e-8*lam[0]:raise ValueError("Gram negative eigenvalue")
    lam=np.maximum(lam,0)
    l=simple_stats(u.T);good=lam>lam[0]*1e-14
    norm=np.zeros(m);h=np.zeros(m);fourth=np.zeros(m);l1=np.zeros(m);peak=np.zeros(m)
    denom=np.sqrt(np.maximum(lam,lam[0]*1e-30))
    for j in range(0,n,block):
        v=(u.T@w[:,j:j+block].astype(np.float64))/denom[:,None]
        p=v*v;norm+=p.sum(axis=1);h+=entropy_of(p)
        fourth+=np.sum(p*p,axis=1);l1+=np.abs(v).sum(axis=1);peak=np.maximum(peak,p.max(axis=1))
    good &= norm>1e-12
    def masked(x):return np.where(good,x,np.nan)
    z=np.maximum(norm,1e-300);ipr=fourth/z**2
    with np.errstate(divide="ignore",invalid="ignore"):
        r=dict(entropy=masked((h/z+np.log(z))/np.log(n)),ipr=masked(ipr),
            ww_participation=masked(ipr**(-.25)),ww_localization=masked(l1/np.sqrt(peak)),
            pr_normalized=masked(1/(n*ipr)),max_mass=masked(peak/z))
    for s in (l,r):
        for key in s: s[key]=np.where(good,s[key],np.nan)
    return lam,l,r
def exact_profiles(w):
    u,s,v=np.linalg.svd(np.asarray(w,dtype=np.float64),full_matrices=False)
    lam=s*s;l=simple_stats(u.T);r=simple_stats(v)
    good=lam>lam[0]*1e-14
    for a in (l,r):
        for k in a:a[k]=np.where(good,a[k],np.nan)
    return lam,l,r,(u,s,v)
def percentage(hit,denom):
    return 100*hit/denom if denom else None
def group_stats(lam,stats,flags,indices):
    ix=np.array(sorted(indices),dtype=int)
    valid=ix[np.isfinite(stats["entropy"][ix])]
    e=float(lam[valid].sum());allvalid=np.isfinite(stats["entropy"])
    out=dict(n_modes=len(ix),n_vectors=len(valid),energy=e,total_valid=int(allvalid.sum()),full_energy=float(lam[allvalid].sum()))
    for key,v in stats.items():out[key+"_mean"]=float(np.mean(v[valid])) if len(valid) else None
    for key,mask in flags.items():
        n=int(mask[valid].sum());en=float(lam[valid[mask[valid]]].sum())
        total=int((mask&allvalid).sum());all_energy=float(lam[mask&allvalid].sum())
        out.update({key+"_count":n,key+"_pct":percentage(n,len(valid)),
            key+"_energy":en,key+"_energy_pct":percentage(en,e),
            key+"_recall_pct":percentage(n,total),key+"_energy_recall_pct":percentage(en,all_energy),
            key+"_total":total,key+"_total_energy":all_energy})
    return out
def match_ordinary(lam,anomalous,ordinary):
    """Equal count controls greedily match log-eigenvalue within the same shell."""
    ordinary=set(ordinary); selected=[];matched=[]
    for j in sorted(anomalous):
        if not ordinary:break
        k=min(ordinary,key=lambda k:(abs(np.log(max(lam[k],1e-300)/max(lam[j],1e-300))),k))
        selected.append(j);matched.append(k);ordinary.remove(k)
    return selected,matched
def analyze(w,meta,out,eval_matrix=None,profiles=None):
    out.mkdir(parents=True,exist_ok=True)
    shape=w.shape;m,n=shape
    meta=dict(meta,m=min(shape),n=max(shape),rows=m,cols=n,Q=max(shape)/min(shape))
    if min(shape)<20:
        write(out/"coverage.jsonl",dict(meta,status="insufficient_modes"));return
    if profiles is None:
        lam,l,r,svd=exact_profiles(w)
    else:
        lam,l,r=profiles;svd=None
    flags={};stats={"u":l,"v":r};thresholds={}
    for side,d in (("u",m),("v",n)):
        flags[side],thresholds[side]=label_stats(stats[side],d)
        write(out/"nulls.jsonl",dict(meta,side=side,dimension=d,draws=4096,thresholds=thresholds[side]))
    fits={};allids=set(range(len(lam)))
    for method in METHODS:
        row=compare(method,lam,shape,meta,entropy=None)
        write(out/"fits.jsonl",row)
        if row.get("status")=="ok" and row.get("ids"):
            ids=set(map(int,row["ids"]));assert ids<=allids
            fits[method]=ids
    # Full per-mode data allow arbitrary later thresholds and rank/energy audits.
    for side in ("u","v"):
        for i,x in enumerate(lam):
            write(out/"vectors.jsonl",dict(meta,side=side,mode=i,eigenvalue=float(x),
                **{k:float(v[i]) for k,v in stats[side].items()},
                **{k:bool(v[i]) for k,v in flags[side].items()},
                **{method+"_retained":bool(i in ids) for method,ids in fits.items()}))
        for method,ids in fits.items():
            for group,ii in (("all",allids),("retained",ids),("discarded",allids-ids)):
                write(out/"selection.jsonl",dict(meta,method=method,side=side,group=group,
                    **group_stats(lam,stats[side],flags[side],ii)))
        for a,b in (("Slope_MP","Silverstein"),("MLE_KS10","Slope_MP"),("MLE_KS10","Silverstein")):
            if a not in fits or b not in fits:continue
            for group,ii in (("a_only",fits[a]-fits[b]),("b_only",fits[b]-fits[a]),
                 ("intersection",fits[a]&fits[b]),("neither",allids-(fits[a]|fits[b]))):
                write(out/"pairs.jsonl",dict(meta,a=a,b=b,side=side,group=group,
                    a_rank=len(fits[a]),b_rank=len(fits[b]),**group_stats(lam,stats[side],flags[side],ii)))
    if eval_matrix is not None and svd is not None:
        u,s,v=svd;choices={"full":allids,**fits}
        if "Slope_MP" in fits and "Silverstein" in fits:
            small,large=sorted(("Slope_MP","Silverstein"),key=lambda name:len(fits[name]))
            base,extra=fits[small],fits[large]-fits[small]
            choices["smaller_plus_all_extras"]=base|extra
            for metric in ("entropy_low","entropy_high","participation_low","participation_high","localization_low","localization_high","ipr_high","max_mass_high","localized_any"):
                anomalous=[i for i in extra if flags["u"][metric][i] or flags["v"][metric][i]]
                ordinary=extra-set(anomalous)
                if not anomalous:continue
                choices["add_"+metric+"_all"]=base|set(anomalous)
                a,b=match_ordinary(lam,anomalous,ordinary)
                if a:
                    choices["matched_"+metric+"_anomalous"]=base|set(a)
                    choices["matched_"+metric+"_ordinary"]=base|set(b)
            meta=dict(meta,smaller_method=small,larger_method=large)
        cache={}
        for name,ids in choices.items():
            key=tuple(sorted(ids));idx=np.asarray(key,dtype=int)
            if key not in cache:
                new=((u[:,idx]*s[idx])@v[idx,:]).astype(w.dtype) if len(idx) else np.zeros_like(w)
                cache[key]=eval_matrix(new)
            write(out/"interventions.jsonl",dict(meta,method=name,rank=len(key),ids=list(key),
                retained_energy=float(lam[idx].sum()/lam.sum()),**cache[key]))
    write(out/"coverage.jsonl",dict(meta,status="complete",successful_methods=list(fits),functional=eval_matrix is not None and svd is not None))
    print("completed",meta.get("cohort"),meta.get("checkpoint"),meta.get("layer"),{k:len(v) for k,v in fits.items()},flush=True)
def selftest():
    # Canonical basis: PR=1, IPR=1; uniform d=4: WW PR=sqrt(2), LR=4.
    x=simple_stats(np.array([[1.,0,0,0],[.5,.5,.5,.5]]))
    assert np.allclose(x["ipr"],[1,.25])
    assert np.allclose(x["ww_participation"],[1,4**.25])
    assert np.allclose(x["ww_localization"],[1,4])
    assert np.allclose(x["entropy"],[0,1])
    a=np.random.default_rng(14).normal(size=(24,37))
    lam,l,r,_=exact_profiles(a);g,ll,rr=gram_profiles(a,block=9)
    assert np.allclose(lam,g)
    for key in l:
        assert np.allclose(l[key],ll[key],atol=1e-8)
        assert np.allclose(r[key],rr[key],atol=1e-8)
    lab,q=label_stats(x,4)
    assert lab["localized_any"][0] and not lab["localized_any"][1]
    i,j=match_ordinary(np.arange(10,0,-1.),[1,4],[2,5,8])
    assert i==[1,4] and j==[2,5]
    print("diagnostics smoke tests passed")
if __name__=="__main__":selftest()
