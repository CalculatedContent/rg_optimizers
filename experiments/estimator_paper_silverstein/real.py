"""Exact archived-checkpoint replays for new Silverstein variants."""
import argparse,json,hashlib,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"estimator_paper_cpu"))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"estimator_paper_cpu"/"conference"))
from compare import METHODS,VARIANTS,compare,write,save_csv,vector_entropy_profile
import functional
REAL_METHODS=METHODS+("Silverstein_40_multistart","Silverstein_80","Silverstein_tail40")
def read_rows(root,name):
    rows=[]
    for p in root.rglob(name):
        rows.extend(json.loads(s) for s in p.read_text().splitlines() if s.strip())
    return rows
def ref_rank(rows,m,exhaustive):
    if not rows:raise RuntimeError("missing prior validation grid")
    if not exhaustive:rows=[r for r in rows if r["rank"]%8==0 or r["rank"]==m]
    if not rows or not any(r["rank"]==m and r["passes"] for r in rows):
        raise RuntimeError("prior full-rank validation missing")
    good=[r["rank"] for r in rows if r["passes"]];bad=[r["rank"] for r in rows if not r["passes"]]
    stable=min([r["rank"] for r in rows if r["rank"]>max(bad)] or [m]) if bad else 0
    return min(good),stable,"exhaustive" if exhaustive else "fixed_stride8"
def choices_for(fits,m,kmin,kstable):
    choices={"full":list(range(m)),"reference_min":list(range(kmin)),"reference_stable":list(range(kstable))}
    for method,r in fits.items():
        if r.get("status")!="ok" or not r.get("ids"):continue
        ids=r["ids"];choices[method]=ids
        choices[method+"_matched_top"]=list(range(len(ids)))
        for g in ("old","new"):
            k=r.get("erg_"+g+"_rank")
            if k is not None and np.isfinite(k) and 0<=k<=m:choices[method+"_ERG_"+g]=list(range(int(k)))
    return choices
def fit_real(x,shape,info,out,entropy=None):
    fits={}
    for method in REAL_METHODS:
        r=compare(method,x,shape,info,entropy=entropy)
        write(out/"fits.jsonl",r);fits[method]=r
    return fits
def intervention_rows(fits,x,info,reference,ev,out):
    kmin,kstable,kind=reference
    for method,ids in choices_for(fits,len(x),kmin,kstable).items():
        result=ev(tuple(sorted(set(ids))))
        write(out/"interventions.jsonl",dict(info,method=method,rank=len(ids),ids=ids,reference_min=kmin,reference_stable=kstable,reference_kind=kind,rank_error=len(ids)-kmin,stable_rank_error=len(ids)-kstable,energy=float(x[ids].sum()/x.sum()),relative_frobenius_error=float(np.sqrt(max(0.,1.-x[ids].sum()/x.sum()))),**result))
def setol(a):
    X,Y,T,Z=functional.load_data(a.evaluation)
    old=read_rows(a.prior,"rank_sweep.jsonl")
    paths=sorted(a.inputs.rglob("final.npz"));assert len(paths)==5,paths
    for path in paths:
        with np.load(path,allow_pickle=False) as z:s={k:z[k] for k in z.files}
        va=s["val"];xv,yv=X[va],Y[va]
        vb,vp=functional.stats(functional.forward(s,xv),yv);tb,tp=functional.stats(functional.forward(s,T),Z)
        h=json.loads((path.parent/"history.jsonl").read_text().splitlines()[-1])
        assert tb["correct"]==h["test_correct"] and vb["correct"]==h["val_correct"]
        ck=str(path.relative_to(a.inputs));seed=int(path.parent.name.rsplit("_",1)[-1])
        meta=dict(panel="real",cohort=a.cohort,checkpoint=ck,seed=seed,checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        write(a.out/"baselines.jsonl",dict(meta,validation=vb,test=tb))
        for j in (0,2):
            w=s[f"{j}.weight"];u,sv,v=np.linalg.svd(w.astype(float),full_matrices=False);x=sv*sv
            layer=f"FC{j//2+1}";info=dict(meta,layer=layer,m=min(w.shape),n=max(w.shape),Q=max(w.shape)/min(w.shape))
            ref=ref_rank([r for r in old if r["checkpoint"]==ck and r["layer"]==layer],len(x),True)
            fits=fit_real(x,w.shape,info,a.out,vector_entropy_profile(u,v));cache={}
            def ev(ids):
                if ids not in cache:
                    ii=np.asarray(ids,int);new=((u[:,ii]*sv[ii])@v[ii]).astype(w.dtype) if len(ii) else np.zeros_like(w)
                    vv,_=functional.stats(functional.forward(s,xv,(j,new)),yv,vp)
                    tt,_=functional.stats(functional.forward(s,T,(j,new)),Z,tp)
                    cache[ids]=dict(validation=vv,test=tt,validation_pass=functional.passes(vv,vb),test_accuracy_delta=tt["accuracy"]-tb["accuracy"],test_nll_delta=tt["nll"]-tb["nll"])
                return cache[ids]
            intervention_rows(fits,x,info,ref,ev,a.out)
            print("completed SETOL",ck,layer,ref,flush=True)
def shakespeare(a):
    import torch
    import shakespeare as sh
    torch.set_num_threads(2)
    src=a.source/"short_test_adamw_graft/experiments/2026-11-24_five_seeds"
    sys.path.insert(0,str(src/"frozen_source/short_test"))
    import common as base
    from corpus import ensure_corpus
    data=base.load_data(ensure_corpus(src))
    model,state,expected,digest=sh.load(a,base,20000);vb,vp=sh.full(model,base,data,"validation")
    assert abs(vb["nll"]-expected)<1e-5,(vb,expected)
    tb,tp=sh.full(model,base,data,"test")
    meta=dict(panel="real",cohort="shakespeare_"+a.optimizer,checkpoint=f"seed_{a.seed}/step_20000",seed=a.seed,checkpoint_sha256=digest)
    write(a.out/"baselines.jsonl",dict(meta,validation=vb,test=tb))
    old=read_rows(a.prior,"rank_sweep.jsonl")
    count=0
    for name,w in sh.weights(state):
        if not name.endswith((".Q",".K")):continue
        count+=1
        u,sv,v=np.linalg.svd(w.astype(float),full_matrices=False);x=sv*sv
        info=dict(meta,layer=name,m=min(w.shape),n=max(w.shape),Q=max(w.shape)/min(w.shape))
        previous=[r for r in old if r["checkpoint"]==meta["checkpoint"] and r["layer"]==name]
        ref=ref_rank(previous,len(x),bool(previous and previous[0]["rank_grid"]=="exhaustive"))
        fits=fit_real(x,w.shape,info,a.out,vector_entropy_profile(u,v))
        root,role=name.rsplit(".",1);index="QKV".index(role);param=dict(model.named_parameters())[root];original=param.detach().clone();cache={}
        def ev(ids):
            if ids not in cache:
                ii=np.asarray(ids,int);new=((u[:,ii]*sv[ii])@v[ii]).astype(w.dtype) if len(ii) else np.zeros_like(w)
                with torch.no_grad():param.chunk(3,dim=0)[index].copy_(torch.from_numpy(new))
                try:
                    vv,_=sh.full(model,base,data,"validation",vp)
                    tt,_=sh.full(model,base,data,"test",tp)
                finally:
                    with torch.no_grad():param.copy_(original)
                cache[ids]=dict(validation=vv,test=tt,validation_pass=sh.passes(vv,vb),test_accuracy_delta=tt["accuracy"]-tb["accuracy"],test_nll_delta=tt["nll"]-tb["nll"],test_ppl_delta=tt["ppl"]-tb["ppl"])
            return cache[ids]
        intervention_rows(fits,x,info,ref,ev,a.out)
        print("completed Shakespeare",a.optimizer,a.seed,name,ref,flush=True)
    assert count==8,count
def vgg(a):
    old=read_rows(a.prior,"fits.jsonl")
    paths=sorted(a.prior.rglob("FC*_spectrum.npy"));assert len(paths)==8,paths
    for p in paths:
        cohort=p.parent.name.removeprefix("conference-");layer=p.stem.split("_")[0]
        ref=[r for r in old if r["cohort"]==cohort and r["layer"]==layer]
        assert ref,(cohort,layer)
        r=ref[0];m,n=int(r["m"]),int(r["n"]);x=np.load(p,allow_pickle=False)
        assert len(x)==m
        info=dict(panel="real",cohort=cohort,layer=layer,checkpoint=r["checkpoint"],checkpoint_sha256=r["checkpoint_sha256"],spectrum_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),m=m,n=n,Q=n/m)
        # Existing VGG artifact contains spectra, not full vectors. Do not
        # fabricate new singular-vector entropy or functional performance.
        fit_real(x,(m,n),info,a.out)
        print("completed VGG",cohort,layer,flush=True)
def main():
    p=argparse.ArgumentParser();p.add_argument("--kind",choices=["setol","shakespeare","vgg"],required=True);p.add_argument("--inputs",type=Path);p.add_argument("--evaluation",type=Path);p.add_argument("--prior",type=Path,required=True);p.add_argument("--source",type=Path);p.add_argument("--optimizer",choices=["sgdm","adamw"]);p.add_argument("--seed",type=int);p.add_argument("--cohort");p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    if (a.out/"fits.jsonl").exists():raise FileExistsError(a.out/"fits.jsonl")
    {"setol":setol,"shakespeare":shakespeare,"vgg":vgg}[a.kind](a)
    for f in a.out.glob("*.jsonl"):save_csv(f)
if __name__=="__main__":main()
