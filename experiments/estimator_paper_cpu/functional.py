"""Exhaustive, validation-only rank selection on immutable SETOL replicas."""
import argparse, gzip, hashlib, json
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
from run import METHODS,evaluate,write,save_csv,clean,vector_entropy_profile

NAMES=["train-images-idx3-ubyte.gz","train-labels-idx1-ubyte.gz","t10k-images-idx3-ubyte.gz","t10k-labels-idx1-ubyte.gz"]
MD5=["f68b3c2dcbeaaa9fbdd348bbdeb94873","d53e105ee54ea40749a09fcbcd1e9432","9fb629c4189551a2d022fa330f9573f3","ec29112dd5afa0611ce80d1b7f02629c"]
def load_data(root):
    out=[]
    for name,digest in zip(NAMES,MD5):
        paths=list(root.rglob(name));assert len(paths)==1,(name,paths)
        raw=paths[0].read_bytes();assert hashlib.md5(raw).hexdigest()==digest,name
        img="images" in name
        z=np.frombuffer(gzip.decompress(raw),dtype=np.uint8,offset=16 if img else 8)
        out.append(z.reshape(-1,784).astype(np.float32)/255 if img else z)
    return out

def forward(s,X,replace=None):
    a=X
    for j in (0,2,4):
        w,b=s[f"{j}.weight"],s[f"{j}.bias"]
        if replace is not None and j==replace[0]:w=replace[1]
        a=a@w.T+b
        if j!=4:a=np.maximum(a,0)
    return a

def stats(logits,y,pred0=None):
    pred=logits.argmax(1)
    row=dict(accuracy=float(np.mean(pred==y)),correct=int(np.sum(pred==y)),nll=float(np.mean(logsumexp(logits,axis=1)-logits[np.arange(len(y)),y],dtype=np.float64)))
    if pred0 is not None:row["agreement"]=float(np.mean(pred==pred0))
    return row,pred

def passes(r,base):
    return r["accuracy"]>=base["accuracy"]-.001-1e-12 and r["nll"]<=base["nll"]+.01 and r["agreement"]>=.99

def sweep(s,X,y,j,U,S,V,base,pred0):
    # Preproject inputs once; rank-one updates reproduce W_k X without a
    # separate large first-layer multiplication at every rank.
    inp=X if j==0 else np.maximum(X@s["0.weight"].T+s["0.bias"],0)
    proj=inp@V.T
    a=np.broadcast_to(s[f"{j}.bias"],(len(y),len(S))).copy()
    rows=[]
    for k in range(len(S)+1):
        if k:a+=np.outer(proj[:,k-1]*S[k-1],U[:,k-1])
        z=np.maximum(a,0)
        if j==0:z=np.maximum(z@s["2.weight"].T+s["2.bias"],0)
        logits=z@s["4.weight"].T+s["4.bias"]
        r,_=stats(logits,y,pred0)
        r.update(rank=k,energy=float(np.sum(S[:k]**2)/np.sum(S**2)),accuracy_delta=r["accuracy"]-base["accuracy"],nll_delta=r["nll"]-base["nll"],passes=passes(r,base))
        rows.append(r)
    assert abs(rows[-1]["nll"]-base["nll"])<2e-5 and rows[-1]["agreement"]>=.9999,"full rank reconstruction mismatch"
    return rows

def run(args):
    X,Y,T,Z=load_data(args.evaluation)
    paths=sorted(args.inputs.rglob("final.npz"))
    if not paths:raise ValueError("missing archived final.npz")
    args.out.mkdir(parents=True,exist_ok=True)
    for path in paths[:args.seeds]:
        with np.load(path,allow_pickle=False) as z:s={k:z[k] for k in z.files}
        va=s["val"];xv,yv=X[va],Y[va]
        vb,vp=stats(forward(s,xv),yv);tb,tp=stats(forward(s,T),Z)
        h=json.loads((path.parent/"history.jsonl").read_text().splitlines()[-1])
        assert tb["correct"]==h["test_correct"],("test mismatch",tb,h)
        assert vb["correct"]==h["val_correct"],("validation mismatch",vb,h)
        checkpoint=str(path.relative_to(args.inputs))
        meta=dict(cohort=args.cohort,checkpoint=checkpoint,checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        write(args.out/"baselines.jsonl",dict(meta,validation=vb,test=tb))
        for j in (0,2):
            w=s[f"{j}.weight"];u,sv,v=np.linalg.svd(w.astype(np.float64),full_matrices=False);lam=sv*sv
            layer=f"FC{j//2+1}";info=dict(meta,layer=layer,m=min(w.shape),n=max(w.shape))
            rows=sweep(s,xv,yv,j,u.astype(w.dtype),sv.astype(w.dtype),v.astype(w.dtype),vb,vp)
            good=[r["rank"] for r in rows if r["passes"]]
            if not good:raise RuntimeError("no passing rank including full")
            kmin=min(good);bad=[r["rank"] for r in rows if not r["passes"]]
            kstable=max(bad)+1 if bad else 0
            for r in rows:write(args.out/"rank_sweep.jsonl",dict(info,**r))
            choices={"functional_min":list(range(kmin)),"functional_stable":list(range(kstable)),"full":list(range(len(sv)))}
            for method in METHODS:
                r=evaluate(lam,w.shape,method,info,entropy=vector_entropy_profile(u,v))
                write(args.out/"fits.jsonl",r)
                if r["status"] not in ("ok","nonconverged") or not r.get("ids"):continue
                ids=r["ids"];choices[method]=ids
                choices[method+"_matched_top"]=list(range(len(ids)))
                choices[method+"_discarded_only"]=sorted(set(range(len(sv)))-set(ids))
                for gauge in ("old","new"):
                    k=r.get("erg_"+gauge+"_rank")
                    if k is not None and np.isfinite(k):choices[method+"_ERG_"+gauge]=list(range(int(k)))
            cache={}
            for method,ids in choices.items():
                ids=tuple(sorted(set(ids)))
                if ids not in cache:
                    ii=np.asarray(ids,dtype=int);wnew=((u[:,ii]*sv[ii])@v[ii,:]).astype(w.dtype) if len(ii) else np.zeros_like(w)
                    vv,_=stats(forward(s,xv,(j,wnew)),yv,vp)
                    tt,_=stats(forward(s,T,(j,wnew)),Z,tp)
                    cache[ids]=dict(validation=vv,test=tt,validation_pass=passes(vv,vb),test_accuracy_delta=tt["accuracy"]-tb["accuracy"],test_nll_delta=tt["nll"]-tb["nll"],energy=float(np.sum(lam[ii])/np.sum(lam)),relative_frobenius_error=float(np.sqrt(max(0,1-np.sum(lam[ii])/np.sum(lam)))))
                write(args.out/"interventions.jsonl",dict(info,method=method,rank=len(ids),ids=ids,functional_min_rank=kmin,functional_stable_rank=kstable,rank_error=len(ids)-kmin,**cache[ids]))
            print("completed",checkpoint,layer,"validation minimum",kmin,"stable",kstable,flush=True)
    for f in args.out.glob("*.jsonl"):save_csv(f)
def main():
    p=argparse.ArgumentParser();p.add_argument("--inputs",type=Path,required=True);p.add_argument("--evaluation",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--cohort",required=True);p.add_argument("--seeds",type=int,default=1);run(p.parse_args())
if __name__=="__main__":main()
