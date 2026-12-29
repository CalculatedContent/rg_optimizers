"""Read-only paired SGDM/AdamW replay with validation-first rank interventions."""
import argparse,hashlib,io,json,math,sys,zipfile
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from run import METHODS,evaluate,write,save_csv,vector_entropy_profile
from corpus import ensure_corpus
def one(root,name):
    p=list(root.rglob(name))
    if len(p)!=1:raise ValueError((name,p))
    return p[0]
def sha(b):return hashlib.sha256(b).hexdigest()
def load(args,base,step):
    model=base.GPT(base.GPTConfig(**base.ARCHITECTURE))
    if args.optimizer=="sgdm":
        paths=sorted(args.inputs.rglob("seed_"+str(args.seed)))
        if len(paths)!=1:raise ValueError(paths)
        root=paths[0];tag={2000:"early",20000:"final"}[step]
        path=root/(tag+".npz")
        with np.load(path,allow_pickle=False) as z:state={k:torch.from_numpy(z[k].copy()) for k in z.files}
        expected=json.loads((root/"checks.json").read_text())[tag]["recorded"]
        design=json.loads((root/"design.json").read_text());digest=sha(path.read_bytes())
    else:
        archive=one(args.inputs,"checkpoints.zip")
        hashes=json.loads(one(args.inputs,"checkpoint_hashes.json").read_text())
        result=json.loads(one(args.inputs,"result.json").read_text())
        design=json.loads(one(args.inputs,"design.json").read_text())
        name=f"checkpoint_{step}.pt"
        with zipfile.ZipFile(archive) as z:raw=z.read(name)
        digest=sha(raw);assert digest==hashes[name]
        # This is an explicitly identified, user-owned training archive.
        ck=torch.load(io.BytesIO(raw),map_location="cpu",weights_only=False)
        assert ck["identity"]==result["identity"] and ck["progress"]["step"]==step
        state=ck["model"];expected=next(r["validation_loss"] for r in result["history"] if r["step"]==step)
    assert design["architecture"]==base.ARCHITECTURE
    model.load_state_dict(state,strict=True)
    return model,state,expected,digest
def full(model,base,data,split,ref=None):
    preds=[]
    def hook(module,inp,result):
        logits=result[0] if isinstance(result,(tuple,list)) else result
        preds.append(logits.argmax(-1).detach().cpu().numpy().ravel())
    h=model.register_forward_hook(hook)
    try:
        with torch.no_grad():r=base.full_eval(model,data[split])
    finally:h.remove()
    pred=np.concatenate(preds);assert len(pred)==r["evaluated_targets"]
    row=dict(nll=r["loss_nats_per_character"],ppl=r["perplexity"],accuracy=r["next_character_accuracy"])
    if ref is not None:row["agreement"]=float(np.mean(pred==ref))
    return row,pred
def passes(r,b):return r["accuracy"]>=b["accuracy"]-.001-1e-12 and r["nll"]<=b["nll"]+.01 and r["agreement"]>=.99
def weights(state):
    for name,t in state.items():
        if t.ndim!=2 or name=="lm_head.weight":continue
        if name.endswith("attn.c_attn.weight"):
            for role,w in zip("QKV",t.chunk(3,dim=0)):yield name+"."+role,w.numpy()
        else:yield name,t.numpy()
def main():
    p=argparse.ArgumentParser();p.add_argument("--inputs",type=Path,required=True);p.add_argument("--source",type=Path,required=True);p.add_argument("--optimizer",choices=["sgdm","adamw"],required=True);p.add_argument("--seed",type=int,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--smoke",action="store_true");a=p.parse_args()
    torch.set_num_threads(2)
    src=a.source/"short_test_adamw_graft/experiments/2026-11-24_five_seeds";sys.path.insert(0,str(src/"frozen_source/short_test"))
    import common as base
    data=base.load_data(ensure_corpus(src));a.out.mkdir(parents=True,exist_ok=True)
    for step in ([20000] if a.smoke else [2000,20000]):
        model,state,expected,digest=load(a,base,step);vb,vpred=full(model,base,data,"validation")
        assert abs(vb["nll"]-expected)<1e-5,(vb,expected)
        tb,tpred=full(model,base,data,"test")
        meta=dict(cohort="shakespeare_"+a.optimizer,checkpoint=f"seed_{a.seed}/step_{step}",seed=a.seed,step=step,checkpoint_sha256=digest)
        write(a.out/"baselines.jsonl",dict(meta,validation=vb,test=tb))
        for name,w in weights(state):
            is_qk=name.endswith((".Q",".K"))
            if a.smoke and not name.endswith(".2.attn.c_attn.weight.Q"):continue
            u,s,v=np.linalg.svd(w.astype(float),full_matrices=False);x=s*s
            layer=name;info=dict(meta,layer=layer,m=min(w.shape),n=max(w.shape),panel="shakespeare")
            fits={}
            for method in METHODS:
                r=evaluate(x,w.shape,method,info,entropy=vector_entropy_profile(u,v));write(a.out/"fits.jsonl",r);fits[method]=r
            if not is_qk or step!=20000:continue
            root,role=name.rsplit(".",1);index="QKV".index(role)
            param=dict(model.named_parameters())[root];original=param.detach().clone()
            cache={}
            def intervention(ids,split):
                ids=tuple(sorted(set(ids)));key=(ids,split)
                if key in cache:return cache[key]
                ii=np.asarray(ids,int)
                wnew=((u[:,ii]*s[ii])@v[ii]).astype(w.dtype) if len(ii) else np.zeros_like(w)
                with torch.no_grad():param.chunk(3,dim=0)[index].copy_(torch.from_numpy(wnew))
                try:
                    r,_=full(model,base,data,split,vpred if split=="validation" else tpred)
                finally:
                    with torch.no_grad():param.copy_(original)
                cache[key]=r
                return r
            choices={"full":list(range(len(s)))}
            for method,r in fits.items():
                if r.get("status")!="ok" or not r.get("ids"):continue
                ids=r["ids"];choices[method]=ids
                choices[method+"_matched_top"]=list(range(len(ids)))
                choices[method+"_discarded_only"]=sorted(set(range(len(s)))-set(ids))
                for gauge in ("old","new"):
                    k=r.get("erg_"+gauge+"_rank")
                    if k is not None and np.isfinite(k):choices[method+"_ERG_"+gauge]=list(range(int(k)))
            exhaustive=(a.seed==1340 and ".2.attn." in name and not a.smoke)
            ranks=set(range(0,len(s)+1,1 if exhaustive else 8))|{len(s)}|{len(ids) for ids in choices.values()}
            if a.smoke:ranks={0,len(s)}
            records={}
            def scan(k):
                if k not in records:
                    r=intervention(range(k),"validation")
                    records[k]=dict(r,rank=k,passes=passes(r,vb),nll_delta=r["nll"]-vb["nll"],accuracy_delta=r["accuracy"]-vb["accuracy"],energy=float(x[:k].sum()/x.sum()))
            for k in sorted(ranks):scan(k)
            assert abs(records[len(s)]["nll"]-vb["nll"])<2e-5 and records[len(s)]["agreement"]>=.9999
            if not exhaustive and not a.smoke:
                good=min(k for k,r in records.items() if r["passes"])
                # Refinement around first observed crossing, not global exhaustive search.
                for k in range(max(0,good-8),good+1):scan(k)
            kmin=min(k for k,r in records.items() if r["passes"])
            bad=[k for k,r in records.items() if not r["passes"]]
            kstable=min([k for k in records if k>max(bad)] or [len(s)]) if bad else 0
            for k,r in sorted(records.items()):write(a.out/"rank_sweep.jsonl",dict(info,rank_grid="exhaustive" if exhaustive else "grid_refined",**r))
            choices["functional_min"]=list(range(kmin));choices["functional_stable"]=list(range(kstable))
            for method,ids in choices.items():
                vv=intervention(ids,"validation");tt=intervention(ids,"test")
                e=float(x[ids].sum()/x.sum())
                write(a.out/"interventions.jsonl",dict(info,method=method,rank=len(ids),ids=ids,functional_min_rank=kmin,functional_stable_rank=kstable,rank_grid="exhaustive" if exhaustive else "grid_refined",rank_error=len(ids)-kmin,validation=vv,test=tt,validation_pass=passes(vv,vb),test_accuracy_delta=tt["accuracy"]-tb["accuracy"],test_nll_delta=tt["nll"]-tb["nll"],test_ppl_delta=tt["ppl"]-tb["ppl"],energy=e,relative_frobenius_error=float(np.sqrt(max(0,1-e)))))
            print("completed",a.optimizer,a.seed,layer,kmin,kstable,"exhaustive",exhaustive,flush=True)
    for f in a.out.glob("*.jsonl"):save_csv(f)
if __name__=="__main__":main()
