"""Read-only checkpoint replay. No training, no alpha-based model selection."""
import argparse, hashlib, json, sys, zipfile, shutil, urllib.request, gzip
from pathlib import Path
import numpy as np
from diagnostics import analyze, gram_profiles, ROOT, write, save_csv
sys.path.insert(0,str(ROOT/"estimator_paper_cpu"/"conference"))
import functional

def digest(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for b in iter(lambda:f.read(1<<20),b""):h.update(b)
    return h.hexdigest()
def read(path):return json.loads(path.read_text())
def unique(root,name):
    paths=list(root.rglob(name));assert len(paths)==1,(name,paths)
    return paths[0]
def safe_extract(z,d):
    for info in z.infolist():
        p=Path(info.filename)
        if p.is_absolute() or ".." in p.parts:raise ValueError("unsafe archive path")
        if not info.is_dir():
            dest=d/p;dest.parent.mkdir(parents=True,exist_ok=True)
            with z.open(info) as src,dest.open("wb") as out:shutil.copyfileobj(src,out)
def load_split(data,split,provenance):
    data.mkdir(parents=True,exist_ok=True)
    for row in provenance["files"]:
        p=data/row["name"]
        if not p.exists():
            with urllib.request.urlopen(row["download_url"],timeout=180) as response,p.open("wb") as f:shutil.copyfileobj(response,f)
        assert digest(p)==row["sha256"],p
    assert digest(split)==provenance["split_sha256"],split
    def get(prefix,n):
        x=np.frombuffer(gzip.decompress((data/(prefix+"-images-idx3-ubyte.gz")).read_bytes()),np.uint8,offset=16).reshape(n,784).astype(np.float32)/255
        y=np.frombuffer(gzip.decompress((data/(prefix+"-labels-idx1-ubyte.gz")).read_bytes()),np.uint8,offset=8)
        return x,y
    X,Y=get("train",60000);T,Z=get("t10k",10000)
    with np.load(split,allow_pickle=False) as z:
        tr,va=z["train"],z["validation"]
    assert len(tr)==55000 and len(va)==5000 and len(np.intersect1d(tr,va))==0
    return {"train":(X[tr],Y[tr]),"validation":(X[va],Y[va]),"test":(T,Z)}

def mlp(s,sets,meta,out,record=None):
    baseline={};preds={}
    for split,(X,Y) in sets.items():
        baseline[split],preds[split]=functional.stats(functional.forward(s,X),Y)
    if record:
        for split in ("validation","test"):
            if split not in record:continue
            expected=record[split];actual=baseline[split]
            if "accuracy" in expected:assert abs(actual["accuracy"]-expected["accuracy"])<1e-7,(split,expected,actual)
            if "loss" in expected:assert abs(actual["nll"]-expected["loss"])<1e-4,(split,expected,actual)
            if "correct" in expected:assert actual["correct"]==expected["correct"]
    write(out/"baselines.jsonl",dict(meta,**baseline))
    for j in (0,2):
        w=s[f"{j}.weight"]
        def ev(new):
            result={}
            for split,(X,Y) in sets.items():
                r,_=functional.stats(functional.forward(s,X,(j,new)),Y,preds[split])
                result[split]=r
                result[split+"_accuracy_delta"]=r["accuracy"]-baseline[split]["accuracy"]
                result[split+"_nll_delta"]=r["nll"]-baseline[split]["nll"]
            result["validation_pass"]=functional.passes(result["validation"],baseline["validation"])
            return result
        analyze(w,dict(meta,layer=f"FC{j//2+1}"),out,ev)

def setol(a):
    X,Y,T,Z=functional.load_data(a.evaluation)
    paths=sorted(a.inputs.rglob("final.npz"));assert len(paths)==5,paths
    for p in paths:
        with np.load(p,allow_pickle=False) as z:s={k:z[k] for k in z.files}
        va=s["val"];tr=np.setdiff1d(np.arange(len(Y)),va)
        history=read_jsonl(p.parent/"history.jsonl")[-1]
        meta=dict(cohort=a.cohort,checkpoint=str(p.relative_to(a.inputs)),seed=int(p.parent.name.rsplit("_",1)[-1]),checkpoint_sha256=digest(p),role="final")
        sets={"train":(X[tr],Y[tr]),"validation":(X[va],Y[va]),"test":(T,Z)}
        mlp(s,sets,meta,a.out,{"validation":{"correct":history["val_correct"]},"test":{"correct":history["test_correct"]}})
def read_jsonl(path):
    return [json.loads(s) for s in path.read_text().splitlines() if s.strip()]

def fashion(a):
    import torch
    torch.set_num_threads(2)
    source=a.source/"experiments/adamw_modified/2026-11-15_fashion_mnist_mlp_experiment02"
    provenance=read(source/"verification/Data_Provenance.json")
    sets=load_split(a.evaluation,source/"recovery/split.npz",provenance)
    archives=list(a.inputs.rglob("*.zip"));assert len(archives)==1,archives
    archive=archives[0]
    receipt=archive.with_name(archive.name+".json")
    if receipt.exists():
        r=read(receipt);assert digest(archive)==r["sha256"] and archive.stat().st_size==r["bytes"]
    restored=a.inputs/"restored";restored.mkdir(exist_ok=False)
    with zipfile.ZipFile(archive) as z:safe_extract(z,restored)
    paths=sorted(restored.rglob("final.pt"));assert len(paths)==24,(len(paths),paths[:4])
    for p in paths:
        done=read(p.parent/"done.json")
        assert done["endpoint_epoch"]==a.epoch and done["spec"]["seed"]==a.seed
        assert digest(p)==done["checkpoint_hashes"]["final.pt"]
        # Original, user-owned verified checkpoint, including optimizer and RNG.
        ck=torch.load(p,map_location="cpu",weights_only=False);assert ck["epoch"]==a.epoch and ck["spec"]==done["spec"]
        h=hashlib.sha256()
        for k,v in ck["model"].items():h.update(k.encode());h.update(v.detach().cpu().numpy().tobytes())
        assert h.hexdigest()==ck["model_hash"]
        s={f"{j*2}.{k}":ck["model"][f"fc{j+1}.{k}"].detach().cpu().numpy() for j in range(3) for k in ("weight","bias")}
        meta=dict(cohort=f"fashion_mnist_epoch{a.epoch}",checkpoint=str(p.relative_to(restored)),seed=a.seed,optimizer=done["spec"]["arm"],setting=str(done["spec"]),checkpoint_sha256=digest(p),step=a.epoch,role="fixed_endpoint",original_status=done.get("status"))
        mlp(s,sets,meta,a.out,done)

def shakespeare_source(source):
    import torch
    import shakespeare as sh
    torch.set_num_threads(2)
    src=source/"short_test_adamw_graft/experiments/2026-11-24_five_seeds"
    sys.path.insert(0,str(src/"frozen_source/short_test"))
    import common as base
    from corpus import ensure_corpus
    return sh,base,base.load_data(ensure_corpus(src))
def language_replay(a,sh,base,data,model,state,meta,expected=None):
    import torch
    model.eval()
    vb,vp=sh.full(model,base,data,"validation");tb,tp=sh.full(model,base,data,"test")
    if expected is not None:assert abs(vb["nll"]-expected)<1e-5,(meta,vb,expected)
    write(a.out/"baselines.jsonl",dict(meta,validation=vb,test=tb,archived_validation_nll=expected))
    parameters=dict(model.named_parameters())
    for name,w in sh.weights(state):
        # All eligible matrices get spectral/vector diagnostics. Exact full
        # validation/test interventions focus on Q/K, our primary hypothesis.
        ev=None
        if name.endswith((".Q",".K")):
            root,role=name.rsplit(".",1);index="QKV".index(role)
            param=parameters[root];original=param.detach().clone()
            def ev(new):
                with torch.no_grad():param.chunk(3,dim=0)[index].copy_(torch.from_numpy(new))
                try:
                    vv,_=sh.full(model,base,data,"validation",vp)
                    tt,_=sh.full(model,base,data,"test",tp)
                finally:
                    with torch.no_grad():param.copy_(original)
                return dict(validation=vv,test=tt,validation_pass=sh.passes(vv,vb),
                    test_accuracy_delta=tt["accuracy"]-tb["accuracy"],test_nll_delta=tt["nll"]-tb["nll"],
                    test_ppl_delta=tt["ppl"]-tb["ppl"])
        analyze(w,dict(meta,layer=name),a.out,ev)
def shakespeare(a):
    sh,base,data=shakespeare_source(a.source)
    model,state,expected,d=sh.load(a,base,20000)
    meta=dict(cohort="shakespeare_"+a.optimizer,optimizer=a.optimizer,checkpoint=f"seed_{a.seed}/step_20000",seed=a.seed,checkpoint_sha256=d,step=20000,role="fixed_endpoint")
    language_replay(a,sh,base,data,model,state,meta,expected)
def muon(a):
    import torch
    sh,base,data=shakespeare_source(a.source)
    p=unique(a.inputs,"last.pt")
    ck=torch.load(p,map_location="cpu",weights_only=False)
    status=read(unique(a.inputs,"status.json"));design=read(unique(a.inputs,"design.json"))
    assert design["config"]==a.cohort and design["seed"]==1340
    progress=ck["progress"];step=int(progress["step"])
    # The most recent resumable state may be between evaluation points.
    assert int(status["step"])==step,(status,step)
    state=ck["model"];model=base.GPT(base.GPTConfig(**base.ARCHITECTURE));model.load_state_dict(state,strict=True)
    def val_expected(k):
        for row in progress["history"]:
            if row["step"]==k:
                v=row["validation"]
                if isinstance(v,dict):
                    return v.get("loss_nats_per_character",v.get("nll"))
        return None
    meta=dict(cohort="shakespeare_muon_"+a.cohort,optimizer="muon",seed=1340,step=step,checkpoint=f"{a.cohort}/step_{step}",checkpoint_sha256=digest(p),role="latest_saved",source_run=a.run_id)
    language_replay(a,sh,base,data,model,state,meta,val_expected(step))
    # Only analyze the validation-best checkpoint if exact saved weights exist.
    best=int(progress["best_step"])
    if best!=step:
        candidates=list(a.inputs.rglob(f"step_{best:06d}.pt"))
        if len(candidates)==1:
            b=candidates[0];state=torch.load(b,map_location="cpu",weights_only=True)
            model.load_state_dict(state,strict=True)
            meta=dict(meta,step=best,checkpoint=f"{a.cohort}/step_{best}",checkpoint_sha256=digest(b),role="validation_best")
            language_replay(a,sh,base,data,model,state,meta,val_expected(best))
        else:
            write(a.out/"coverage.jsonl",dict(meta,status="validation_best_weights_missing",best_step=best))
def vgg(a):
    import torch,torchvision
    torch.set_num_threads(2)
    weights=getattr(torchvision.models,a.cohort.upper()+"_Weights").IMAGENET1K_V1
    state=weights.get_state_dict(progress=True,check_hash=True)
    p=Path(torch.hub.get_dir())/"checkpoints"/weights.url.rsplit("/",1)[-1]
    sha=digest(p)
    for j,key in enumerate(("classifier.0.weight","classifier.3.weight"),1):
        w=state[key].numpy()
        meta=dict(cohort=a.cohort,checkpoint="IMAGENET1K_V1",checkpoint_sha256=sha,layer=f"FC{j}",source_url=weights.url,role="pretrained")
        analyze(w,meta,a.out,profiles=gram_profiles(w))
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--kind",choices=["setol","fashion","shakespeare","muon","vgg"],required=True)
    p.add_argument("--out",type=Path,required=True);p.add_argument("--inputs",type=Path)
    p.add_argument("--evaluation",type=Path);p.add_argument("--source",type=Path)
    p.add_argument("--cohort");p.add_argument("--seed",type=int);p.add_argument("--epoch",type=int)
    p.add_argument("--run-id",type=int);p.add_argument("--optimizer",choices=["sgdm","adamw"])
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    assert not (a.out/"fits.jsonl").exists()
    globals()[a.kind](a)
    for f in a.out.glob("*.jsonl"):
        if f.name!="vectors.jsonl":save_csv(f)
if __name__=="__main__":main()
