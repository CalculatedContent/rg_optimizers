"""Controlled five-seed search for the best warmup duration at fixed 100k horizon."""
import argparse
import json
import math
import os
import sys
from pathlib import Path
from unittest.mock import patch

ROOT=Path(__file__).resolve().parent
SOURCE=ROOT.parent/"2026-11-24_five_seeds"
sys.path.insert(0,str(SOURCE))
import run_additional_seed as frozen
run=frozen.run
torch=run.torch
base=run.base
WARMUPS=(100,200,500,1000,2000)
MAX_STEPS=100000
ORIGINAL_EXAMINE=run.examine

def stats(x):
    x=x.detach().float().flatten()
    mean=x.mean()
    var=(x-mean).square().mean()
    vals=dict(mean=mean.item(),rms=x.square().mean().sqrt().item(),
              std=var.sqrt().item(),l2=x.norm().item(),absmax=x.abs().max().item(),
              kurtosis=((x-mean).pow(4).mean()/(var.square()+1e-30)).item(),
              finite_fraction=torch.isfinite(x).float().mean().item())
    return {k:v if math.isfinite(v) else None for k,v in vals.items()}

def weighted(spectrum,power):
    values=[]
    for m in spectrum["matrices"]:
        fits=m.get("fits",[])
        if len(fits)!=1: continue
        f=fits[0]
        a,d,k,n=[f.get(k) for k in ("alpha","D","num_pl_spikes","num_evals")]
        if f.get("status")!="success" or not all(isinstance(x,(int,float)) and math.isfinite(x) for x in (a,d,k,n)): continue
        if not (a>0 and 0<=d<=1 and 0<k<=n): continue
        values.append((a,(k/n)**power/(d+.02)))
    return dict(alpha=math.fsum(a*w for a,w in values)/math.fsum(w for a,w in values) if values else None,
                valid=len(values),expected=len(spectrum["matrices"]))

def train(arm,seed,warmup,until):
    if warmup not in WARMUPS: raise ValueError("Invalid warmup")
    schedule=dict(run.SCHEDULE,max_steps=MAX_STEPS,warmup_steps=warmup,cosine_end=MAX_STEPS)
    frozen.verify()
    run.runtime.DEVICE="cpu"
    run.runtime.initialize()
    data=base.load_data(SOURCE/"data/input.txt")
    out=ROOT/"runs"/f"warmup_{warmup:05d}"
    folder=out/arm/f"seed_{seed}"
    folder.mkdir(parents=True,exist_ok=True)
    design=run.design()
    design.update(arms=["adamw","sgdm"],schedule=schedule,primary="Minimum full validation PPL; test at that checkpoint",
                  secondary="Full train/validation/test and spectral trajectories; same optimizer recipes as frozen controls",
                  instrumentation="full validation/test and WW every 500, full training every 2000, per-step global and per-100 layer diagnostics",
                  warmup_steps=warmup,experiment_sha256=base.sha(Path(__file__)))
    manifest=folder/"design.json"
    # Runtime host details can vary by stage; exclude volatile host environment.
    design.pop("device",None)
    if manifest.exists() and json.loads(manifest.read_text())!=design:
        raise RuntimeError("Design changed during continuation")
    if not manifest.exists(): base.write_json(manifest,design)
    def update(model,opt,rng,ids,step,recipe,schedule):
        lr=run.previous.lr_at(step,recipe,schedule)
        for group in opt.param_groups: group["lr"]=lr
        x,y=base.batch(ids,rng)
        _,loss=model(x,y)
        if not torch.isfinite(loss): raise FloatingPointError("Nonfinite training loss")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        detailed=(step+1)%100==0
        params=dict(model.named_parameters())
        if detailed:
            gradients={n:stats(p.grad) for n,p in params.items() if p.grad is not None}
            old={n:p.detach().clone() for n,p in params.items()}
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),schedule["grad_clip"],foreach=False)
        if not torch.isfinite(norm): raise FloatingPointError("Nonfinite raw gradient norm")
        opt.step()
        row=dict(step=step+1,lr=lr,nll=loss.item(),gradient_norm=float(norm),clipped=float(norm)>schedule["grad_clip"])
        if detailed:
            layers={}
            for n,p in params.items():
                delta=p.detach()-old[n]
                st=opt.state.get(p,{})
                layers[n]=dict(weight=stats(p),gradient=gradients.get(n),update=stats(delta),
                    relative_update=delta.norm().item()/max(old[n].norm().item(),1e-30),
                    optimizer={k:stats(st[k]) for k in ("exp_avg","exp_avg_sq","momentum_buffer") if k in st})
            row["layers"]=layers
        with (folder/"updates.jsonl").open("a") as f:
            f.write(json.dumps(row,allow_nan=False)+"\n")
        return row["nll"],row["gradient_norm"]
    def examine(model,data,step):
        row=ORIGINAL_EXAMINE(model,data,step)
        row["test"]=base.full_eval(model,data["test"])
        if step%2000==0: row["train"]=base.full_eval(model,data["train"])
        row["cw_kN"]=weighted(row["alpha"],1.)
        row["cw_sqrt_kN"]=weighted(row["alpha"],.5)
        if row["cw_kN"]["valid"]!=18: raise RuntimeError("Incomplete WW fits")
        acts={};handles=[]
        def hook(name):
            def record(module,inputs,output):
                if isinstance(output,torch.Tensor): acts[name]=stats(output)
            return record
        for n,m in model.named_modules():
            if n.startswith("transformer.h.") and (len(n.split("."))==3 or n.endswith((".attn",".mlp",".ln_1",".ln_2"))):
                handles.append(m.register_forward_hook(hook(n)))
        mode=model.training
        try:
            model.eval()
            with torch.no_grad():
                x,y=base.batch(data["validation"],torch.Generator().manual_seed(9231))
                model(x,y)
        finally:
            for h in handles: h.remove()
            model.train(mode)
        row["fixed_validation_activations"]=acts
        return row
    # Keep the original trial loop, checkpoint identity, RNG and validation selection.
    with patch.object(run.previous,"update",update),patch.object(run,"examine",examine):
        run.trial(out,data,arm,seed,schedule,until,base.sha(manifest))
    progress=json.loads((folder/"progress.json").read_text())
    if progress["step"]!=until: raise RuntimeError("Stage incomplete")
    snap=torch.load(folder/"last.pt",map_location="cpu",weights_only=False)
    if snap["progress"]["step"]!=until: raise RuntimeError("Checkpoint mismatch")
    base.write_json(folder/"history.json",snap["progress"]["history"])
    print("STAGE COMPLETE",arm,seed,warmup,until,flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("arm",choices=["adamw","sgdm"])
    p.add_argument("seed",type=int,choices=run.SEEDS)
    p.add_argument("warmup",type=int,choices=WARMUPS)
    p.add_argument("until",type=int,choices=[20000,40000,60000,80000,100000])
    a=p.parse_args()
    train(a.arm,a.seed,a.warmup,a.until)
