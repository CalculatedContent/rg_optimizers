"""Read-only training instrumentation. No random sampling or extra backward passes."""
import json
import math
import os
from pathlib import Path
import torch

def clean(v):
    if isinstance(v, dict): return {k:clean(x) for k,x in v.items()}
    if isinstance(v, (list,tuple)): return [clean(x) for x in v]
    if isinstance(v,float) and not math.isfinite(v): return None
    return v

def write(path, value):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".tmp")
    with tmp.open("w") as f:
        json.dump(clean(value),f,allow_nan=False); f.flush(); os.fsync(f.fileno())
    tmp.replace(path)

def stats(x):
    x=x.detach().float().reshape(-1)
    finite=torch.isfinite(x)
    z=torch.where(finite,x,0.)
    count=finite.sum().clamp_min(1)
    mean=z.sum()/count
    d=torch.where(finite,z-mean,0.)
    var=d.square().sum()/count
    return torch.stack([mean,var.sqrt(),(z.square().sum()/count).sqrt(),
        z.abs().max(),z.square().sum().sqrt(),d.pow(4).sum()/count/(var.square()+1e-30),
        finite.float().mean()])

KEYS=("mean","std","rms","absmax","l2","kurtosis","finite_fraction")

def sampled_quantiles(x,limit=4096):
    x=x.detach().float().reshape(-1)
    stride=max(1,(x.numel()+limit-1)//limit)
    return x[::stride][:limit]

def materialize(items):
    if not items: return {}
    keys=list(items)
    values=torch.stack([items[k] for k in keys]).detach().cpu().tolist()
    return {k:dict(zip(KEYS,v)) for k,v in zip(keys,values)}

class Diagnostics:
    def __init__(self,root,model,opt,rt):
        self.root=root/"diagnostics";self.model=model;self.opt=opt;self.rt=rt
        self.params=dict(model.named_parameters())
        self.capture=False;self.activations={};self.handles=[]
        for name,module in model.named_modules():
            if rt is None and name.startswith("gpt_neox.layers.") and (len(name.split("."))==3 or name.endswith((".attention",".mlp",".input_layernorm",".post_attention_layernorm",".dense_h_to_4h",".dense_4h_to_h"))):
                self.handles.append(module.register_forward_hook(self.hook(name)))
    def hook(self,name):
        def record(module,inputs,output):
            if not self.capture: return
            x=output[0] if isinstance(output,(tuple,list)) else output
            if isinstance(x,torch.Tensor):
                self.activations[name]=(stats(x),sampled_quantiles(x))
        return record
    def before(self,step):
        self.capture=self.rt is None and step%250==0
        self.activations={}
    def stop_capture(self):
        self.capture=False
    def gradients(self,step):
        if step%100: return None
        return {n:stats(p.grad) for n,p in self.params.items() if p.grad is not None}
    def pre_update(self,step):
        if step%100: return None
        return {n:p.detach().clone() for n,p in self.params.items()}
    def after(self,step,old,grads,lr):
        if old is None: return
        weights={};updates={};buffers={};ratios={};cos={};samples={}
        with torch.no_grad():
            for n,p in self.params.items():
                weights[n]=stats(p)
                delta=p.detach()-old[n]
                updates[n]=stats(delta)
                ratios[n]=delta.float().norm()/old[n].float().norm().clamp_min(1e-30)
                st=self.opt.state.get(p,{})
                for key in ("momentum_buffer","exp_avg","exp_avg_sq"):
                    v=st.get(key)
                    if v is None: continue
                    buffers[n+":"+key]=stats(v)
                    samples[n+":"+key]=sampled_quantiles(v)
                    if key in ("momentum_buffer","exp_avg") and p.grad is not None:
                        g=p.grad.float().flatten(); u=v.float().flatten()
                        cos[n+":"+key]=(g*u).sum()/(g.norm()*u.norm()).clamp_min(1e-30)
                if "exp_avg_sq" in st:
                    # AdamW denominator with bias correction for this run's beta2.
                    v=st["exp_avg_sq"]
                    samples[n+":adaptive_lr"]=sampled_quantiles(lr/((v.float()/(1-.95**step)).sqrt()+1e-8))
            if self.rt: self.rt.step(wait=True)
            result=dict(step=step,lr=lr,gradient_preclip=materialize(grads or {}),
                weights=materialize(weights),updates=materialize(updates),optimizer=materialize(buffers),
                relative_update={k:float(v.cpu()) for k,v in ratios.items()},
                gradient_momentum_cosine={k:float(v.cpu()) for k,v in cos.items()})
            def quant(x):
                x=x.cpu();x=x[torch.isfinite(x)]
                return dict(zip(("p01","p50","p95","p99","p999"),torch.quantile(x,torch.tensor([.01,.5,.95,.99,.999])).tolist())) if len(x) else {}
            result["optimizer_sample_quantiles"]={k:quant(v) for k,v in samples.items()}
            result["activations"]={k:dict(zip(KEYS,v[0].cpu().tolist()))|{"sample_quantiles":quant(v[1])} for k,v in self.activations.items()}
            write(self.root/"layers"/f"{step:08d}.json",result)
    def global_step(self,step,nll,lr,norm,clip,seconds):
        write(self.root/"steps"/f"{step:08d}.json",dict(step=step,train_nll=nll,
            lr=lr,gradient_norm=norm,clipped=norm>clip,clip_threshold=clip,
            step_wall_seconds=seconds,finite=math.isfinite(nll) and math.isfinite(norm)))
