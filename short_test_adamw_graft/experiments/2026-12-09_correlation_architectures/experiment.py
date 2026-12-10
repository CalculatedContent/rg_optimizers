"""Matched single-seed architecture screening on the frozen Shakespeare benchmark.

These are isolated experimental variants, not official reproductions of M3Former or cmHC.
No spectral penalty is used. Keep frozen core parameters, optimizer and data identical.
"""
import argparse
import contextlib
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sys
from types import MethodType
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "2026-11-24_five_seeds"
sys.path.insert(0, str(SOURCE))
import run_additional_seed as frozen
run = frozen.run
base = run.base
torch = run.torch
from torch import nn
from torch.nn import functional as F
import weightwatcher as ww

ARMS = ("qk_projection_mix", "realformer", "m3_qk", "m3_full", "bounded_streams")
SEED = 1340
SCHEDULE = dict(run.SCHEDULE)
RECIPE = dict(run.SGDM, peak_lr=float(os.environ["SGDM_LR"]), momentum=float(os.environ["SGDM_MOMENTUM"]))
GROUPS = 4
GAMMA = .25

def grouped_route(history, current, weight, bias):
    # One token-dependent depth distribution per feature group.
    # history: list of [B,T,C], weight: [depth,group,group_width].
    b,t,c = current.shape
    h = torch.stack(history, dim=2).reshape(b,t,len(history),GROUPS,c//GROUPS)
    q = current.reshape(b,t,GROUPS,c//GROUPS)
    logits = torch.einsum("btgc,dgc->btdg", q, weight) / math.sqrt(c//GROUPS) + bias
    probs = logits.softmax(dim=2)
    return (probs.unsqueeze(-1)*h).sum(dim=2).reshape(b,t,c)

def attention(block, q, k, v, previous_scores=None, return_scores=False):
    b,t,c=q.shape
    heads=block.attn.n_head
    def heads_view(x):
        return x.reshape(b,t,heads,c//heads).transpose(1,2)
    q,k,v=map(heads_view,(q,k,v))
    if return_scores:
        scores=(q@k.transpose(-1,-2))/math.sqrt(c//heads)
        if previous_scores is not None:
            scores=scores+previous_scores
        mask=torch.ones(t,t,dtype=torch.bool,device=q.device).tril()
        y=scores.masked_fill(~mask,float("-inf")).softmax(dim=-1)@v
    else:
        scores=None
        y=F.scaled_dot_product_attention(q,k,v,dropout_p=0.,is_causal=True)
    y=y.transpose(1,2).contiguous().reshape(b,t,c)
    return block.attn.resid_dropout(block.attn.c_proj(y)), scores

def split_projection(block, inputs):
    return tuple(F.linear(x,w) for x,w in zip(inputs,block.attn.c_attn.weight.chunk(3,dim=0)))

def architecture_forward(self, idx, targets=None):
    b,t=idx.shape
    pos=torch.arange(t,device=idx.device)
    x=self.transformer.drop(self.transformer.wte(idx)+self.transformer.wpe(pos))
    previous_q=previous_k=previous_scores=None
    normalized_history=[]
    raw_history=[]
    if self.variant=="bounded_streams":
        s0=s1=x
        for i,block in enumerate(self.transformer.h):
            # Two-stream contraction: symmetric doubly stochastic mixing,
            # off-diagonal mass constrained to [.1,.4]. Different read/write
            # paths ensure the two streams need not collapse to identical values.
            for j in range(2):
                g=.1+.3*self.mix_logits[2*i+j].sigmoid()
                u=(1-g)*s0+g*s1
                v=g*s0+(1-g)*s1
                if j==0:
                    a=block.attn(block.ln_1(.75*u+.25*v))
                    s0,s1=u+2*a,v
                else:
                    m=block.mlp(block.ln_2(.25*u+.75*v))
                    s0,s1=u,v+2*m
        x=(s0+s1)*.5
    else:
        for i,block in enumerate(self.transformer.h):
            raw_history.append(x)
            z=block.ln_1(x)
            normalized_history.append(z)
            if self.variant in ("m3_qk","m3_full") and i:
                def route(role,history,current):
                    key=f"l{i}_{role}"
                    return grouped_route(history,current,self.routes[key],self.route_bias[key])
                q_in=route("q",normalized_history,z)
                k_in=route("k",normalized_history,z)
                v_in=route("v",normalized_history,z) if self.variant=="m3_full" else z
                skip=route("r",raw_history,x) if self.variant=="m3_full" else x
                q,k,v=split_projection(block,(q_in,k_in,v_in))
            else:
                q,k,v=block.attn.c_attn(z).chunk(3,dim=-1)
                skip=x
            if self.variant=="qk_projection_mix":
                # Directly couple projected Q/K across adjacent blocks.
                # Keep the previous *unmixed* projection and do not detach it.
                raw_q,raw_k=q,k
                if previous_q is not None:
                    q=(1-GAMMA)*q+GAMMA*previous_q
                    k=(1-GAMMA)*k+GAMMA*previous_k
                previous_q,previous_k=raw_q,raw_k
            a,scores=attention(block,q,k,v,previous_scores,self.variant=="realformer")
            if self.variant=="realformer":
                previous_scores=scores
            x=skip+a
            x=x+block.mlp(block.ln_2(x))
    x=self.transformer.ln_f(x)
    if targets is None:
        return self.lm_head(x[:,[-1],:]),None
    logits=self.lm_head(x)
    return logits,F.cross_entropy(logits.reshape(-1,logits.size(-1)),targets.reshape(-1),ignore_index=-1)

def configure(model,variant):
    model.variant=variant
    c=model.config.n_embd
    assert c%GROUPS==0 and not model.config.bias
    if variant in ("m3_qk","m3_full"):
        model.routes=nn.ParameterDict()
        model.route_bias=nn.ParameterDict()
        roles=("q","k") if variant=="m3_qk" else ("q","k","v","r")
        for i in range(1,model.config.n_layer):
            for role in roles:
                key=f"l{i}_{role}"
                model.routes[key]=nn.Parameter(torch.zeros(i+1,GROUPS,c//GROUPS))
                # Total prior-layer mass .25; current layer mass .75.
                bias=torch.full((i+1,GROUPS),math.log(.25/i))
                bias[-1]=math.log(.75)
                model.route_bias[key]=nn.Parameter(bias)
    if variant=="bounded_streams":
        model.mix_logits=nn.Parameter(torch.zeros(model.config.n_layer*2))
    model.forward=MethodType(architecture_forward,model)
    return model

def setup(arm,seed):
    model,_,rng=run.previous.setup(seed,run.ADAM)
    model=configure(model,arm)
    params=list(model.parameters())
    groups=[dict(params=[p for p in params if p.ndim>=2],weight_decay=run.ADAM["weight_decay"]),
            dict(params=[p for p in params if p.ndim<2],weight_decay=0.)]
    opt=torch.optim.SGD(groups,lr=RECIPE["peak_lr"],momentum=RECIPE["momentum"],dampening=0.,nesterov=False,foreach=False)
    return model,opt,rng,RECIPE

def valid(f):
    return f.get("status")=="success" and all(isinstance(f.get(k),(int,float)) and math.isfinite(f[k]) for k in ("alpha","M","num_pl_spikes","D")) and 0<f["num_pl_spikes"]<=f["M"] and f["D"]>=0

def metrics(fits):
    good=[f for f in fits if valid(f)]
    vals=[f["alpha"] for f in good]
    weights=[f["num_pl_spikes"]/f["M"] for f in good]
    ks=[w/(f["D"]+.02) for w,f in zip(weights,good)]
    mean=sum(vals)/len(vals) if vals else None
    return dict(valid=len(vals),expected=len(fits),alpha_unweighted=mean,
                alpha_kM=sum(a*w for a,w in zip(vals,weights))/sum(weights) if weights else None,
                alpha_historical_KS_weighted=sum(a*w for a,w in zip(vals,ks))/sum(ks) if ks else None,
                std=math.sqrt(sum((a-mean)**2 for a in vals)/len(vals)) if vals else None,
                mean_abs_distance_2=sum(abs(a-2) for a in vals)/len(vals) if vals else None,
                max_abs_distance_2=max(abs(a-2) for a in vals) if vals else None,
                count_2_to_3p5=sum(2<=a<=3.5 for a in vals),count_below_2=sum(a<2 for a in vals))

def fit(w,clipped):
    try:
        m=nn.Sequential(nn.Linear(w.shape[1],w.shape[0],bias=False))
        with torch.no_grad(): m[0].weight.copy_(w.detach().cpu())
        with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
            rows=json.loads(ww.WeightWatcher(m).analyze(**({"fix_fingers":"clip_xmax"} if clipped else {})).to_json(orient="records"))
        if len(rows)!=1:
            return dict(status="unexpected_fit_count",count=len(rows))
        return rows[0]
    except Exception as exc:
        return dict(status="fit_error",error=repr(exc))

def spectra(model):
    rows=[]
    saved=base.rng_state(torch.Generator())
    try:
        for name,w in model.state_dict().items():
            # Keep old 18-matrix accounting exactly; exclude newly introduced
            # routing parameters and tied output alias.
            if w.ndim!=2 or not name.startswith("transformer."):
                continue
            parts=[("packed" if name.endswith(".attn.c_attn.weight") else "matrix",w)]
            if name.endswith(".attn.c_attn.weight"):
                parts.extend(zip(("Q","K","V"),w.chunk(3,dim=0)))
            for role,p in parts:
                for method in ("raw","clip_xmax"):
                    rows.append(dict(matrix=name,role=role,shape=list(p.shape),method=method,fit=fit(p,method=="clip_xmax")))
    finally:
        torch.set_rng_state(saved["torch_rng"])
        base.np.random.set_state(saved["numpy_rng"])
        base.random.setstate(saved["python_rng"])
    assert len(rows)==60, len(rows)
    summary={}
    for method in ("raw","clip_xmax"):
        subset=[r for r in rows if r["method"]==method]
        summary[method]={tag:metrics([r["fit"] for r in subset if r["role"] in roles]) for tag,roles in
                         (("all",("matrix","Q","K","V")),("Q",("Q",)),("K",("K",)),("V",("V",)),("QK",("Q","K")))}
    return dict(rows=rows,summary=summary)

def routing_snapshot(model):
    out={}
    if hasattr(model,"mix_logits"):
        out["off_diagonal_mass"]=(.1+.3*model.mix_logits.detach().sigmoid()).tolist()
    if hasattr(model,"route_bias"):
        for name,p in model.route_bias.items():
            out[name]={"zero_input_depth_probs":p.detach().softmax(dim=0).tolist(),
                       "token_router_weight_norm":model.routes[name].detach().norm().item()}
    return out

def preflight(arm,data):
    baseline,_,_=run.previous.setup(SEED,run.ADAM)
    core=run.weights_digest(baseline)
    model,opt,rng,_=setup(arm,SEED)
    assert all(torch.equal(w,model.state_dict()[n]) for n,w in baseline.state_dict().items())
    assert torch.equal(rng.get_state(),torch.Generator().manual_seed(SEED+1).get_state())
    x,y=base.batch(data["train"],rng)
    with torch.no_grad():
        a,_=model(x,y)
        x2=x.clone()
        x2[:,32:]=(x2[:,32:]+1)%model.config.vocab_size
        b,_=model(x2,y)
        torch.testing.assert_close(a[:,:32],b[:,:32],atol=2e-5,rtol=2e-5)
    loss,norm=run.previous.update(model,opt,rng,data["train"],0,RECIPE,SCHEDULE)
    assert math.isfinite(loss) and math.isfinite(norm)
    for name,p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(),name
    print(json.dumps(dict(preflight="passed",variant=arm,core_initial_digest=core,
                          core_parameters=sum(p.numel() for p in baseline.parameters()),
                          total_parameters=sum(p.numel() for p in model.parameters()),
                          causal_prefix=True,finite_gradients=True)),flush=True)

def train(arm):
    frozen.verify()
    run.runtime.DEVICE="cpu"
    run.runtime.initialize()
    data=base.load_data(SOURCE/"data/input.txt")
    folder=ROOT/"runs"/arm/f"seed_{SEED}"
    folder.mkdir(parents=True,exist_ok=True)
    preflight(arm,data)
    manifest=folder/"design.json"
    design=run.design()
    design.pop("device",None)
    design.update(arms=[arm],seeds=[SEED],schedule=SCHEDULE,variant=arm,
                  source_sha256=base.sha(Path(__file__)), optimizer_recipe=RECIPE,
                  notes="Exploratory single seed. Same historical 20k recipe; no alpha regularization. M3 and bounded streams are simplified inspired variants.",
                  spectral="Per-matrix raw and clip_xmax; individual Q K V slices; k/M weighting; legacy KS-adjusted weighting also saved.")
    run.previous.freeze(manifest,design)
    def examine(model,data,step):
        val=base.full_eval(model,data["validation"])
        spec=spectra(model)
        row=dict(step=step,validation=val,validation_loss=val["loss_nats_per_character"],
                 train_sample_loss=base.sampled_loss(model,data["train"]),alpha=spec,
                 routing=routing_snapshot(model))
        base.write_json(folder/f"evaluation_{step:06d}.json",row)
        print(json.dumps(dict(variant=arm,step=step,validation_ppl=val["perplexity"],
                              all_fixed=spec["summary"]["clip_xmax"]["all"], QK_fixed=spec["summary"]["clip_xmax"]["QK"])),flush=True)
        return row
    with patch.object(run,"setup",setup),patch.object(run,"examine",examine):
        run.trial(ROOT/"runs",data,arm,SEED,SCHEDULE,SCHEDULE["max_steps"],base.sha(manifest))
    assert json.loads((folder/"result.json").read_text())["completed"]
    print("COMPLETE",arm,flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("variant",choices=ARMS)
    args=parser.parse_args()
    train(args.variant)
