#!/usr/bin/env python3
"""Read-only audit of the two original WikiText-103 29M runs."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

CONFIG = ("sharp", "effective", "free", "survival_slope")
ESTIMATOR = "214f973dbe8a2e0b9d0c2cd7512dfccce3ef3d67"
TRAINER = "ed77a73aa3e6906b076c4ba47bc8c4a122ab67e0"
WW_PIN = "ed0ea2a308ca052588c700d2a4b774934111c2b1"
ROLES = {"Q":"attention.q", "K":"attention.k", "V":"attention.v",
         "O":"attention.o", "MLP_GATE":"mlp.gate",
         "MLP_IN":"mlp.up", "MLP_OUT":"mlp.down"}
NAMES = {f"L{i}_{role}":f"layers.{i}.{suffix}.weight"
         for i in range(6) for role,suffix in ROLES.items()}
SPLITS = ("train", "validation", "test")


def clean(x):
    if isinstance(x, dict): return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x, (list,tuple)): return [clean(v) for v in x]
    if hasattr(x,"tolist"): return clean(x.tolist())
    if isinstance(x,float) and not math.isfinite(x): return None
    return x


def atomic(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(clean(obj), allow_nan=False, indent=1)+"\n")
    os.replace(tmp,path)


def table(path, rows):
    if not rows: return
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        w=csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader(); w.writerows(rows)
    os.replace(tmp,path)


def read(path):
    return json.loads(path.read_text()) if path.is_file() else None


def sha(path):
    if not path.is_file(): return None
    with path.open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()


def finite(x):
    return isinstance(x,(int,float)) and math.isfinite(x)


def source_paths(a):
    p=a.sources/"training"/"baseline"/"experiments"
    sys.path.insert(0,str(p/"wikitext103_pythia70m"))
    sys.path.insert(0,str(p/"wikitext103_modern_attnres"))
    sys.path.insert(0,str(p/"stock_gpt2_sgdm_december_20261204"))
    sys.path.insert(0,str(a.sources/"estimator"/"experiments"/"power_law_fit"))


def spectrum(x):
    y=np.sort(np.asarray(x,dtype=np.float64))[::-1]
    if y.ndim!=1 or len(y)<12 or not np.all(np.isfinite(y)) or y[-1]<0 or y[0]<=0:
        raise ValueError("Invalid eigenvalue spectrum")
    return y


def tail_ks(y, alpha):
    # Same selected-tail KS convention as Shakespeare: condition on the
    # smallest selected value and omit that endpoint from the empirical CDF.
    y=np.sort(np.asarray(y,dtype=float))
    if len(y)<2 or y[0]<=0 or alpha<=1: return None
    c=-np.expm1(-(alpha-1)*np.log(y[1:]/y[0]))
    n=len(c)
    return float(max(np.max(np.arange(1,n+1)/n-c),np.max(c-np.arange(n)/n)))


def erg(y, log_gauge, retained):
    # The zero at rank zero is not a retained-space solution.
    y=spectrum(y)
    pos=y[y>y[0]*1e-12]
    tr=np.cumsum(np.log(pos)-log_gauge)
    hits=np.flatnonzero((tr[:-1]>=0)&(tr[1:]<0))
    first=near=None
    if len(hits):
        j=int(hits[0])
        first=j+2
        near=j+1 if abs(tr[j])<=abs(tr[j+1]) else j+2
    return dict(rank=first, rank_nearest=near,
                gap=None if first is None else first-retained,
                gap_nearest=None if near is None else near-retained,
                trace_at_cut=float(tr[retained-1]) if 0<retained<=len(tr) else None)


def fit_one(item):
    import grid
    name, shape, vals, old, esd_source = item
    lam=spectrum(vals)
    M,N=sorted(shape)
    if len(lam)!=M: raise ValueError(f"{name}: expected {M} modes, got {len(lam)}")
    block,role=name.split("_",1)
    row=dict(matrix=name,block=int(block[1:]),role=role,M=M,N=N,
             esd_source=esd_source,old=old,eigenvalues=lam.tolist(),
             status="insufficient_rank")
    old=old or {}
    row.update(old_alpha=old.get("alpha_fixed",old.get("alpha")),
               old_D=old.get("KS_D",old.get("D")),old_k=old.get("k",old.get("n_tail")),
               old_gap=old.get("ERG_gap"),old_status=old.get("status"))
    # Exact same configuration, including omission of the leading eigenvalue,
    # as the Shakespeare checkpoint refit. No alpha=2 constraint.
    fit=grid.fit(lam[1:],(M-1,N),CONFIG)
    if not fit: return row
    ids=np.asarray(fit["posterior_indices"],dtype=int)+1
    k=len(ids)
    alpha=float(fit["alpha"])
    status=("unresolved" if not fit["converged"] else
            "bound" if alpha<=1.02001 or alpha>=6.49999 else "ok")
    D=tail_ks(lam[ids],alpha)
    # Restore the first mode for top-k SVD, separately identify non-contiguous
    # posterior selections rather than silently equating the two interventions.
    kept=k+1
    contiguous=bool(np.array_equal(ids,np.arange(1,kept)))
    row.update(status=status,alpha=alpha,k=k,k_over_M=k/M,D_tail_KS=D,
               weight=(k/M)/(D+.02) if D is not None and status!="unresolved" else None,
               selected_ranks=(ids+1).tolist(),svd_rank=kept,
               contiguous_tail=contiguous,energy_top_rank=float(lam[:kept].sum()/lam.sum()),
               energy_posterior_plus_top=float((lam[0]+lam[ids].sum())/lam.sum()),
               fit=fit)
    # Report the original full-mean gauge, fixed marginal gauge, and the
    # requested alpha-dependent gauge. Also keep the exact historical omitted
    # top-mode / nearest-crossing convention for comparisons.
    onset=float(fit["tail_onset"])
    gauges={"fixed":math.log(float(lam.mean())),
            "e_onset":math.log(onset)+1.,
            "alpha_onset":math.log(onset)+1./(alpha-1.)}
    for tag,lg in gauges.items():
        for suffix,x,r in (("",lam,kept),("_omit_top",lam[1:],k)):
            for key,val in erg(x,lg,r).items():
                row[f"erg_{tag}{suffix}_{key}"]=val
    return row


def inventory(run):
    checkpoints={int(p.stem.split("-")[1]):p for p in run.glob("step-*.pt")
                 if p.stem.split("-")[1].isdigit()}
    archives={int(p.stem.split("-")[1]):p for p in (run/"spectral_records").glob("step-*.json")
              if p.stem.split("-")[1].isdigit()}
    metrics={}
    for p in run.glob("metrics-*.json"):
        r=read(p)
        if r and "step" in r: metrics[int(r["step"])]=r
    for step,p in archives.items():
        r=read(p)["summary"]
        if int(r["step"])!=step: raise ValueError(f"Archive step mismatch: {p}")
        for key,val in r.items():
            if key not in metrics.get(step,{}): metrics.setdefault(step,{})[key]=val
    return checkpoints,archives,metrics


def extract_inputs(a, run, step, ck_path, ar_path, metrics):
    import torch
    from metrics import (_holder_from,_weightwatcher_analyzer,_frame_rows,
                         _normalize_fit,WW_COMMON_OPTIONS)
    from weightwatcher import WeightWatcher
    from weightwatcher.constants import DEFAULT_PARAMS
    ar=read(ar_path) if ar_path else None
    old={r["matrix"]:r for r in (ar or {}).get("layers",[])}
    exact=(ar or {}).get("exact_spectra",{})
    state=None
    if ck_path:
        ck=torch.load(ck_path,map_location="cpu",weights_only=True)
        if int(ck["metrics"]["step"])!=step: raise ValueError("Checkpoint step mismatch")
        for key,val in ck["metrics"].items():
            if key in metrics and finite(val) and finite(metrics[key]) and not math.isclose(val,metrics[key],rel_tol=1e-7,abs_tol=1e-8):
                raise ValueError(f"Metric mismatch: {step} {key}")
            metrics[key]=val
        state=ck["model"]; del ck
        matrices={name:state[key] for name,key in NAMES.items()}
        if len(old)!=42:
            random.seed(42); np.random.seed(42); torch.manual_seed(42)
            opts={**WW_COMMON_OPTIONS,"mp_fit":False,"fix_fingers":"clip_xmax"}
            raw=_weightwatcher_analyzer(matrices,**opts)
            found,extra=_frame_rows(raw,list(matrices))
            if extra: raise ValueError("Unmatched original WW rows")
            old={name:_normalize_fit(found.get(name),"clip_xmax") for name in matrices}
            for v in old.values(): v["source"]="recomputed_legacy"
        else:
            old={name:{**v,"source":"archived_original"} for name,v in old.items()}
        params=DEFAULT_PARAMS.copy(); params["svd_method"]="accurate"
        output=[]
        for name,W in matrices.items():
            holder=_holder_from({name:W})
            ww=WeightWatcher(model=holder)
            d=ww.describe()
            if len(d)!=1: raise ValueError(f"{name}: expected one WW layer, got {len(d)}")
            lam=spectrum(ww.get_ESD(layer=int(d.iloc[0]["layer_id"]),params=params))
            if name in exact:
                ref=spectrum(exact[name]["eigenvalues"])
                if len(ref)!=len(lam) or not np.allclose(lam/lam.sum(),ref/ref.sum(),rtol=2e-3,atol=1e-7):
                    raise ValueError(f"{name}: WW ESD disagrees with archived spectrum at {step}")
            output.append((name,list(W.shape),lam.tolist(),old.get(name),"WeightWatcher.get_ESD"))
        return output
    if set(exact)!=set(NAMES):
        raise ValueError(f"{run} step {step}: no weights and incomplete archived ESDs")
    if set(old)!=set(NAMES):
        raise ValueError(f"{run} step {step}: incomplete original WW records")
    return [(name,exact[name]["shape"],exact[name]["eigenvalues"],
             {**old[name],"source":"archived_original"},"archived_exact_svd_no_weights")
            for name in NAMES]


def summarize(rows):
    out={}
    for group, selected in [("all",rows),("qk",[r for r in rows if r["role"] in ("Q","K")])]+[
        (role.lower(),[r for r in rows if r["role"]==role]) for role in ROLES]:
        for label, new in (("new",True),("old",False)):
            weights=[]
            for r in selected:
                if new:
                    val,w=r.get("alpha"),r.get("weight")
                else:
                    val,D,k=r.get("old_alpha"),r.get("old_D"),r.get("old_k")
                    w=(k/r["M"])/(D+.02) if finite(k) and finite(D) and 0<k<=r["M"] and 0<=D<=1 and r.get("old_status")=="success" else None
                if finite(val) and finite(w) and w>0: weights.append((val,w))
            out[f"{group}_{label}_alpha"]=sum(v*w for v,w in weights)/sum(w for _,w in weights) if weights else None
            out[f"{group}_{label}_valid"]=len(weights)
        interior=[r for r in selected if r.get("status")=="ok" and finite(r.get("weight")) and r["weight"]>0]
        out[f"{group}_new_alpha_interior"]=sum(r["alpha"]*r["weight"] for r in interior)/sum(r["weight"] for r in interior) if interior else None
        for tag in ("fixed","e_onset","alpha_onset"):
            gaps=[r[f"erg_{tag}_gap"] for r in selected if r.get(f"erg_{tag}_gap") is not None and r.get("status") in ("ok","bound") and r.get("k",0)>0]
            out[f"{group}_{tag}_mean_gap"]=float(np.mean(gaps)) if gaps else None
            out[f"{group}_{tag}_mean_abs_gap"]=float(np.mean(np.abs(gaps))) if gaps else None
            out[f"{group}_{tag}_gap_count"]=len(gaps)
    return out


def fit_campaign(a):
    source_paths(a)
    # Verify the existing pinned WW checkout; never install or upgrade the
    # original experiment environments.
    import importlib.metadata as md
    dist=md.distribution("weightwatcher")
    origin=json.loads(dist.read_text("direct_url.json") or "{}")
    pin=origin.get("vcs_info",{}).get("commit_id")
    if pin!=WW_PIN:
        raise RuntimeError(f"Expected original WeightWatcher commit {WW_PIN}; found {pin}")
    all_rows=[]; trajectories=[]; best=[]
    for variant,run in (("full",a.full_run),("depth",a.depth_run)):
        if not run.is_dir(): raise FileNotFoundError(run)
        checkpoints,archives,metrics=inventory(run)
        if not checkpoints and not archives: raise RuntimeError(f"No checkpoint spectra in {run}")
        for step in sorted(set(checkpoints)|set(archives)):
            cp,ar=checkpoints.get(step),archives.get(step)
            record=a.out/"records"/variant/f"step-{step:08d}.json"
            # Fingerprint both original inputs, with a cheap stat identity for
            # large immutable weights; the selected SVD checkpoint also gets SHA256.
            sig={"archive_sha256":sha(ar) if ar else None,
                 "weights":None if cp is None else [str(cp.resolve()),cp.stat().st_size,cp.stat().st_mtime_ns],
                 "estimator":ESTIMATOR,"trainer":TRAINER,"ww":WW_PIN,"audit_sha256":sha(Path(__file__))}
            got=read(record)
            if got and got["signature"]==sig:
                rows=got["rows"]; metrics[step]=got["metrics"]
            else:
                m=metrics.setdefault(step,{})
                inputs=extract_inputs(a,run,step,cp,ar,m)
                with ProcessPoolExecutor(max_workers=a.workers) as pool:
                    rows=list(pool.map(fit_one,inputs))
                if len(rows)!=42 or set(r["matrix"] for r in rows)!=set(NAMES):
                    raise ValueError(f"Incomplete 42-matrix coverage at {variant} {step}")
                atomic(record,dict(signature=sig,metrics=m,rows=rows))
            flat=[{k:v for k,v in r.items() if k not in ("old","fit","eigenvalues","selected_ranks")} for r in rows]
            all_rows.extend(dict(variant=variant,step=step,**r) for r in flat)
            trajectories.append(dict(variant=variant,step=step,weights_available=cp is not None,
                 **{k:v for k,v in metrics.get(step,{}).items() if k!="step"},
                 **summarize(rows)))
            print(f"{variant} step {step}: 42 spectra; {sum(r['status']=='ok' for r in rows)} interior fits",flush=True)
        known=[(m["validation_ppl"],s) for s,m in metrics.items() if s>0 and finite(m.get("validation_ppl"))]
        saved=[(v,s) for v,s in known if s in checkpoints]
        if not saved: raise RuntimeError(f"No saved trained checkpoint with validation PPL: {run}")
        v,s=min(saved); best_v,best_s=min(known)
        best.append(dict(variant=variant,step=s,validation_ppl=v,recorded_best_step=best_s,
                         recorded_best_ppl=best_v,is_recorded_best=s==best_s,
                         checkpoint=str(checkpoints[s]),checkpoint_sha256=sha(checkpoints[s]),
                         run=str(run.resolve())))
    table(a.out/"layers.csv",all_rows)
    table(a.out/"trajectory.csv",trajectories)
    atomic(a.out/"best.json",best)
    print(json.dumps(best,indent=2),flush=True)


def svd_campaign(a):
    source_paths(a)
    import torch
    from transformers import GPTNeoXConfig
    from residual_model import build_decoder
    from tuned_train import check_data, eval_ppl
    out=a.out/"svd"
    selection=read(a.out/"best.json")
    if not selection: raise RuntimeError("Run the spectral stage first")
    rt=None
    if a.device=="tpu":
        from tpu_backend import setup
        rt=setup(a.out/"runtime"); device=rt.device
        if a.micro%8: raise ValueError("TPU microbatch must divide over 8 chips")
    else: device=torch.device("cpu")
    for choice in selection:
        variant,step=choice["variant"],choice["step"]
        run=Path(choice["run"]); path=Path(choice["checkpoint"])
        if sha(path)!=choice["checkpoint_sha256"]: raise ValueError("Checkpoint changed after selection")
        proto=read(run/"protocol.json")
        if not proto: raise FileNotFoundError(run/"protocol.json")
        data_dir=run.parent.parent/"data"
        identity=check_data(data_dir)
        if identity!=proto["data"]: raise ValueError("Data identity differs from checkpoint protocol")
        arrays={s:np.memmap(data_dir/(s+".bin"),dtype="<u2",mode="r") for s in SPLITS}
        config=GPTNeoXConfig.from_dict(proto["model"])
        ctx=proto["recipe"]["context"]
        ck=torch.load(path,map_location="cpu",weights_only=True)
        state=ck["model"]; archived=ck["metrics"]; del ck
        rows=read(a.out/"records"/variant/f"step-{step:08d}.json")["rows"]
        by_name={r["matrix"]:r for r in rows}
        decompositions={}
        for name,key in NAMES.items():
            if by_name[name]["role"] in ("Q","K"):
                W=state[key].detach().double()
                u,s,vh=torch.linalg.svd(W,full_matrices=False)
                fit_lam=np.asarray(by_name[name]["eigenvalues"])
                actual=s.square().numpy()
                if len(actual)!=len(fit_lam) or not np.allclose(actual/actual.sum(),fit_lam/fit_lam.sum(),rtol=2e-3,atol=1e-7):
                    raise ValueError(f"{variant}/{name}: actual weight spectrum does not match fit")
                decompositions[name]=(u,s,vh)
        def ranks(cond):
            r={}
            if cond=="base": return r
            for name,(u,s,vh) in decompositions.items():
                row=by_name[name]; M=len(s)
                if cond in ("sharp","erg"):
                    if row["status"] not in ("ok","bound") or row.get("k",0)==0:
                        raise ValueError(f"{name}: no usable Sharp MP tail")
                    k=row["svd_rank"] if cond=="sharp" else row.get("erg_alpha_onset_rank")
                    if k is None: raise ValueError(f"{name}: no ERG crossing")
                elif cond in ("r25","r50","r75"): k=max(1,math.ceil(M*int(cond[1:])/100))
                elif cond=="e88": k=int(torch.searchsorted(s.square().cumsum(0)/s.square().sum(),.88).item())+1
                else: raise ValueError(cond)
                r[name]=min(M,int(k))
            return r
        for cond in a.conditions.split(","):
            dest=out/variant/f"{step:08d}-{cond}.json"
            receipt=dict(variant=variant,step=step,condition=cond,device=a.device,micro=a.micro,
                         checkpoint_sha256=choice["checkpoint_sha256"],fit_sha256=sha(a.out/"records"/variant/f"step-{step:08d}.json"),
                         audit_sha256=sha(Path(__file__)))
            got=read(dest)
            if got and got["receipt"]==receipt: continue
            rr=ranks(cond)
            model=build_decoder(config,mode=variant).eval()
            model.load_state_dict(state,strict=True)
            params=dict(model.named_parameters())
            details=[]
            with torch.no_grad():
                for name,k in rr.items():
                    u,s,vh=decompositions[name]; key=NAMES[name]
                    params[key].copy_(((u[:,:k]*s[:k])@vh[:k]).to(params[key].dtype))
                    details.append(dict(matrix=name,rank=k,M=len(s),alpha=by_name[name]["alpha"],
                        energy=float((s[:k].square().sum()/s.square().sum()).item())))
            model=model.to(device)
            if rt:
                for t in (*model.parameters(),*model.buffers()): rt.replicate(t)
            partial=out/variant/f"{step:08d}-{cond}.partial.json"
            prior=read(partial)
            scores=prior["ppl"] if prior and prior["receipt"]==receipt else {}
            for split in SPLITS:
                if split not in scores:
                    scores[split]=eval_ppl(model,arrays[split],ctx,a.micro,device,rt)
                    atomic(partial,dict(receipt=receipt,ppl=scores))
                print(f"{variant} {cond} {split}: {scores[split]:.6f}",flush=True)
            if cond=="base":
                checks={"validation":"validation_ppl","test":"test_ppl","train":"train_full_ppl"}
                for split,key in checks.items():
                    if finite(archived.get(key)) and not math.isclose(scores[split],archived[key],rel_tol=a.baseline_rtol):
                        raise RuntimeError(f"Intact {variant} {split} differs from archived {archived[key]}: {scores[split]}; check runtime/precision")
            atomic(dest,dict(receipt=receipt,ppl=scores,ranks=details,
                             target_counts={s:len(arrays[s])-1 for s in SPLITS},archived=archived))
            if partial.exists(): partial.unlink()
            del model,params
    summary=[]; rank_rows=[]
    for choice in selection:
        variant,step=choice["variant"],choice["step"]
        base=read(out/variant/f"{step:08d}-base.json")
        if not base: raise RuntimeError("Intact baseline missing")
        for cond in a.conditions.split(","):
            r=read(out/variant/f"{step:08d}-{cond}.json")
            if not r: continue
            rank_rows.extend(dict(variant=variant,step=step,condition=cond,**x) for x in r["ranks"])
            for split in SPLITS:
                before,after=base["ppl"][split],r["ppl"][split]
                summary.append(dict(variant=variant,step=step,condition=cond,split=split,
                    targets=r["target_counts"][split],base_ppl=before,truncated_ppl=after,
                    delta_ppl=after-before,delta_pct=100*(after/before-1),
                    mean_energy=float(np.mean([x["energy"] for x in r["ranks"]])) if r["ranks"] else 1.))
    table(a.out/"svd_perplexity.csv",summary)
    table(a.out/"svd_ranks.csv",rank_rows)


def plots(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    tr=pd.read_csv(a.out/"trajectory.csv")
    lr=pd.read_csv(a.out/"layers.csv")
    out=a.out/"plots"; out.mkdir(exist_ok=True)
    for group in ("all","qk"):
        for x in ("step","validation_ppl","test_ppl","train_full_ppl"):
            if x not in tr: continue
            fig,ax=plt.subplots(figsize=(8,5))
            for variant,d in tr.groupby("variant"):
                d=d.sort_values("step")
                for kind,style in (("new","-"),("old","--")):
                    col=f"{group}_{kind}_alpha"
                    z=d[[x,col]].dropna()
                    ax.plot(z[x],z[col],style,marker=".",label=f"{variant} {kind}")
            ax.axhline(2,color="gray",linestyle=":"); ax.set(xlabel=x,ylabel="confidence-weighted alpha")
            ax.legend(); fig.tight_layout(); fig.savefig(out/f"{group}_alpha_vs_{x}.png",dpi=180); plt.close(fig)
    for variant,d in lr[lr.role.isin(["Q","K"])].groupby("variant"):
        for role,z in d.groupby("role"):
            fig,ax=plt.subplots(figsize=(8,5))
            for block,b in z.groupby("block"):
                b=b.sort_values("step")
                ax.plot(b.step,b.alpha.where(b.status.isin(["ok","bound"])),marker=".",label=f"block {block}")
            ax.axhline(2,color="gray",linestyle=":"); ax.set(xlabel="step",ylabel="Sharp MP alpha",title=f"{variant} {role}")
            ax.legend(); fig.tight_layout(); fig.savefig(out/f"{variant}_{role}.png",dpi=180); plt.close(fig)
    for col in ("validation_ppl","test_ppl","train_full_ppl","qk_alpha_onset_mean_abs_gap"):
        if col not in tr: continue
        fig,ax=plt.subplots(figsize=(8,5))
        for v,d in tr.groupby("variant"):
            d=d.sort_values("step"); ax.plot(d.step,d[col],marker=".",label=v)
        ax.set(xlabel="step",ylabel=col); ax.legend(); fig.tight_layout(); fig.savefig(out/f"{col}_vs_step.png",dpi=180); plt.close(fig)


def selftest():
    y=np.array([8.,4.,2.,1.,.5,.25,.125,.0625,.03125,.015625,.0078125,.00390625])
    r=erg(y,math.log(1.9),3)
    assert r["rank"]==6 and r["rank_nearest"]==5 and r["gap"]==3, r
    assert tail_ks([1.,2.,4.],2.)==.5
    assert erg(y,math.log(1.9),3)["rank"]==erg(y*10,math.log(19),3)["rank"]
    assert len(NAMES)==42
    print("Numerical conventions and 42-matrix inventory passed")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("fit","svd","plots","selftest"))
    p.add_argument("--sources",type=Path)
    p.add_argument("--full-run",type=Path)
    p.add_argument("--depth-run",type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--device",choices=("cpu","tpu"),default="tpu")
    p.add_argument("--micro",type=int,default=8)
    p.add_argument("--conditions",default="base,sharp,erg,r25,r50,e88")
    p.add_argument("--baseline-rtol",type=float,default=.005)
    a=p.parse_args()
    if a.action=="selftest": return selftest()
    if a.out is None: p.error("--out required")
    a.out=a.out.resolve(); a.out.mkdir(parents=True,exist_ok=True)
    if a.action=="plots": return plots(a)
    if not a.sources: p.error("--sources required")
    if a.action=="fit":
        if not a.full_run or not a.depth_run or a.workers<1: p.error("two run roots and positive worker count required")
        return fit_campaign(a)
    if a.micro<1 or not a.conditions.startswith("base,"): p.error("positive microbatch; conditions must start with base")
    return svd_campaign(a)


if __name__=="__main__": main()
