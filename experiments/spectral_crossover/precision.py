"""Fixed-cutoff rank and crossover diagnostics, independent of density fitting.
No training; input spectra are squared singular values. All ranks descending.
"""
import argparse, glob, hashlib, json, traceback
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from functools import lru_cache
from scipy.special import logsumexp
from weightwatcher.WW_powerlaw import WWFit
from weightwatcher.WW_sharp_mp import fit_sharp_mp, sharp_mp_erg, frobenius_erg
from weightwatcher.WW_silverstein import fit_silverstein
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def rankfit(x, cut):
    y=x[(x>=cut)&(x>0)][::-1]
    if len(y)<8 or np.ptp(np.log(y))<1e-12:
        return dict(rank_count=len(y),rank_status="insufficient distinct modes")
    r=np.log(np.arange(1,len(y)+1)-.5); z=np.log(y)
    b,a=np.polyfit(r,z,1); pred=a+b*r
    beta=-b
    w=max(5,len(y)//4)
    slopes=[-np.polyfit(r[i:i+w],z[i:i+w],1)[0] for i in range(0,len(y)-w+1,max(1,w//3))]
    return dict(rank_count=len(y),rank_status="ok" if beta>0 else "nonpositive beta",
                rank_beta=beta,rank_alpha=1+1/beta if beta>0 else np.nan,
                rank_rmse=np.sqrt(np.mean((z-pred)**2)),rank_r2=1-np.sum((z-pred)**2)/np.sum((z-z.mean())**2),
                rank_beta_iqr=np.subtract(*np.percentile(slopes,[75,25])),
                rank_beta_min=min(slopes),rank_beta_max=max(slopes))

def crossover(x, bandwidth):
    """Log-density and log-survival on a shared log-lambda grid.
    Return strongest curvature only in central 10–90% of positive modes.
    Max curvature is a descriptive candidate, not a validated onset.
    """
    z=np.log(x[x>0])
    if len(z)<20 or np.ptp(z)<1e-10:return None
    grid=np.linspace(z[0],z[-1],256)
    dx=grid[1]-grid[0]
    counts,_=np.histogram(z,bins=np.r_[grid-dx/2,grid[-1]+dx/2])
    dens=gaussian_filter1d(counts.astype(float),bandwidth/dx,mode="constant")
    dens/=dens.sum()*dx
    surv=(np.cumsum(dens[::-1])[::-1]-.5*dens)*dx
    pdf=np.log(np.maximum(dens,1e-300))-grid
    # Independent empirical survival: interpolate midpoint log-ranks on the
    # log-eigenvalue grid, then smooth the log-survival directly.
    zz,idx,cnt=np.unique(z,return_index=True,return_counts=True)
    if len(zz)<8:return None
    logs=np.log((len(z)-idx-.5*cnt)/len(z))
    ccdf=gaussian_filter1d(np.interp(grid,zz,logs),bandwidth/dx,mode="nearest")
    integrated=np.log(np.maximum(surv,1e-300))
    mask=(grid>np.quantile(z,.1))&(grid<np.quantile(z,.9))&(grid>grid[0]+2*bandwidth)&(grid<grid[-1]-2*bandwidth)&(dens>dens.max()*1e-6)
    result={}
    for name,v in [("pdf",pdf),("ccdf",ccdf),("integrated_ccdf",integrated)]:
        slope=np.gradient(v,dx); curv=np.gradient(slope,dx)
        eligible=np.flatnonzero(mask)
        if len(eligible):
            i=eligible[np.argmax(np.abs(curv[eligible]))]
            result[name+"_cross"]=float(np.exp(grid[i]))
            result[name+"_cross_rank"]=int(np.sum(x>=np.exp(grid[i])))
            result[name+"_curvature"]=float(curv[i])
        result[name+"_slope"]=slope
    return grid,pdf,ccdf,result

def entropy(v):
    p=v*v
    return -np.sum(p*np.log(np.maximum(p,1e-300)),axis=1)

def matrix_case(w,group,source,role):
    w=np.asarray(w,dtype=float)
    u,s,v=np.linalg.svd(w,full_matrices=False)
    return dict(group=group,source=source,role=role,m=min(w.shape),n=max(w.shape),
                x=(s[::-1]**2).tolist(),left_entropy=entropy(u.T).tolist(),
                right_entropy=entropy(v).tolist(),left_dim=w.shape[0],right_dim=w.shape[1])

def analyze(row, out, ident):
    x=np.sort(np.asarray(row["x"],float)); m,n=int(row["m"]),int(row["n"])
    assert len(x)==m and np.all(np.isfinite(x)) and np.min(x)>=0
    common={k:v for k,v in row.items() if k not in ("x","left_entropy","right_entropy")}
    p=x[x>0]/max(x.sum(),1e-300)
    common.update(case=ident,digest=hashlib.sha256(x.astype("<f8").tobytes()).hexdigest(),
                  aspect=m/n, resolved=int(np.sum(x>x[-1]*1e-12)),
                  energy_effective_rank=np.exp(-np.sum(p*np.log(p))) if len(p) else 0,
                  rank99=int(np.searchsorted(np.cumsum(p[::-1]),.99)+1) if len(p) else 0,
                  stable_rank=float(x.sum()/x[-1]) if x[-1]>0 else 0,
                  min_relative=float(x[0]/x[-1]) if x[-1]>0 else 0)
    cross=[]
    for bw in (.12,.24,.48):
        c=crossover(x,bw)
        if c is not None:
            g,pdf,ccdf,stats=c
            cross.append(dict(common,bandwidth=bw,**{k:v for k,v in stats.items() if not k.endswith("_slope")}))
            if bw==.24: middle=c
    fits=[]
    for method in ("MLE","Slope-MP","Silverstein"):
        r=dict(common,method=method,status="ok",vector_status="available" if "left_entropy" in row else "weights unavailable")
        try:
            if method=="MLE":
                f=WWFit(x[x>0]); a,t,k=float(f.alpha),float(f.xmin),len(f.data); on=t
            elif method=="Slope-MP":
                f=fit_sharp_mp(x,(m,n))
                if not f["converged"]:raise ValueError("unresolved")
                a,on,k=f["alpha"],f["tail_onset"],f["posterior_k"]
                edge=f["bulk_mean"]*(1+np.sqrt(f["q"]))**2
                t=max(on,edge)
                r.update(mp_edge=edge,posterior_indices=list(map(int,f["posterior_indices"])),onset_rank_alpha=rankfit(x,on).get("rank_alpha"))
            else:
                f=fit_silverstein(x,(m,n))
                if not f["converged"] or f["init_source"]!="sharp_mp":raise ValueError("unresolved")
                a,t,k=f["alpha"],f["empirical_cutoff"],f["k"];on=f["population_onset"]
                r.update(fit_rank=f["fit_rank"],excluded=f["excluded_modes"],cdf_ks=f["cdf_ks"],alpha_spread=f["alpha_spread"],init_raw=f["init_raw"],alpha_init=f["alpha_init"],n_starts=f["n_starts"],n_valid_starts=f["n_valid_starts"])
            r.update(alpha=a,cut=t,onset=on,k=k,alpha_domain="population" if method=="Silverstein" else "empirical")
            q=rankfit(x,t);r.update(q)
            yt=x[(x>=t)&(x>0)]
            if len(yt)>=2 and np.sum(np.log(yt/t))>0:r["fixed_cutoff_mle"]=1+len(yt)/np.sum(np.log(yt/t))
            r["tested_k"]=len(yt)
            r["short_test"]=len(yt)<10
            r["at_bound"]=bool(f.get("alpha_at_bound",False)) if isinstance(f,dict) else False
            if "rank_alpha" in q:r["rank_minus_model_alpha"]=q["rank_alpha"]-a
            try:
                e=sharp_mp_erg(x,a,on,k);r.update(erg=e["num_ERG_spikes"],gap=e["ERG_gap"],old_gap=frobenius_erg(x,k)["ERG_gap_old"])
            except Exception as e:r["erg_error"]=str(e)
            if "left_entropy" in row:
                h=int(np.sum((x>=t)&(x>0)))
                # Descriptive Haar expectation; not a hypothesis-test threshold.
                for side in ("left","right"):
                    ent=np.asarray(row[side+"_entropy"]);dim=row[side+"_dim"]
                    threshold=haar_threshold(int(dim))
                    low=ent<threshold
                    ids=np.asarray(r.get("posterior_indices",list(range(int(k)))),dtype=int)
                    r[side+"_threshold"]=threshold
                    r[side+"_low_selected"]=int(low[ids].sum())
                    r[side+"_selected_recall"]=float(low[ids].sum()/low.sum()) if low.sum() else np.nan
                    r[side+"_selected_precision"]=float(low[ids].mean()) if len(ids) else np.nan
                    r[side+"_low_count"]=int(low.sum())
                    r[side+"_low_tail"]=int(low[:h].sum())
                    r[side+"_low_recall"]=float(low[:h].sum()/low.sum()) if low.sum() else np.nan
        except Exception as e:
            r["status"]=str(e)
            for k,v in getattr(e,"diagnostics",{}).items():
                if np.isscalar(v):r["failure_"+k]=v
        fits.append(r)
    if cross and any(c["bandwidth"]==.24 for c in cross):
        g,pdf,ccdf,stats=middle
        fig,ax=plt.subplots(1,3,figsize=(12,3.5))
        xx=x[x>0][::-1]
        ax[0].plot(np.arange(1,len(xx)+1)-.5,xx);ax[0].set(xscale="log",yscale="log",xlabel="rank - 1/2",ylabel="eigenvalue")
        ax[1].plot(g,pdf);ax[1].set(xlabel="log eigenvalue",ylabel="log PDF")
        ax[2].plot(g,ccdf);ax[2].set(xlabel="log eigenvalue",ylabel="log CCDF")
        for rr in fits:
            if rr["status"]=="ok":
                ax[0].axvline(rr["rank_count"],label=rr["method"],alpha=.7)
                for a in ax[1:]:a.axvline(np.log(rr["cut"]),alpha=.7)
        ax[0].legend(fontsize=7);fig.tight_layout()
        fig.savefig(out/f"{ident}.png",dpi=120);plt.close(fig)
    return fits,cross


@lru_cache(None)
def haar_threshold(dim):
    rng=np.random.default_rng(np.random.SeedSequence([81731,dim,4096]))
    v=rng.standard_normal((4096,dim))
    v/=np.linalg.norm(v,axis=1,keepdims=True)
    return float(np.quantile(entropy(v),.05))

def trap_stability(w,ident,out):
    """Use WW's existing detector. Restore each shuffled rank-one matrix to
    the original coordinates, then take its SVD and compare original modes.
    Five independent shuffles; no trap inferred from eigenvalues alone."""
    import torch, weightwatcher as ww
    from weightwatcher.trap_analysis import analyze_traps
    w=np.asarray(w,dtype=np.float64)
    model=torch.nn.Sequential(torch.nn.Linear(w.shape[1],w.shape[0],bias=False,dtype=torch.float64))
    with torch.no_grad(): model[0].weight.copy_(torch.from_numpy(w.copy()))
    u,s,vh=np.linalg.svd(w,full_matrices=False)
    seeds=(19,37,59,83,107)
    variants=[]
    for seed in seeds:
        try:
            watcher=ww.WeightWatcher(model=model)
            rows,state=analyze_traps(watcher,model=model,min_evals=1,max_evals=100000,
                rng=seed,return_artifacts=True,trap_burden=False,
                compute_original_basis=False,compute_original_trap_svd=False,
                compute_full_bulk_reference=False,plot=False)
            layers=list((state or {}).get("layers",{}).values())
            if len(layers)!=1:raise ValueError("expected one inspected layer")
            layer=layers[0]; p=np.asarray(layer["permuted_ids"],int)
            U,S,V=layer["U_perm"],layer["S_perm"],layer["Vh_perm"]
            def undo(a):
                q=np.empty(a.size);q[p]=a.ravel()
                return q.reshape(a.shape)
            orig=undo((U*S)@V)
            if orig.shape!=w.shape:
                if orig.T.shape!=w.shape:raise ValueError("shape mismatch")
                transpose=True
            else:transpose=False
            orig=orig.T if transpose else orig
            scale=np.vdot(w,orig)/np.vdot(w,w)
            np.testing.assert_allclose(orig,scale*w,rtol=2e-5,atol=2e-7*np.max(np.abs(orig)))
            candidates=[]
            for ix in layer["trap_mode_indices_0based"]:
                t=undo(S[ix]*np.outer(U[:,ix],V[ix,:]))
                if transpose:t=t.T
                a,sv,b=np.linalg.svd(t,full_matrices=False)
                left=np.abs(u.T@a[:,0])**2;right=np.abs(vh@b[0,:])**2
                mode=int(np.argmax(left*right))
                candidates.append(dict(seed=seed,trap_index=int(ix),mode=mode,left_mode=int(left.argmax()),
                    right_mode=int(right.argmax()),left_mass=float(left[mode]),right_mass=float(right[mode]),
                    trap_leading_energy=float(sv[0]**2/np.sum(sv**2)),u=a[:,0],v=b[0,:]))
            variants.append((seed,candidates))
            emit(out/"trap_runs.jsonl",dict(case=ident,seed=seed,status="ok",traps=len(candidates)))
        except Exception as e:
            emit(out/"trap_runs.jsonl",dict(case=ident,seed=seed,status=repr(e),traps=None))
    for seed,candidates in variants:
        for a in candidates:
            others=[]
            for seed2,c2 in variants:
                if seed2==seed:continue
                # Match using original-basis vector similarity, not shuffled index.
                if c2:
                    b=max(c2,key=lambda b:float(np.dot(a["u"],b["u"])**2*np.dot(a["v"],b["v"])**2))
                    others.append(dict(other_seed=seed2,other_mode=b["mode"],
                       same_original_mode=a["mode"]==b["mode"],
                       left_overlap=float(np.dot(a["u"],b["u"])**2),
                       right_overlap=float(np.dot(a["v"],b["v"])**2)))
                else:others.append(dict(other_seed=seed2,other_mode=None,same_original_mode=False,left_overlap=0.,right_overlap=0.))
            emit(out/"traps.jsonl",dict(case=ident,**{k:v for k,v in a.items() if k not in ("u","v")},matches=others))

def emit(path,r):
    with path.open("a") as f:f.write(json.dumps(r,default=lambda x:x.item() if np.isscalar(x) else x.tolist())+"\n")

def process(row,out,ident,w=None,do_traps=False):
    f,c=analyze(row,out,ident)
    for n,records in (("fits",f),("crossover",c)):
        for r in records:emit(out/(n+".jsonl"),r)
    if w is not None and do_traps:trap_stability(w,ident,out)
    print(ident,row["group"],row["role"],flush=True)

def from_weight(w,group,source,role,out,ident,meta=None,expected=None,do_traps=True):
    row=matrix_case(w,group,source,role);row.update(meta or {})
    if expected is not None:
        np.testing.assert_allclose(row["x"],expected,rtol=1e-6,atol=max(expected)*1e-11)
    process(row,out,ident,w,do_traps)

def main():
    import zipfile, shutil
    p=argparse.ArgumentParser()
    p.add_argument("kind",choices=["modern","setol","fashion","shakespeare","jepa","null"])
    p.add_argument("--tag",required=True);p.add_argument("--inputs",type=Path,default=Path("inputs"))
    p.add_argument("--atlas",type=Path,default=Path("experiments/kq_atlas/results"))
    p.add_argument("--out",type=Path,default=Path("output"))
    p.add_argument("--shard",type=int,default=0);p.add_argument("--shards",type=int,default=1)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    atlas=[json.loads(l) for path in sorted(a.atlas.glob("*.jsonl")) if path.stem!="entropy" for l in path.open()]
    assert len(atlas)==392,len(atlas)
    cases=[]
    if a.kind=="modern":
        for i,r in enumerate(atlas):
            if r["group"]=="Modern29M":process(r,a.out,f"modern-{i:04d}")
    elif a.kind=="setol":
        ps=sorted(a.inputs.rglob("final.npz"));assert len(ps)==5,ps
        for i,path in enumerate(ps):
            with np.load(path,allow_pickle=False) as z:
                for j,k in enumerate(sorted(z.files)):
                    if k.endswith(".weight") and z[k].ndim==2:
                        from_weight(z[k],"SETOL",str(path),k,a.out,f"{a.tag}-{i}-{j}",{"checkpoint_sha256":hashlib.file_digest(path.open("rb"),"sha256").hexdigest()})
    elif a.kind=="fashion":
        import torch
        arcs=list(a.inputs.rglob("*.zip"));assert len(arcs)==1,arcs
        arc=arcs[0];restored=a.inputs/"restored"
        receipt=arc.with_name(arc.name+".json")
        if receipt.exists():
            rec=json.loads(receipt.read_text())
            assert hashlib.file_digest(arc.open("rb"),"sha256").hexdigest()==rec["sha256"]
        with zipfile.ZipFile(arc) as z:
            for info in z.infolist():
                path=Path(info.filename);assert not path.is_absolute() and ".." not in path.parts
                if not info.is_dir():
                    dest=restored/path;dest.parent.mkdir(parents=True,exist_ok=True)
                    with z.open(info) as f,dest.open("wb") as o:shutil.copyfileobj(f,o)
        ps=sorted(restored.rglob("final.pt"));assert len(ps)==24,len(ps)
        epoch,seed=map(int,a.tag.split("-"))
        for i,path in enumerate(ps):
            done=json.loads((path.parent/"done.json").read_text())
            digest=hashlib.file_digest(path.open("rb"),"sha256").hexdigest()
            assert digest==done["checkpoint_hashes"]["final.pt"] and done["endpoint_epoch"]==epoch and done["spec"]["seed"]==seed
            ck=torch.load(path,map_location="cpu",weights_only=False) # archived user-owned file, verified against recorded SHA256
            assert ck["epoch"]==epoch and ck["spec"]==done["spec"]
            h=hashlib.sha256()
            for k,v in ck["model"].items():h.update(k.encode());h.update(v.detach().cpu().numpy().tobytes())
            assert h.hexdigest()==ck["model_hash"]
            for j in range(1,4):
                from_weight(ck["model"][f"fc{j}.weight"].numpy(),"FashionMNIST",str(path.relative_to(restored)),f"FC{j}",a.out,
                    f"fashion-{a.tag}-{i}-{j}",dict(epoch=epoch,seed=seed,optimizer=done["spec"]["arm"],setting=str(done["spec"]),checkpoint_sha256=digest))
    elif a.kind=="shakespeare":
        with np.load(a.inputs/"verified_weights.npz",allow_pickle=False) as z:
            for i,r in enumerate(atlas):
                if not r["group"].startswith(("AdamW","SGDM","Muon")):continue
                if i%a.shards!=a.shard:continue
                digest=hashlib.sha256(np.array(r["x"],dtype="<f8").tobytes()).hexdigest()
                w=z[digest]
                meta={k:v for k,v in r.items() if k not in ("x","m","n","group","source","role")}
                meta["atlas_digest"]=digest
                from_weight(w,r["group"],r["source"],r["role"],a.out,f"shake-{i:04d}",meta,r["x"])
    elif a.kind=="jepa":
        from safetensors import safe_open
        rmap={"1k":("facebook/ijepa_vith14_1k","f157467ea509bc356ff9f61fd3c0d840eec5e04e","ad6c1f6e318ace5633bea4496bc5c76248f6dc59c9a0d8a010cf31ed9dee2da8"),
              "22k":("facebook/ijepa_vith14_22k","ba3c4513ca2b0f0c010f80ae2265b3dbe1083039","a4f270231ec442c39788b175a982d7fae0b0ede990271604ec0e8ef6989ff478")}
        model,rev,sha=rmap[a.tag]
        import subprocess
        a.inputs.mkdir(exist_ok=True,parents=True);path=a.inputs/"model.safetensors"
        subprocess.run(["curl","-fLsS","--retry","3","--max-time","1800","-o",str(path),f"https://huggingface.co/{model}/resolve/{rev}/model.safetensors"],check=True)
        assert hashlib.file_digest(path.open("rb"),"sha256").hexdigest()==sha
        with safe_open(str(path),framework="numpy") as f:
            for i,r in enumerate(atlas):
                if r["group"]!="JEPA-"+a.tag or i%a.shards!=a.shard:continue
                key=f"encoder.layer.{r['block']}.attention.attention."+{"K":"key","Q":"query"}[r["role"]]+".weight"
                meta={k:v for k,v in r.items() if k not in ("x","m","n","group","source","role")}
                meta["checkpoint_sha256"]=sha;meta["tensor"]=key
                from_weight(f.get_tensor(key),r["group"],r["source"],r["role"],a.out,f"jepa-{i:04d}",meta,r["x"])
    elif a.kind=="null":
        shapes=sorted(set((int(r["m"]),int(r["n"])) for r in atlas)|{(300,784),(100,300),(10,100),(256,784),(256,256),(10,256)})
        for i,(m,n) in enumerate(shapes):
            if i%a.shards!=a.shard:continue
            for seed in range(8):
                rng=np.random.default_rng(np.random.SeedSequence([813,m,n,seed]))
                w=rng.normal(size=(m,n))/np.sqrt(n)
                u,s,v=np.linalg.svd(w,full_matrices=False)
                for mode,ww in [("Gaussian-null",w),("Rank-suppressed-null",(u[:,:max(1,3*m//4)]*s[:max(1,3*m//4)])@v[:max(1,3*m//4)])]:
                    from_weight(ww,mode,f"{m}x{n}/{seed}","control",a.out,f"null-{i}-{seed}-{mode}",dict(seed=seed,paired_shape=f"{m}x{n}"),do_traps=True)
    for name in ("fits","crossover","trap_runs","traps"):
        path=a.out/(name+".jsonl")
        if path.exists():pd.read_json(path,lines=True).to_csv(a.out/(name+".csv"),index=False)

if __name__=="__main__":main()
