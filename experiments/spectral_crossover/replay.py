"""Fixed-cutoff rank and crossover diagnostics, independent of density fitting.
No training; input spectra are squared singular values. All ranks descending.
"""
import argparse, glob, hashlib, json, traceback
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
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
    ccdf=np.log(np.maximum(surv,1e-300))
    mask=(grid>np.quantile(z,.1))&(grid<np.quantile(z,.9))&(grid>grid[0]+2*bandwidth)&(grid<grid[-1]-2*bandwidth)&(dens>dens.max()*1e-6)
    result={}
    for name,v in [("pdf",pdf),("ccdf",ccdf)]:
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
                  rank99=int(np.searchsorted(np.cumsum(p[::-1]),.99)+1) if len(p) else 0)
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
                a,t,k=f["alpha"],f["tail_onset"],f["posterior_k"];on=t
                r.update(mp_edge=f["bulk_mean"]*(1+np.sqrt(f["q"]))**2)
            else:
                f=fit_silverstein(x,(m,n))
                if not f["converged"] or f["init_source"]!="sharp_mp":raise ValueError("unresolved")
                a,t,k=f["alpha"],f["empirical_cutoff"],f["k"];on=f["population_onset"]
                r.update(fit_rank=f["fit_rank"],excluded=f["excluded_modes"],cdf_ks=f["cdf_ks"],alpha_spread=f["alpha_spread"])
            r.update(alpha=a,cut=t,onset=on,k=k,alpha_domain="population" if method=="Silverstein" else "empirical")
            q=rankfit(x,t);r.update(q)
            if "rank_alpha" in q:r["rank_minus_model_alpha"]=q["rank_alpha"]-a
            try:
                e=sharp_mp_erg(x,a,on,k);r.update(erg=e["num_ERG_spikes"],gap=e["ERG_gap"],old_gap=frobenius_erg(x,k)["ERG_gap_old"])
            except Exception as e:r["erg_error"]=str(e)
            if "left_entropy" in row:
                h=int(np.sum((x>=t)&(x>0)))
                # Descriptive Haar expectation; not a hypothesis-test threshold.
                from scipy.special import digamma
                for side in ("left","right"):
                    ent=np.asarray(row[side+"_entropy"]);dim=row[side+"_dim"]
                    expected=digamma(dim/2+1)-digamma(1.5)
                    low=ent<expected-.15
                    r[side+"_low_count"]=int(low.sum())
                    r[side+"_low_tail"]=int(low[:h].sum())
                    r[side+"_low_recall"]=float(low[:h].sum()/low.sum()) if low.sum() else np.nan
        except Exception as e:
            r["status"]=str(e)
            for k,v in getattr(e,"diagnostics",{}).items():
                if np.isscalar(v):r["failure_"+k]=v
        fits.append(r)
    if cross:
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

def main():
    p=argparse.ArgumentParser();p.add_argument("--atlas",type=Path);p.add_argument("--setol",type=Path);p.add_argument("--control",action="store_true")
    p.add_argument("--shard",type=int,default=0);p.add_argument("--shards",type=int,default=1);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True); rows=[]
    if a.atlas:
        rows=[json.loads(l) for path in sorted(a.atlas.glob("*.jsonl")) if path.stem!="entropy" for l in path.open()]
    if a.setol:
        for path in sorted(a.setol.rglob("final.npz")):
            with np.load(path,allow_pickle=False) as z:
                for k in z.files:
                    if k.endswith(".weight") and z[k].ndim==2:
                        rows.append(matrix_case(z[k],"SETOL",str(path),k))
        if not rows:raise RuntimeError("no archived SETOL matrices")
    if a.control:
        for m,n in [(128,128),(128,256),(128,784),(256,256),(256,512)]:
            for seed in range(8):
                rng=np.random.default_rng(seed)
                w=rng.normal(size=(m,n))/np.sqrt(n)
                rows.append(matrix_case(w,"Gaussian-null",f"{m}x{n}/{seed}","control"))
    assert rows
    for i in range(a.shard,len(rows),a.shards):
        f,c=analyze(rows[i],a.out,f"case-{i:04d}")
        for name,data in [("fits",f),("crossover",c)]:
            df=pd.DataFrame(data)
            # JSONL permits changing columns on failure; merge to CSV at end.
            with (a.out/(name+".jsonl")).open("a") as fp:
                fp.write(df.to_json(orient="records",lines=True))
        print(i,len(rows),flush=True)
    for name in ("fits","crossover"):
        path=a.out/(name+".jsonl")
        if path.exists():pd.read_json(path,lines=True).to_csv(a.out/(name+".csv"),index=False)

if __name__=="__main__":main()
