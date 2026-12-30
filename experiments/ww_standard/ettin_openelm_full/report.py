"""Verify immutable returns, preserve gaps and publish per-family reports."""
import sys, os, math, json, tempfile, shutil
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from scipy.stats import spearmanr
import sweep as s
ROLES=["Q","K","V","O","up","gate","down"]
METHOD="k_over_N_shifted_harmonic"
EST=["MLE","Slope-MP"]
def means(g, fixed=None):
    if fixed is not None:
        g=g[g.apply(lambda x:(x.ww_block,x.ww_role) in fixed,axis=1)]
    a=pd.to_numeric(g.alpha,errors="coerce")
    usable=g.status.eq("success") & a.gt(1) & np.isfinite(a)
    k=pd.to_numeric(g.get("num_pl_spikes",pd.Series(np.nan,index=g.index)),errors="coerce")
    n=pd.to_numeric(g.get("N",pd.Series(np.nan,index=g.index)),errors="coerce")
    valid=usable & k.gt(0)&n.ge(k)&np.isfinite(k)&np.isfinite(n)
    a0=a[usable]; aa=a[valid]; kk=k[valid]; w=kk/n[valid]
    def h(weights): return 1+weights.sum()/(weights/(aa-1)).sum() if len(aa) else np.nan
    # Deterministic nonparametric resampling of matrix fits within a checkpoint.
    se=np.nan
    if len(aa)>1:
        rng=np.random.default_rng(713)
        idx=rng.integers(len(aa),size=(400,len(aa)))
        ww=w.to_numpy()[idx]; av=aa.to_numpy()[idx]
        se=float(np.std(1+ww.sum(axis=1)/(ww/(av-1)).sum(axis=1),ddof=1))
    def ar(weights): return (weights*aa).sum()/weights.sum() if len(aa) else np.nan
    rank=pd.to_numeric(g.get("gram_effective_rank",pd.Series(np.nan,index=g.index)),errors="coerce")
    return dict(expected=len(g),fits=int(usable.sum()),tail_fits=int(valid.sum()),gram_rank_count=int(rank.notna().sum()),arithmetic=a0.mean(),shifted_harmonic=1+len(a0)/(1/(a0-1)).sum() if len(a0) else np.nan,k_shifted_harmonic=h(kk),k_over_N_shifted_harmonic=h(w),k_over_N_arithmetic=ar(w),gram_effective_rank=rank.mean(),mean_erg=pd.to_numeric(g.get("ERG_gap",pd.Series(np.nan,index=g.index)),errors="coerce").mean(),mean_traps=pd.to_numeric(g.get("num_traps",pd.Series(np.nan,index=g.index)),errors="coerce").mean(),alpha_sd=a0.std(),alpha_sem=a0.sem(),tail_bootstrap_se=se)
def rho(x,y):
    good=np.isfinite(x)&np.isfinite(y)
    if good.sum()<5 or len(set(x[good]))<2 or len(set(y[good]))<2: return np.nan,np.nan,int(good.sum())
    v=spearmanr(x[good],y[good]); return float(v.statistic),float(v.pvalue),int(good.sum())
def writeplot(fig,p,pdf):
    fig.savefig(p,dpi=155,bbox_inches="tight"); pdf.savefig(fig,bbox_inches="tight"); plt.close(fig)
def report_family(family,rows,source_rev,existing):
    root=s.SYS/(family+"_full")/"results"
    root.mkdir(exist_ok=True,parents=True)
    plots=root/"plots"; plots.mkdir(exist_ok=True)
    coverage=[]; scores=[]; frames=[]; source_hashes={}; records={}
    for r in rows:
        ident={k:r[k] for k in ("index","model","nominal_M","tag","phase","step","sha")}
        if r.get("gap"):
            coverage.append(dict(ident,status="publisher_gap",detail=r["gap"])); continue
        if r.get("alias_of"):
            coverage.append(dict(ident,status="alias",detail=r["alias_of"])); continue
        path=s.key(r)
        if path not in existing:
            coverage.append(dict(ident,status="missing_return",detail="No verified return")); continue
        try:
            z=s.get(path,source_rev)
            with tempfile.TemporaryDirectory() as tmp: rec,df=s.extract(z,Path(tmp),r)
            ck=rec["checkpoint"]; test=rec["scores"]["test"]
            src=s.digest(z); source_hashes[path]=src; records[r["index"]]=(rec,df)
            n=len(df); fit=df.status.eq("success")&pd.to_numeric(df.alpha,errors="coerce").gt(1)
            coverage.append(dict(ident,status="verified",detail="; ".join(rec["issues"]),matrix_rows=n,fit_rows=int(fit.sum()),flagged_rows=int(df.ww_error.ne("").sum())))
            scores.append(dict(ident,ppl=test["ppl"],loss=test["loss"],targets=test["targets"],windows=len(test["nll"]),labels_sha=test["labels_sha"],target_sha=test["target_sha"],tokenizer_sha=ck["tokenizer_sha256"],weights_sha=ck["weights_sha256"],return_sha=src,source=path))
            frames.append(df.assign(**ident,ppl=test["ppl"]))
        except Exception as ex:
            coverage.append(dict(ident,status="audit_failed",detail=str(ex)[:600]))
    cov=pd.DataFrame(coverage); sc=pd.DataFrame(scores)
    cov.to_csv(root/"coverage.csv",index=False); sc.to_csv(root/"scores.csv",index=False)
    (root/"plan.json").write_text(s.dump(rows))
    (root/"raw_return_hashes.json").write_text(s.dump(source_hashes))
    if sc.empty:
        (root/"README.md").write_text("# No verified measurements\nSee coverage.csv.\n")
        return root
    # Independent consistency: identical tokenizer/BOS must yield identical targets.
    for _,g in sc.groupby("tokenizer_sha"):
        assert g.labels_sha.nunique()==g.target_sha.nunique()==1,"Target drift within pinned tokenizer"
    raw=pd.concat(frames,ignore_index=True)
    raw.to_parquet(root/"all_matrix_metrics.parquet",index=False,compression="zstd")
    meta=["index","model","nominal_M","tag","phase","step","ppl","ww_estimator"]
    avg=[]; comparisons=[]
    for (model,est),g in raw.groupby(["model","ww_estimator"]):
        for role in ["all"]+ROLES:
            sub=g[g.ww_scope.eq("native")] if role=="all" else g[g.ww_role.eq(role)]
            if sub.empty: continue
            eligible=sub[sub.status.eq("success")&pd.to_numeric(sub.alpha,errors="coerce").gt(1)]
            counts=eligible.groupby(["ww_block","ww_role"]).index.nunique()
            fixed=set(counts[counts.eq(sub["index"].nunique())].index)
            for keys,gg in sub.groupby(meta,sort=False):
                values=dict(zip(meta,keys),role=role)
                avg.append(dict(values,**means(gg),**{"fixed_"+k:v for k,v in means(gg,fixed).items()}))
    ag=pd.DataFrame(avg); ag.to_csv(root/"checkpoint_averages.csv",index=False)
    methods=["arithmetic","shifted_harmonic","k_shifted_harmonic",METHOD,"k_over_N_arithmetic","gram_effective_rank","fixed_"+METHOD]
    # Every trajectory is independent, with separate phase-specific correlations.
    for (model,est,role),g in ag.groupby(["model","ww_estimator","role"]):
        for phase in ["numbered"]+sorted(set(g.phase)-{"main","average"}):
            planned=[r for r in rows if r["model"]==model and r["phase"] not in ("main","average","other") and (phase=="numbered" or r["phase"]==phase)]
            planned.sort(key=lambda r:r["index"])
            unique=[r["index"] for r in planned if not r.get("alias_of")]
            subset=g[g["index"].isin(unique)]
            for window,ids in [("all",unique),("late",unique[-max(5,math.ceil(len(unique)*.2)):])]:
                z=subset[subset["index"].isin(ids)]
                for m in methods:
                    v,p,n=rho(z[m].to_numpy(float),z.ppl.to_numpy(float))
                    comparisons.append(dict(model=model,estimator=est,role=role,phase=phase,window=window,method=m,rho=v,p_value=p,n=n,planned=len(ids)))
    co=pd.DataFrame(comparisons); co.to_csv(root/"method_comparison.csv",index=False)
    co[(co.method==METHOD)&(co.phase=="numbered")].to_csv(root/"within_run.csv",index=False)
    # Separate numbered phases by ordinal index; main and average are endpoint markers.
    with PdfPages(root/"averages.pdf") as pdf:
        for model,group in ag.groupby("model"):
            planrows=[r for r in rows if r["model"]==model and not r.get("alias_of")]
            ordinal={r["index"]:i for i,r in enumerate(planrows)}
            fig,axs=plt.subplots(3,1,figsize=(13,12),sharex=True,layout="constrained")
            for est,c in zip(EST,["#666666","#1767a6"]):
                z=group[(group.ww_estimator==est)&(group.role=="all")].set_index("index").reindex(list(ordinal))
                x=list(ordinal.values())
                endpoints=np.array([r["phase"] in ("main","average","other") for r in planrows])
                if est=="Slope-MP":
                    axs[0].plot(x,z.ppl.mask(endpoints),"o-",ms=2,color="#333333")
                    axs[0].scatter(np.asarray(x)[endpoints],z.ppl[endpoints],marker="D",color="#333333")
                    axs[0].set_yscale("log")
                axs[1].plot(x,z[METHOD].mask(endpoints),"o-",ms=2,label=est,color=c)
                axs[1].scatter(np.asarray(x)[endpoints],z[METHOD][endpoints],marker="D",color=c)
                axs[1].plot(x,z.arithmetic.mask(endpoints),ls=":",color=c,alpha=.7)
                axs[2].plot(x,(z.fits/z.expected).mask(endpoints),label=est,color=c)
                axs[2].scatter(np.asarray(x)[endpoints],(z.fits/z.expected)[endpoints],marker="D",color=c)
            for ax,label in zip(axs,["WikiText-2 perplexity","Native matrix α","Successful fit fraction"]):
                ax.set_ylabel(label); ax.grid(alpha=.2)
            phase_starts=[i for i,r in enumerate(planrows) if i==0 or r["phase"]!=planrows[i-1]["phase"]]
            for i in phase_starts:
                for ax in axs: ax.axvline(i,ls="--",alpha=.25,color="black")
            axs[-1].set_xticks(phase_starts,[planrows[i]["phase"]+" "+str(planrows[i]["step"]) for i in phase_starts],rotation=20)
            axs[1].legend(); axs[2].legend(); axs[1].axhline(2,color="black",alpha=.3)
            fig.suptitle(model+" · full checkpoint trajectory (dotted = arithmetic)")
            writeplot(fig,plots/(model+"_overview.jpg"),pdf)
            fig,axs=plt.subplots(2,4,figsize=(16,9),layout="constrained")
            for ax,role in zip(axs.flat,["all"]+ROLES):
                z=group[(group.ww_estimator=="Slope-MP")&(group.role==role)].sort_values("index")
                ax.errorbar(z[METHOD],z.ppl,xerr=z.tail_bootstrap_se,fmt="o",ms=3,alpha=.65,color="#1767a6")
                ax.set_title(role); ax.set_xlabel("Slope-MP α (k/N shifted harmonic)")
                ax.set_ylabel("PPL"); ax.set_yscale("log"); ax.grid(alpha=.2)
            fig.suptitle(model+" · α vs PPL (horizontal bars: bootstrap SE across fitted matrices)")
            writeplot(fig,plots/(model+"_alpha_ppl.jpg"),pdf)
            fig,axs=plt.subplots(2,4,figsize=(16,9),layout="constrained")
            for ax,role in zip(axs.flat,["all"]+ROLES):
                z=co[(co.model==model)&(co.estimator=="Slope-MP")&(co.role==role)&(co.phase=="numbered")&(co.window=="late")]
                ax.barh(z.method,z.rho,color="#1767a6"); ax.set_xlim(-1,1); ax.axvline(0,color="black",lw=.8); ax.set_title(role)
            fig.suptitle(model+" · final 20% numbered checkpoints: Spearman α–PPL")
            writeplot(fig,plots/(model+"_methods.jpg"),pdf)
            fig,axs=plt.subplots(2,4,figsize=(16,9),layout="constrained")
            for ax,role in zip(axs.flat,ROLES):
                z=raw[(raw.model==model)&(raw.ww_estimator=="Slope-MP")&(raw.ww_role==role)].copy()
                z.loc[~z.status.eq("success"),"alpha"]=np.nan
                p=z.pivot(index="ww_block",columns="index",values="alpha").reindex(columns=list(ordinal))
                im=ax.imshow(p.to_numpy(float),aspect="auto",interpolation="nearest",vmin=1,vmax=6,cmap="viridis")
                ax.set_title(role); ax.set_xlabel("Checkpoint index"); ax.set_ylabel("Block")
            axs.flat[-1].axis("off"); fig.colorbar(im,ax=list(axs.flat),shrink=.65,label="Slope-MP α")
            fig.suptitle(model+" · per-block α (gaps blank; colors clipped at 1 and 6)")
            writeplot(fig,plots/(model+"_blocks.jpg"),pdf)
        fig,ax=plt.subplots(figsize=(14,7),layout="constrained")
        z=co[(co.estimator=="Slope-MP")&(co.phase=="numbered")&(co.window=="late")&(co.method==METHOD)]
        x=np.arange(len(ROLES)+1); width=.8/max(1,z.model.nunique())
        for j,(model,g) in enumerate(z.groupby("model")):
            ax.bar(x+(j-(z.model.nunique()-1)/2)*width,g.set_index("role").reindex(["all"]+ROLES).rho,width,label=model)
        ax.set_xticks(x,["all"]+ROLES); ax.set_ylim(-1,1); ax.axhline(0,color="black"); ax.set_ylabel("Spearman ρ"); ax.set_title(f"{family} · model-size comparison, late α vs PPL"); ax.legend()
        writeplot(fig,plots/"size_comparison.jpg",pdf)
    (root/"README.md").write_text(f"# {family} full ladder\n\nVerified unique checkpoints: {len(sc)}. Publisher and measurement gaps: {sum(cov.status.isin(['publisher_gap','missing_return','audit_failed']))}. Aliases: {sum(cov.status.eq('alias'))}.\n\nPinned WikiText-2 test (64 × 256 actual targets), explicit model BOS, WeightWatcher 0.9.5 shared spectrum MLE and Slope-MP. Native matrices counted once (tied vocabulary once); unpacked logical projections are used only in layer-role analyses. Shifted harmonic = 1 + sum(w)/sum(w/(alpha-1)), w=k/N or k. Fit gaps remain explicit. Late = final 20% of numbered plan, at least five saves; average and main endpoints excluded from late correlations. Correlations require five measured saves. Per-checkpoint bootstrap SE across fitted matrices is descriptive, not an independent-run uncertainty estimate. See coverage.csv, scores.csv, full matrices, checkpoint_averages.csv, and method_comparison.csv. The final averaged Apple release is not a numbered training save.\n")
    return root
def finish():
    obj=s.read_plan(); rev,existing=s.index()
    roots={}
    for family in ("ettin","openelm"):
        root=report_family(family,[r for r in obj["rows"] if r["family"]==family],rev,existing)
        (root/"SHA256SUMS").write_text(s.manifest(root))
        prefix=f"ww_standard/{family}_full/{s.RUN}/collection"
        existing_manifest=prefix+"/raw_return_hashes.json"
        if existing_manifest in existing:
            archived=s.get(existing_manifest,rev)
            if archived.read_text()==(root/"raw_return_hashes.json").read_text():
                # Exact same set of measurements: adopt the prior verified publication.
                for p in root.rglob("*"):
                    if p.is_file(): p.unlink()
                for remote in sorted(existing):
                    if remote.startswith(prefix+"/"):
                        rel=remote[len(prefix)+1:]
                        dest=root/rel; dest.parent.mkdir(exist_ok=True,parents=True)
                        shutil.copyfile(s.get(remote,rev),dest)
                assert (root/"SHA256SUMS").read_text()==s.manifest(root)
                hf_rev=rev
                (root.parent/"huggingface.json").write_text(s.dump(dict(dataset=s.DATASET,path=prefix,revision=hf_rev,raw_revision=rev,run=s.RUN,plan_revision=os.environ["PLAN_REV"],plan_sha256=os.environ["PLAN_HASH"])))
                (root/"all_matrix_metrics.parquet").unlink(missing_ok=True)
                (root/"SHA256SUMS").write_text(s.manifest(root))
                continue
            prefix+= "_repaired_"+os.environ["GITHUB_RUN_ID"]
        files={prefix+"/"+str(p.relative_to(root)):p for p in root.rglob("*") if p.is_file()}
        hf_rev=s.publish(files,f"{family} audited collection")
        (root.parent/"huggingface.json").write_text(s.dump(dict(dataset=s.DATASET,path=prefix,revision=hf_rev,raw_revision=rev,run=s.RUN,plan_revision=os.environ["PLAN_REV"],plan_sha256=os.environ["PLAN_HASH"])))
        # Avoid putting the large per-checkpoint matrix table in Git; preserve it on HF.
        # Git reports retain a separate checksum manifest of their own.
        (root/"all_matrix_metrics.parquet").unlink(missing_ok=True)
        (root/"SHA256SUMS").write_text(s.manifest(root))
if __name__=="__main__": finish()
