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
ROLES=["Q","K","V","O","up","down","value_embedding","value_gate","token_embedding","lm_head","smear_gate"]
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
    rank_ok=usable & rank.gt(0) & np.isfinite(rank)
    rank_weighted=(rank[rank_ok]*a[rank_ok]).sum()/rank[rank_ok].sum() if rank_ok.any() else np.nan
    return dict(gram_rank_weighted=rank_weighted,expected=len(g),fits=int(usable.sum()),tail_fits=int(valid.sum()),gram_rank_count=int(rank.notna().sum()),arithmetic=a0.mean(),shifted_harmonic=1+len(a0)/(1/(a0-1)).sum() if len(a0) else np.nan,k_shifted_harmonic=h(kk),k_over_N_shifted_harmonic=h(w),k_over_N_arithmetic=ar(w),gram_effective_rank=rank.mean(),mean_erg=pd.to_numeric(g.get("ERG_gap",pd.Series(np.nan,index=g.index)),errors="coerce").mean(),mean_traps=pd.to_numeric(g.get("num_traps",pd.Series(np.nan,index=g.index)),errors="coerce").mean(),alpha_sd=a0.std(),alpha_sem=a0.sem(),tail_bootstrap_se=se)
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
    for (model,est,phase),g in raw.groupby(["model","ww_estimator","phase"]):
        for role in ["all"]+ROLES:
            sub=g[g.ww_scope.eq("native")] if role=="all" else g[g.ww_role.eq(role)]
            if sub.empty: continue
            eligible=sub[sub.status.eq("success")&pd.to_numeric(sub.alpha,errors="coerce").gt(1)]
            counts=eligible.groupby(["ww_block","ww_role"])["index"].nunique()
            fixed=set(counts[counts.eq(sub["index"].nunique())].index)
            for keys,gg in sub.groupby(meta,sort=False):
                values=dict(zip(meta,keys),role=role)
                avg.append(dict(values,**means(gg),**{"fixed_"+k:v for k,v in means(gg,fixed).items()}))
    ag=pd.DataFrame(avg); ag.to_csv(root/"checkpoint_averages.csv",index=False)
    methods=["arithmetic","shifted_harmonic","k_shifted_harmonic",METHOD,"k_over_N_arithmetic","gram_rank_weighted","fixed_"+METHOD]
    # Every trajectory is independent, with separate phase-specific correlations.
    for (model,est,role),g in ag.groupby(["model","ww_estimator","role"]):
        for phase in ("preanneal","annealed"):
            planned=[r for r in rows if r["model"]==model and r["phase"]==phase]
            planned.sort(key=lambda r:r["step"])
            unique=[r["index"] for r in planned if not r.get("alias_of")]
            subset=g[g["index"].isin(unique)]
            for window,ids in [("all",unique),("late",unique[-max(5,math.ceil(len(unique)*.2)):])]:
                z=subset[subset["index"].isin(ids)]
                for m in methods:
                    v,p,n=rho(z[m].to_numpy(float),z.ppl.to_numpy(float))
                    comparisons.append(dict(model=model,nominal_M=int(g.nominal_M.iloc[0]),estimator=est,role=role,phase=phase,window=window,method=m,rho=v,p_value=p,n=n,planned=len(ids)))
    co=pd.DataFrame(comparisons); co.to_csv(root/"method_comparison.csv",index=False)
    co[co.method==METHOD].to_csv(root/"within_run.csv",index=False)
    # Each seed is independent; no lines join the annealed and preannealed series.
    colors={"preanneal":"#2c6bb0","annealed":"#d76c26"}
    roles=["all"]+ROLES
    with PdfPages(root/"averages.pdf") as pdf:
        for model,group in ag.groupby("model"):
            fig,axs=plt.subplots(3,2,figsize=(14,12),layout="constrained",sharex="col")
            for j,phase in enumerate(colors):
                planrows=[r for r in rows if r["model"]==model and r["phase"]==phase and not r.get("alias_of")]
                steps=[r["step"] for r in planrows]
                for est,c in zip(EST,["#777777",colors[phase]]):
                    z=group[(group.phase==phase)&(group.ww_estimator==est)&(group.role=="all")].set_index("step").reindex(steps)
                    if est=="Slope-MP":
                        axs[0,j].plot(steps,z.ppl,"o-",ms=3,color=c)
                        axs[0,j].set_yscale("log")
                    axs[1,j].errorbar(steps,z[METHOD],yerr=z.tail_bootstrap_se,fmt="o-",ms=3,color=c,label=est)
                    axs[1,j].plot(steps,z.arithmetic,ls=":",color=c,alpha=.7)
                    axs[2,j].plot(steps,z.fits/z.expected,label=est,color=c)
                axs[0,j].set_title(phase)
                axs[2,j].set_xlabel("Nominal tokens per scaling parameter")
                axs[1,j].axhline(2,color="black",alpha=.3)
                for i,label in enumerate(["WikiText-2 perplexity","Native matrix α","Successful fit fraction"]):
                    axs[i,j].set_ylabel(label); axs[i,j].grid(alpha=.2)
                axs[1,j].legend()
            fig.suptitle(model+" · anneal forks and main-run saves (dotted = arithmetic)")
            writeplot(fig,plots/(model+"_overview.jpg"),pdf)
            fig,axs=plt.subplots(3,4,figsize=(18,12),layout="constrained")
            for ax,role in zip(axs.flat,roles):
                for phase,c in colors.items():
                    z=group[(group.ww_estimator=="Slope-MP")&(group.role==role)&(group.phase==phase)].sort_values("step")
                    ax.errorbar(z[METHOD],z.ppl,xerr=z.tail_bootstrap_se,fmt="o",ms=4,alpha=.75,color=c,label=phase)
                ax.set_title(role); ax.set_xlabel("Slope-MP α (k/N shifted harmonic)")
                ax.set_ylabel("PPL"); ax.set_yscale("log"); ax.grid(alpha=.2)
            axs.flat[0].legend()
            fig.suptitle(model+" · α vs PPL (horizontal bars: matrix bootstrap SE)")
            writeplot(fig,plots/(model+"_alpha_ppl.jpg"),pdf)
            fig,axs=plt.subplots(3,4,figsize=(20,13),layout="constrained")
            for ax,role in zip(axs.flat,roles):
                for i,(phase,c) in enumerate(colors.items()):
                    z=co[(co.model==model)&(co.estimator=="Slope-MP")&(co.role==role)&(co.phase==phase)&(co.window=="late")].set_index("method").reindex(methods)
                    ax.barh(np.arange(len(methods))+(i-.5)*.36,z.rho,height=.36,color=c,label=phase)
                ax.set_yticks(np.arange(len(methods)),methods,fontsize=8)
                ax.set_xlim(-1,1); ax.axvline(0,color="black",lw=.8); ax.set_title(role)
            axs.flat[0].legend()
            fig.suptitle(model+" · phase-specific final 20% (at least five planned saves): Spearman α–PPL")
            writeplot(fig,plots/(model+"_methods.jpg"),pdf)
            fig,axs=plt.subplots(2,4,figsize=(16,9),layout="constrained")
            for ax,role in zip(axs.flat,ROLES[:8]):
                z=raw[(raw.model==model)&(raw.ww_estimator=="Slope-MP")&(raw.ww_role==role)].copy()
                z.loc[~z.status.eq("success"),"alpha"]=np.nan
                ordered=[r["index"] for r in rows if r["model"]==model and r["phase"] in colors and not r.get("alias_of")]
                p=z.pivot(index="ww_block",columns="index",values="alpha").reindex(columns=ordered)
                if p.empty: ax.set_title(role+" (no fits)"); continue
                im=ax.imshow(p.to_numpy(float),aspect="auto",interpolation="nearest",vmin=1,vmax=6,cmap="viridis")
                ax.set_title(role); ax.set_xlabel("Checkpoint ordinal"); ax.set_ylabel("Block")
                split=sum(r["model"]==model and r["phase"]=="preanneal" and not r.get("alias_of") for r in rows)
                ax.axvline(split-.5,color="white",lw=2)
            fig.suptitle(model+" · per-block α (left: preanneal; right: annealed; gaps blank)")
            if 'im' in locals(): fig.colorbar(im,ax=list(axs.flat),shrink=.65,label="Slope-MP α")
            writeplot(fig,plots/(model+"_blocks.jpg"),pdf)
        # Aggregate correlations only AFTER evaluating each seed separately.
        summary=[]
        fig,axs=plt.subplots(2,1,figsize=(18,11),layout="constrained")
        for ax,(phase,_) in zip(axs,colors.items()):
            z=co[(co.estimator=="Slope-MP")&(co.phase==phase)&(co.window=="late")&(co.method==METHOD)]
            x=np.arange(len(roles)); palette=["#3366a8","#e6802e","#268c68"]
            for j,nominal in enumerate((286,537,897)):
                vals=[]; lo=[]; hi=[]
                for role in roles:
                    v=z[(z.nominal_M==nominal)&(z.role==role)].rho.dropna().to_numpy()
                    mean=v.mean() if len(v) else np.nan
                    rng=np.random.default_rng(419)
                    ci=np.quantile(rng.choice(v,(3000,len(v)),replace=True).mean(axis=1),[.025,.975]) if len(v)>1 else [np.nan,np.nan]
                    vals.append(mean); lo.append(max(0,mean-ci[0]) if np.isfinite(ci[0]) else 0); hi.append(max(0,ci[1]-mean) if np.isfinite(ci[1]) else 0)
                    summary.append(dict(phase=phase,nominal_M=nominal,role=role,seed_count=len(v),rho=mean,ci_low=ci[0],ci_high=ci[1]))
                ax.bar(x+(j-1)*.25,vals,.25,yerr=np.array([lo,hi]),capsize=3,label=f"{nominal}M",color=palette[j])
            ax.set_xticks(x,roles,rotation=25,ha="right"); ax.set_ylim(-1.1,1.1); ax.axhline(0,color="black")
            ax.set_ylabel("Mean per-seed Spearman ρ"); ax.set_title(phase+" · late Slope-MP α vs PPL"); ax.legend()
        pd.DataFrame(summary).to_csv(root/"size_comparison.csv",index=False)
        writeplot(fig,plots/"size_comparison.jpg",pdf)
    (root/"README.md").write_text(f"# Optimized Minder Nanochat full ladder\n\nVerified unique checkpoints: {len(sc)}. Publisher and measurement gaps: {sum(cov.status.isin(['publisher_gap','missing_return','audit_failed']))}. Aliases: {sum(cov.status.eq('alias'))}.\n\n24 independent trajectories, 3 sizes, 8 seeds each. Annealed forks and preannealed main-run saves are analyzed independently; TPP marks are nominal and not actual optimizer steps. WikiText-2 test (64 × 256 actual targets), explicit model BOS, WeightWatcher 0.9.5 shared spectrum MLE and Slope-MP. All native matrices counted once, including distinct value embeddings and gates, both token matrices and smear gate; scalar parameters are not matrices. Shifted harmonic = 1 + sum(w)/sum(w/(alpha-1)), w=k/N or k. Fit gaps remain explicit. Late = final 20% of each planned numbered series, at least five saves; main aliases and initialization excluded. Correlations require five measured saves. Per-checkpoint bootstrap SE across fitted matrices; size-comparison intervals resample independent seeds. See coverage.csv, scores.csv, full matrices, checkpoint_averages.csv, method_comparison.csv, size_comparison.csv.\n")
    return root
def finish():
    obj=s.read_plan(); rev,existing=s.index()
    roots={}
    for family in ("minder_optimized",):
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
