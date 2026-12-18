"""Re-estimate every cutoff on every draw, using the published shared null."""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"
import sys
import argparse
import csv
import hashlib
import json
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import prepare
prepare.verify()
sys.path.insert(0, str(prepare.BASE))
import numpy as np
import pandas as pd
import mle
from weightwatcher.WW_sharp_mp import fit_sharp_mp, selected_tail_ks, sharp_mp_erg, frobenius_erg
from weightwatcher.WW_silverstein import fit_silverstein, NoValidStarts
from weightwatcher.WW_powerlaw import pl_fit
from weightwatcher.constants import EVALS_THRESH
for mod in prepare.WW:
    assert Path(sys.modules['weightwatcher.'+mod].__file__).resolve()==(
        prepare.BASE/'weightwatcher'/(mod+'.py')).resolve()
assert mle._index is not None

PRIMARY = ("Thamm_MLE","Slope_MP","Silverstein")
MODERN = ("WWFit", *PRIMARY)
HISTORICAL = ("Thamm_MLE","Slope_MP")
GROUPS = dict(AdamW=130, SGDM=130, Muon=130, VGG=12, SETOL=75, Fashion=360, Wiki=47)
OBS_SHARDS = 16
SHARDS = 192
DRAWS = 360
WEIGHT = "13301de90abbefe97aafc47989fe060d699aea3b"
assert WEIGHT == prepare.REF
BOUND = ("init_source","init_raw","alpha_center","n_starts","n_valid_starts",
         "alpha_init","alpha_spread","cost","tail_count","tail_ks","excluded_modes",
         "rank_deficient","rank_collapse","fit_rank","alpha_at_bound")


def digest(x):
    return hashlib.sha256(x.astype("<f8").tobytes()).hexdigest()


def load():
    with (prepare.BASE/"plan.csv").open() as handle:
        rows = {r["id"]: r for r in csv.DictReader(handle)}
    with np.load(prepare.BASE/"spectra.npz",allow_pickle=False) as f:
        arrays = dict(f)
    assert Counter(r["group"] for r in rows.values()) == GROUPS
    assert set(rows)==set(arrays)
    for key,r in rows.items():
        for field in ("m","n","seed"):
            r[field] = int(r[field])
        for field in ("alpha","cutoff"):
            r[field] = float(r[field])
        x=arrays[key]
        assert x.shape==(r["m"],) and r["m"]<=r["n"]
        assert np.isfinite(x).all() and x[0]>=0 and np.all(np.diff(x)>=0)
        assert digest(x)==r["sha256"]
        payload = "wiki103_modern29m_full_seed42_"+key[1:] if r["group"]=="Wiki" else key
        seed = 1 if r["group"]=="VGG" else int(hashlib.sha256(payload.encode()).hexdigest()[:8],16)
        assert seed == r["seed"]
    return rows, arrays


def dks(F):
    i = np.arange(len(F))/len(F)
    return float(max(np.max(F-i),np.max(i+1/len(i)-F)))


def fit(x,shape,name,observed=False,sensitivity=False):
    rec = dict(method=name,status="ok",bound=False)
    try:
        if name=="Thamm_MLE":
            a,t,k,d=mle.fit(x)
            onset=t
            ids=list(range(k))
            rec["native_ks"]=d
        elif name=="WWFit":
            y=x[x>EVALS_THRESH]
            if len(y)<8:
                return dict(rec,status="too_few_resolved")
            f=pl_fit(data=y,pl_package="ww")
            a,t=f.alpha,f.xmin
            k=int(np.sum(x>=t))
            onset=t
            ids=list(range(k))
            rec["native_ks"]=f.D
        else:
            if name=="Slope_MP":
                z=fit_sharp_mp(x,shape,backend="cpu")
                edge=z["bulk_mean"]*(1+np.sqrt(z["q"]))**2
                onset=z["tail_onset"]
                t=max(onset,edge)
                k=int(len(x)-np.searchsorted(x,t))
                ids=z["posterior_indices"]
                rec.update(mp_edge=edge,tail_weight=z["tail_weight"])
            elif name=="Silverstein":
                z=fit_silverstein(x,shape,backend="cpu")
                assert z["init_source"]=="sharp_mp" and z["objective"]=="cdf"
                k=z["k"]
                t=z["empirical_cutoff"]
                onset=z["population_onset"]
                ids=list(range(k))
                rec.update({key:z.get(key) for key in BOUND})
                rec.update(population_fraction=z["population_fraction"],population_onset=onset,
                           cdf_rmse=z["cdf_rmse"],cdf_ks=z["cdf_ks"])
            else:
                raise KeyError(name)
            a=z["alpha"]
            rec["bound"]=z["alpha_at_bound"]
            if not z["converged"]:
                rec["status"]="nonconverged"
            elif k<10:
                rec["status"]="short_tail"
        rec.update(alpha=a,k_test=k,k_keep=len(ids),cutoff=t,onset=onset,tail_fraction=k/len(x))
        if a<=1 or not np.isfinite(a) or k<2 or not np.isfinite(t) or t<=0:
            return dict(rec,status="invalid_fit" if rec["status"]=="ok" else rec["status"])
        y=x[-k:]
        ks=selected_tail_ks(y,a)
        if not np.isfinite(ks):
            return dict(rec,status="invalid_ks")
        rec["ks"]=ks
        if name in ("Slope_MP","Silverstein"):
            F=-np.expm1(-(a-1)*np.log(y/t))
            rec["native_ks"]=dks(F)
            if sensitivity:
                rec["xmax_ks"]=dks(F/F[-1]) if F[-1]>0 else np.nan
        if observed:
            yy=np.log((np.arange(k)+0.5)/k)
            pred=(1-a)*np.log(y[::-1]/t)
            mse=np.mean((yy-pred)**2)
            rec.update(loglog_rmse=np.sqrt(mse), loglog_r2=1.-mse/np.var(yy),
                       energy_test=y.sum()/x.sum(),decades=np.log10(y[-1]/t),
                       energy_keep=x[::-1][ids].sum()/x.sum())
            if rec["status"]!="nonconverged":
                old=frobenius_erg(x,len(ids))
                new=sharp_mp_erg(x,a,onset,len(ids))
                rec.update(erg_rank_old=old["num_ERG_spikes_old"],erg_gap_old=old["ERG_gap_old"],
                           erg_rank_new=new["num_ERG_spikes"],erg_gap_new=new["ERG_gap"])
        return rec
    except NoValidStarts as exc:
        d=exc.diagnostics
        rec["bound"]=bool(d.get("alpha_at_bound",False))
        return dict(rec,status="bound" if d.get("alpha_at_bound") else "no_valid_start",
                   error=str(exc),**{k:v for k,v in d.items() if k in BOUND})
    except (ValueError,OverflowError,FloatingPointError,np.linalg.LinAlgError) as exc:
        return dict(rec,status="failed",error=type(exc).__name__+" "+str(exc)[:150])


def methods(r):
    return MODERN if r["group"]=="Wiki" else PRIMARY


def observe(job):
    r,x=job
    shape=(r["m"],r["n"])
    signals={name:fit(x,shape,name,True) for name in methods(r)}
    assert signals["Thamm_MLE"]["status"]=="ok", r["id"]
    sl,ss=signals["Slope_MP"],signals["Silverstein"]
    if ss.get("init_raw") is not None:
        # Silverstein runs its initializer on the numerically resolved subspace.
        y=x[x>x[-1]*1.e-12]
        check=sl if len(x)==len(y) else fit_sharp_mp(y,(len(y),shape[1]),backend="cpu")
        assert np.isclose(check["alpha"],ss["init_raw"],rtol=1e-8),r["id"]
    print("observed",r["id"],sl.get("alpha"),ss.get("alpha"),ss["status"],flush=True)
    return [dict(rec,id=r["id"],group=r["group"],seed=r["seed"],m=r["m"],n=r["n"],
                 input_sha256=r["sha256"],revision=prepare.REF) for rec in signals.values()]


def draw(rng,x,t,a):
    bulk=x[x<t]
    nb=int(np.sum(rng.rand(len(x))<len(bulk)/len(x)))
    u=rng.rand(len(x)-nb)
    tail=t*np.maximum(u,1e-300)**(1/(1-a))
    return np.sort(np.r_[rng.choice(bulk,size=nb),tail])


def block(task):
    ident,shape,items,active,sens=task
    output=[]
    for seed,j,x in items:
        stamp=digest(x)
        for name in active:
            z=fit(x,shape,name,sensitivity=sens)
            output.append(dict(z,id=ident,seed=seed,rep=j,sample_sha256=stamp))
    return output


def csvwrite(path,items):
    path.parent.mkdir(exist_ok=True,parents=True)
    df=pd.DataFrame(items)
    temp=path.with_suffix(".tmp")
    df.to_csv(temp,index=False,compression="gzip" if path.suffix==".gz" else None)
    temp.replace(path)


def csvread(path):
    return pd.read_csv(path,float_precision="round_trip",low_memory=False)


def batches(r,x,obs,begin,stop,sensitivity=False):
    active=[v["method"] for v in obs if v["status"]=="ok"]
    base=next(v for v in obs if v["method"]=="Thamm_MLE")
    assert "Thamm_MLE" in active
    if not sensitivity:
        np.testing.assert_allclose([base["alpha"],base["cutoff"]],[r["alpha"],r["cutoff"]],rtol=1e-10)
    shape=(len(x),r["n"])
    seeds=range(1,8) if sensitivity else [r["seed"]]
    items=[]
    for seed in seeds:
        rng=np.random.RandomState(seed)
        for j in range(stop):
            y=draw(rng,x,base["cutoff"],base["alpha"])
            if j<begin:
                continue
            items.append((seed,j,y))
            if len(items)==10:
                yield r["id"],shape,items,active,sensitivity
                items=[]
    if items:
        yield r["id"],shape,items,active,sensitivity


def run_blocks(pool,tasks,path):
    pending=[pool.submit(block,t) for t in tasks]
    results=[]
    for j,future in enumerate(as_completed(pending),1):
        results.extend(future.result())
        if j%12==0:
            print(path,j,"/",len(pending),"batches complete",flush=True)
    df=pd.DataFrame(results).sort_values(["id","seed","rep","method"])
    csvwrite(path,df)


def summary(obs,refits,metric="ks",count=DRAWS):
    out=[]
    assert not refits.duplicated(["id","method","rep","seed"]).any()
    z=refits.groupby(["id","seed","rep"])["sample_sha256"].nunique()
    assert len(z)==count*obs.id.nunique() and z.eq(1).all()
    assert set(refits.id)==set(obs.id)
    if count==DRAWS:
        assert refits.rep.between(0,DRAWS-1).all()
        assert refits.seed.eq(refits.id.map(obs.groupby("id").seed.first())).all()
    elif count==DRAWS*7:
        assert refits.rep.between(0,DRAWS-1).all() and refits.seed.between(1,7).all()
    lookup=refits.groupby(["id","method"])
    targets={(v.id,v.method) for v in obs.itertuples() if v.status=="ok"}
    assert targets==set(lookup.groups)
    for o in obs.to_dict("records"):
        key=o["id"],o["method"]
        if key not in targets:
            out.append(dict(o,requested=0,decision="unavailable"))
            continue
        sims=lookup.get_group(key)
        assert len(sims)==count
        field=metric if metric!="xmax_ks" or o["method"]=="Slope_MP" else "native_ks"
        good=sims[(sims.status=="ok") & sims[field].notna()]
        failed=count-len(good)
        h=int((good[field]>=o[field]).sum())
        lo,hi=(h+1)/(count+1),(h+1+failed)/(count+1)
        decision="pass" if lo>=.05 else ("fail" if hi<.05 else "unresolved")
        out.append(dict(o,statistic=field,requested=count,valid=len(good),failed=failed,exceed=h,
                        p_lower=lo,p_upper=hi,p_value=lo if not failed else None,decision=decision,
                        alpha_sd=good.alpha.std(),refit_median_ks=good[field].median(),
                        failure_types=json.dumps(dict(Counter(sims.status[sims.status!="ok"])))))
    return pd.DataFrame(out)

def pool_observed(paths,rows,out):
    data=pd.concat([csvread(p) for p in paths],ignore_index=True)
    assert set(data.id)==set(rows) and not data.duplicated(["id","method"]).any()
    for i,d in data.groupby("id"):
        assert set(d.method)==set(methods(rows[i])) and d.input_sha256.eq(rows[i]["sha256"]).all()
    assert data.revision.eq(prepare.REF).all()
    for g,d in data.groupby("group"):
        print(g,d.groupby(["method","status"]).size().to_dict(),flush=True)
    assert set(data[data.status=="ok"].method)==set(MODERN)
    assert (data[(data.method=="Silverstein")&(data.status=="ok")].init_source=="sharp_mp").all()
    csvwrite(out/"observed.csv",data)
    return data


def partitions(rows):
    # Rotate among groups so that large layers are spread over many runners.
    ordered=sorted(rows,key=lambda i:(-rows[i]["m"],i))
    return [ordered[j::SHARDS] for j in range(SHARDS)]


def summary_tables(data,out):
    print("Matched comparisons require usable tests on the same spectrum.")
    data["matched"]=data.groupby("id").status.transform(lambda x:(x=="ok").all())
    csvwrite(out/"summary.csv",data)
    nonwiki=data[data.group!="Wiki"]
    matched=nonwiki[nonwiki.matched]
    wiki=data[(data.group=="Wiki")&data.matched]
    tables=[]
    for group,d in [("All 837",matched),*matched.groupby("group"),("Modern",wiki)]:
        for method,f in d.groupby("method"):
            tables.append(dict(group=group,method=method,n=len(f),ks=f.ks.median(),alpha=f.alpha.median(),
                   rmse=f.loglog_rmse.median(),k_test=f.k_test.median(),passes=(f.decision=="pass").sum(),
                   fails=(f.decision=="fail").sum(),open=(f.decision=="unresolved").sum(),
                   failures=f.failed.sum()))
    df=pd.DataFrame(tables)
    csvwrite(out/"matched.csv",df)
    print(df.to_string(index=False))
    coverage=data.groupby(["group","method","status"]).size().reset_index(name="N")
    csvwrite(out/"coverage.csv",coverage)
    print("Coverage",coverage.to_string(index=False))
    csvwrite(out/"vgg.csv",data[data.group=="VGG"])
    csvwrite(out/"modern.csv",data[data.group=="Wiki"])
    for name in ["vgg","modern"]:
        part=csvread(out/(name+".csv"))
        if name=="modern":
            part=part[part.id.str.endswith(("_L5_K","_L5_Q"))]
        print(part[["id","method","status","alpha","ks","p_lower","p_upper","decision"]].to_string(index=False))
    if "GITHUB_STEP_SUMMARY" in os.environ:
        with open(os.environ["GITHUB_STEP_SUMMARY"],"a") as fp:
            print("## 0.9.3 paired bootstrap\n\nUnit of analysis is one matrix/checkpoint.\n\n```\n"+
                  df.to_string(index=False)+"\n```",file=fp)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["smoke","observe","pool","draw","collect","sensitivity","sensitivity-pool"])
    p.add_argument("--index",type=int,default=0)
    p.add_argument("--wave",type=int,choices=[0,1,2],default=0)
    p.add_argument("--input",type=Path,default=Path("inputs"))
    p.add_argument("--out",type=Path,default=Path("results"))
    p.add_argument("--workers",type=int,default=4)
    a=p.parse_args()
    rows,z=load()
    keys=sorted(rows)
    index=a.index
    out=a.out
    out.mkdir(exist_ok=True,parents=True)
    start=time.monotonic()
    print("884 input hashes and seeds verified",prepare.REF,flush=True)
    if a.mode=="pool":
        data=pool_observed(sorted(a.input.rglob("observed-*.csv")),rows,out)
        print(data[data.status=="ok"].groupby(["group","method"]).alpha.agg(["size","median"]))
        return
    if a.mode=="collect":
        obs=csvread(a.input/"observed.csv")
        assert len(obs)==3*837+4*47 and obs.revision.eq(prepare.REF).all()
        all_rows=[]
        for i,ids in enumerate(partitions(rows)):
            f=obs[obs.id.isin(ids)]
            paths=sorted(a.input.rglob(f"draws-{i:03d}-*.csv.gz"))
            assert len(paths)==3,(i,len(paths))
            sims=pd.concat([csvread(path) for path in paths],ignore_index=True)
            all_rows.append(summary(f,sims))
            if i%12==0:
                print(i,"validated",flush=True)
        summary_tables(pd.concat(all_rows,ignore_index=True),out)
        return
    if a.mode=="sensitivity-pool":
        paths=sorted(a.input.rglob("sensitivity-*.csv"))
        assert len(paths)==24
        d=pd.concat([csvread(path) for path in paths],ignore_index=True)
        assert len(d)==72 and d.id.nunique()==24
        csvwrite(out/"vgg_sensitivity.csv",d)
        print(d[["id","method","statistic","requested","valid","exceed","p_lower","p_upper","decision"]].to_string(index=False))
        return
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        if a.mode in ("observe","smoke"):
            if a.mode=="smoke":
                keys=["vgg11_fc1","s43452_L5_K","adamw_1340_19500_02","setol_lr1_seed0_fc3"]
                for i,r in rows.items():
                    alpha,t,_,_=mle.fit(z[i])
                    np.testing.assert_allclose([alpha,t],[r["alpha"],r["cutoff"]],rtol=1e-10)
                print("All fresh MLE null estimates match the archived parameters.",flush=True)
            else:
                keys=keys[index::OBS_SHARDS]
            recs=[]
            for result in pool.map(observe,[(rows[i],z[i]) for i in keys]):
                recs.extend(result)
                csvwrite(out/f"observed-{index:03d}.csv",recs)
            if a.mode=="smoke":
                obs=pd.DataFrame(recs)
                assert (obs.query("status=='ok' and method=='Silverstein'").shape[0]>=2)
                tasks=[]
                for i in keys:
                    tasks.extend(batches(rows[i],z[i],obs[obs.id==i].to_dict("records"),0,1))
                run_blocks(pool,tasks,out/"smoke.csv.gz")
                test=summary(obs,csvread(out/"smoke.csv.gz"),count=1)
                assert test.loc[test.method=="Silverstein","valid"].sum()>=1
                print(test[["id","method","status","valid"]].to_string(index=False))
        elif a.mode=="draw":
            keys=partitions(rows)[index]
            obs=csvread(a.input/"observed.csv")
            assert obs.revision.eq(prepare.REF).all()
            tasks=[]
            for i in keys:
                o=obs[obs.id==i]
                assert set(o.method)==set(methods(rows[i])) and o.input_sha256.eq(rows[i]["sha256"]).all()
                tasks.extend(batches(rows[i],z[i],o.to_dict("records"),a.wave*120,(a.wave+1)*120))
            target=out/f"draws-{index:03d}-{a.wave}.csv.gz"
            run_blocks(pool,tasks,target)
            sims=csvread(target)
            assert sims.groupby("id").rep.nunique().eq(120).all()
            print("Checkpoint",target, sims.groupby(["method","status"]).size().to_dict())
            if a.wave==2:
                sims=pd.concat([csvread(out/f"draws-{index:03d}-{k}.csv.gz") for k in range(3)],ignore_index=True)
                d=summary(obs[obs.id.isin(keys)],sims)
                csvwrite(out/f"summary-{index:03d}.csv",d)
                print(d[["id","method","status","valid","exceed","decision"]].to_string(index=False))
        elif a.mode=="sensitivity":
            i=sorted(k for k in keys if rows[k]["group"]=="VGG")[index//2]
            trimmed=bool(index%2)
            x=z[i][:-1] if trimmed else z[i]
            r=dict(rows[i],id=i+("_trimmed" if trimmed else "_full"))
            obs=[dict(fit(x,(len(x),r["n"]),name,True,True),id=r["id"],seed=1) for name in HISTORICAL]
            assert all(v["status"]=="ok" for v in obs)
            target=out/f"vgg-seeds-{index:02d}.csv.gz"
            run_blocks(pool,batches(r,x,obs,0,360,True),target)
            df=pd.DataFrame(obs)
            sims=csvread(target)
            native=summary(df,sims,"native_ks",2520)
            endpoint=summary(df,sims,"xmax_ks",2520)
            full=pd.concat([native,endpoint[endpoint.method=="Slope_MP"]],ignore_index=True)
            csvwrite(out/f"sensitivity-{index:02d}.csv",full)
            print(full[["id","method","statistic","valid","exceed","decision"]].to_string(index=False))
    print("Elapsed seconds",round(time.monotonic()-start,1),flush=True)


if __name__=="__main__":
    main()

