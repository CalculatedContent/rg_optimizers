"""Reduce reruns from the artifacts directory without reading any historical results."""
import json
import sys
from pathlib import Path
import pandas as pd
import numpy as np

KEY = ["cohort","checkpoint","layer"]
WW = '13301de90abbefe97aafc47989fe060d699aea3b'
METHODS = ["MLE_KS10","Slope_MP","Silverstein"]
GAPS = ["erg_new_gap", "erg_old_gap", "erg_old_energy_gap", "erg_new_energy_gap"]


def save(frame, name):
    frame.to_csv(out/(name+".csv"),index=False)
    if len(frame)<32:
        print(name,frame.to_string(index=False),flush=True)


def read(kind, table):
    paths = sorted(root.glob("real093-*/"+kind+"/"+table+".jsonl"))
    assert paths, (kind, table)
    return pd.DataFrame(json.loads(s) for p in paths for s in p.read_text().splitlines() if s)


def paired(frame, columns, methods=METHODS):
    f = frame.loc[frame.method.isin(methods)]
    w=f.pivot(index=KEY,columns="method",values=columns).replace([np.inf,-np.inf],np.nan)
    idx = w.dropna().index
    return f.merge(idx.to_frame(index=False),on=KEY,validate="m:1")


def family(s):
    for label,start in [('VGG','vgg'),('MNIST','setol-'),('Muon','shakespeare_muon_'),
                        ('AdamW','shakespeare_adamw'),('SGDM','shakespeare_sgdm')]:
        if s.startswith(start):
            return label
    return s


def grouped(f):
    yield "all",f
    yield from f.groupby('family')


def summarize(f,i):
    assert len(f.loc[f.method.isin(METHODS)]) == 964*3
    assert not f.duplicated(KEY+['method']).any()
    f["family"]=f.cohort.map(family)
    save(f,"fits")
    save(f.groupby(["family","method","status"]).size().reset_index(name="n"),"coverage")
    ok=f[f.status.eq("ok")]
    all3=paired(ok,["k"])
    assert len(all3)>0
    stage=all3.pivot(index=KEY,columns="method",values=["alpha","init_raw","k"])
    assert np.allclose(stage["alpha"]["Slope_MP"],stage["init_raw"]["Silverstein"],atol=1e-10,rtol=1e-8)
    save(ok.loc[ok.family.eq("VGG"),KEY+["method","k","alpha","complement_mp_ks","residual_mp_ks_common"]],"vgg")
    q=paired(ok[ok.family.eq("MNIST")],["alpha"],["WW_original","Slope_MP","Silverstein"])
    save(q.groupby(["cohort","method"]).alpha.agg(["count","median"]).reset_index(),"learning_rates")
    keys=all3[all3.family.isin(["SGDM","AdamW"]) & all3.layer.str.endswith((".K",".Q"))].copy()
    keys["kind"]=keys.layer.str[-1]
    save(keys.groupby(["family","kind","method"]).alpha.agg(["count","median","mean"]).reset_index(),"step20000")
    q=paired(ok,["k"]+GAPS)
    save(q[KEY+["method","k","alpha","erg_old_rank","erg_new_rank","new_selected_trace_log_per_mode",
                "empirical_gauge_rank"]+GAPS],"erg_matched")
    rows=[]
    for name,g in grouped(q):
        for method,a in g.groupby("method"):
            old,new=a.erg_old_gap.abs(),a.erg_new_gap.abs()
            rows.append(dict(group=name,method=method,n=len(a),median_k=a.k.median(),
                old_abs=old.median(),new_abs=new.median(),signed_old=a.erg_old_gap.mean(),
                signed_new=a.erg_new_gap.mean(),improved=int((new<old).sum())))
    save(pd.DataFrame(rows),"erg_summary")
    selection = read("diagnostics","selection")
    selection = selection.loc[selection.group.eq("retained")]
    selected = selection.merge(all3[KEY+["method","family"]], on=KEY+["method"],validate="m:1")
    save(selected.groupby(["method","side"])[["n_vectors","entropy_high_count","entropy_low_count",
        "localized_any_count"]].sum().reset_index(),"entropy")
    pairs=read("diagnostics","pairs")
    pairs=pairs[(pairs.a=="Slope_MP") & (pairs.b=="Silverstein") & (pairs.group=="b_only")]
    pairs=pairs.merge(all3.loc[all3.method=="Silverstein",KEY],on=KEY,validate="m:1")
    save(pairs.groupby("side")[["n_vectors","localized_any_count"]].sum().reset_index(),"extras")
    i["test_loss"]=i["test"].map(lambda d:d["nll"])
    i["test_ppl"]=i["test"].map(lambda d:d.get("ppl"))
    i["test_acc"]=i["test"].map(lambda d:d["accuracy"])
    i["family"]=i.cohort.map(family)
    v=paired(i,["rank","test_loss","validation_pass"],METHODS+["full"])
    save(v[KEY+["role","seed","family","method","rank","validation_pass","test_loss","test_ppl",
        "test_acc","test_ppl_delta"]],"paired_interventions")
    rows=[]
    for name,g in grouped(v):
        for method,z in g.groupby("method"):
            rows.append(dict(group=name,method=method,n=len(z),mean_rank=z["rank"].mean(),
                       passes=z.validation_pass.sum(),test_acc=z.test_acc.mean(),
                       mean_test_ppl=z.test_ppl.mean(),mean_test_loss=z.test_loss.mean()))
    save(pd.DataFrame(rows),"functional")
    late=v[v.role.isin(["fixed_endpoint","latest_saved"]) & v.family.isin(["SGDM","AdamW","Muon"])]
    save(late.groupby(["family","method"]).agg(n=("rank","count"),modes=("rank","mean"),ppl=("test_ppl","mean")).reset_index(),"late_ppl")
    w=q[KEY+["method","erg_new_gap"]].merge(v[KEY+["method","test_loss"]],on=KEY+["method"],validate="1:1")
    d=w.pivot(index=KEY,columns="method",values=["erg_new_gap","test_loss"]).dropna()
    better=d.erg_new_gap.Slope_MP.abs()<d.erg_new_gap.Silverstein.abs()
    worse=d.test_loss.Slope_MP>d.test_loss.Silverstein
    a=i.loc[i.method.str.startswith("matched_entropy_low_")]
    wt=a.pivot(index=KEY,columns="method",values=["rank","test_loss"]).dropna()
    assert wt["rank"].nunique(axis=1).eq(1).all()
    dif=wt.test_loss.matched_entropy_low_anomalous-wt.test_loss.matched_entropy_low_ordinary
    save(pd.DataFrame([dict(fit_match=len(all3)//3,erg_match=len(q)//3,validation_match=len(v)//4,
        paired_erg_loss=len(d),slope_gap_closer=better.sum(),slope_closer_but_loss_higher=(better&worse).sum(),
        entropy_pairs=len(wt),low_entropy_wins=(dif<0).sum(),ordinary_wins=(dif>0).sum())]),"intervention_checks")


def rank():
    t=read("sweep","erg_calibration")
    assert len(t)==60
    t["family"]=t.cohort.map(family)
    t["ratio"]=t.apply(lambda r:np.exp(np.mean(np.log(r.lambda_desc[:int(r.stable)])))/
                       np.mean(r.lambda_desc) if r.stable else np.nan,axis=1)
    mult=t[t.seed.isin([0,1])].groupby("layer").ratio.median()
    save(mult.reset_index(),"calibration")
    sw=read("sweep","rank_sweep")
    save(sw,"sweeps")
    sel=sw[sw.cohort.str.startswith("setol")]
    assert len(sel)==30*(301+101)
    f=read("sweep","fits")
    save(f,"sweep_fits")
    held=t[t.seed.isin([2,3,4])]
    rows=[]
    for _,r in held.iterrows():
        g=sel[(sel.cohort==r.cohort)&(sel.checkpoint==r.checkpoint)&(sel.layer==r.layer)].set_index("rank")
        assert max(g.loc[~g.passes].index, default=-1)+1 == r.stable
        y=np.asarray(r.lambda_desc)
        def crossing(c):
            q=np.cumsum(np.log(y/(y.mean()*c)))
            q[np.abs(q)<1e-9]=0
            hits=np.flatnonzero((q[:-1]>=0)&(q[1:]<0))
            return int(hits[0]+2) if len(hits) else None
        z=f[(f.cohort==r.cohort)&(f.checkpoint==r.checkpoint)&(f.layer==r.layer)&f.status.eq("ok")]
        choices={"old_calibrated":crossing(mult[r.layer]),"arithmetic":int(z.erg_old_rank.dropna().iloc[0])}
        for a in z.itertuples():
            if a.method in METHODS:
                choices[a.method]=a.erg_new_rank
                if a.method=="Silverstein":
                    choices["Silverstein_empirical"]=a.empirical_gauge_rank
        for method,k in choices.items():
            if pd.notna(k):
                rows.append(dict(cohort=r.cohort,seed=r.seed,layer=r.layer,method=method,rank=k,
                    stable=r.stable,passes=bool(g.loc[k,"passes"]),absolute_error=abs(k-r.stable)))
    h=pd.DataFrame(rows)
    save(h,"heldout")
    save(h.groupby("method").agg(n=("rank","count"),passes=("passes","sum"),
         rank_median=("rank","median"),mae=("absolute_error","mean")).reset_index(),"heldout_summary")


def motion():
    files=sorted(root.glob("trajectory093-*/trajectory/layers.csv"))
    assert len(files)==5
    d=pd.concat([pd.read_csv(p) for p in files],ignore_index=True)
    assert len(d)==289*90 and not d.duplicated(["arm","step","method","kind","depth"]).any()
    d=d[d.kind.isin(["K","Q"])]
    save(d,"muon_queries_keys")
    z=pd.concat([pd.read_csv(p.with_name("trajectories.csv")) for p in files],ignore_index=True)
    z=z[z.kind.isin(["K","Q"])]
    save(z,"muon_arms")
    common=z.groupby(["step","kind","method"]).agg(n_arms=("arm","size"),available=("alpha_confidence","count"),
          modes=("n","sum"),mean_alpha=("alpha_confidence","mean"),strict=("alpha_sensitivity","mean")).reset_index()
    save(common[common.n_arms.eq(5)],"muon_common_steps")


if __name__=="__main__":
    root,out=map(Path,sys.argv[1:])
    out.mkdir(exist_ok=True,parents=True)
    hashes=sorted(root.glob("*093-*/ww_sha.txt"))
    assert len(hashes)==40 and all(p.read_text().strip()==WW for p in hashes)
    summarize(read("diagnostics","fits"),read("diagnostics","interventions"))
    rank()
    motion()
    (out/"ww_sha.txt").write_text(WW+'\n')
