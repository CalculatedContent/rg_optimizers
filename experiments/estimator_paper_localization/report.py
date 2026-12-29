"""Aggregate paired real-mode counts, energy, and functional interventions."""
from pathlib import Path
import argparse,json
import numpy as np
import pandas as pd
from diagnostics import LABELS

def collect(root,name):
    paths=list(root.rglob(name+".jsonl"))
    if not paths:return pd.DataFrame()
    return pd.concat([pd.read_json(p,lines=True) for p in paths if p.stat().st_size],ignore_index=True)
def safe(x,y):return float(x/y*100) if y>0 else None
def summaries(df,keys):
    rows=[]
    for values,g in df.groupby(keys,dropna=False):
        if not isinstance(values,tuple):values=(values,)
        base=dict(zip(keys,values))
        for label in LABELS:
            if label+"_count" not in g:continue
            r=dict(base,metric=label,layer_sides=len(g),eligible_layer_sides=int((g.n_vectors>0).sum()),
                n_vectors=int(g.n_vectors.sum()),n_flagged=int(g[label+"_count"].sum()),
                pooled_pct=safe(g[label+"_count"].sum(),g.n_vectors.sum()),
                macro_pct=g[label+"_pct"].mean(),
                pooled_recall_pct=safe(g[label+"_count"].sum(),g[label+"_total"].sum()),
                macro_recall_pct=g[label+"_recall_pct"].mean(),
                macro_energy_pct=g[label+"_energy_pct"].mean(),
                macro_energy_recall_pct=g[label+"_energy_recall_pct"].mean(),
                # Equalize overall matrix scale before pooling energy.
                pooled_scale_normalized_energy_pct=safe((g[label+"_energy"]/g.full_energy).sum(),(g.energy/g.full_energy).sum()))
            rows.append(r)
    return pd.DataFrame(rows)
def report(root,out):
    out.mkdir(parents=True,exist_ok=True)
    for name in ("fits","coverage","baselines","pairs","selection","interventions","nulls"):
        df=collect(root,name)
        if df.empty:continue
        df.to_csv(out/(name+".csv"),index=False)
        if name=="pairs":
            # Explicit direction: modes retained by B but not A, and vice versa.
            df["rank_relation"]=np.select([df.a_rank<df.b_rank,df.a_rank>df.b_rank],["a_smaller","b_smaller"],default="equal")
            df["shape_class"]=np.where(df.m==df.n,"square","rectangular")
            for name_,keys in (
                ("pair_summary",["a","b","group","rank_relation"]),
                ("pair_by_cohort",["cohort","a","b","group","rank_relation"]),
                ("pair_by_shape",["shape_class","a","b","group","rank_relation"]),
                ("pair_by_side",["side","a","b","group","rank_relation"])):
                summaries(df,keys).to_csv(out/(name_+".csv"),index=False)
        elif name=="selection":
            for name_,keys in (("selection_summary",["method","group"]),("selection_by_cohort",["cohort","method","group"])):
                summaries(df,keys).to_csv(out/(name_+".csv"),index=False)
        elif name=="interventions":
            keys=["cohort","checkpoint","layer"]
            # Matched addback comparisons are within the same checkpoint, layer,
            # and number of added modes. Record actual energy imbalance too.
            pairs=[]
            for _,g in df.groupby(keys,dropna=False):
                by={r.method:r for r in g.itertuples()}
                for label in LABELS:
                    a=by.get("matched_"+label+"_anomalous");b=by.get("matched_"+label+"_ordinary")
                    if a is None or b is None:continue
                    assert a.rank==b.rank
                    rec={k:getattr(a,k) for k in keys}
                    rec.update(metric=label,rank=a.rank,energy_difference=a.retained_energy-b.retained_energy)
                    for metric in ("test_accuracy_delta","test_nll_delta","test_ppl_delta","train_accuracy_delta","train_nll_delta"):
                        if hasattr(a,metric) and hasattr(b,metric):
                            rec[metric+"_anomalous_minus_ordinary"]=getattr(a,metric)-getattr(b,metric)
                    pairs.append(rec)
            pd.DataFrame(pairs).to_csv(out/"matched_functional.csv",index=False)
    print("Consolidated artifacts:",sorted(p.name for p in out.glob("*.csv")),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("out",type=Path);a=p.parse_args();report(a.root,a.out)
