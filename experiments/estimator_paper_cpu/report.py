"""Coverage-first tables and publication-oriented PDF/PNG plots."""
import argparse,json
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
def main():
    p=argparse.ArgumentParser();p.add_argument("inputs",type=Path);p.add_argument("out",type=Path);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    def merge(name):
        frames=[]
        for path in sorted(a.inputs.rglob(name+".jsonl")):
            if path.stat().st_size:
                df=pd.read_json(path,lines=True);df["artifact"]=path.parent.name;frames.append(df)
        if not frames:return pd.DataFrame()
        df=pd.concat(frames,ignore_index=True);df.to_csv(a.out/(name+".csv"),index=False);return df
    f=merge("fits");r=merge("rank_sweep");i=merge("interventions");merge("baselines")
    def plot(tab,name,ylabel):
        if tab.empty:return
        ax=tab.plot(kind="bar",figsize=(9,4.5));ax.set_ylabel(ylabel);ax.set_xlabel("");ax.grid(axis="y",alpha=.25);plt.xticks(rotation=30,ha="right");plt.tight_layout()
        for ext in ("pdf","png"):plt.savefig(a.out/(name+"."+ext),dpi=180)
        plt.close()
    if not f.empty:
        ordinary=f[f.get("variant",pd.Series(index=f.index,dtype=object)).isna() | (f.get("variant")=="original")] if "variant" in f else f
        if "panel" in ordinary:
            p=ordinary[ordinary.panel.notna()]
            if not p.empty:
                p.groupby(["panel","case","method","status"],dropna=False).size().rename("n").to_csv(a.out/"fit_coverage.csv")
                valid=p[p.status=="ok"]
                for panel in ["scaling","ablation","mechanisms"]:
                    z=valid[valid.panel==panel]
                    if z.empty:continue
                    cols=[c for c in ["abs_alpha_error","tail_precision","tail_recall","shared_conditional_tail_ks","complement_mp_ks","full_ks","erg_old_gap","erg_new_gap","svd_relative_frobenius_error","loglog_linear_rmse","seconds"] if c in z]
                    z.groupby(["case","m","Q","method"])[cols].agg(["count","mean","median","std"]).to_csv(a.out/(panel+"_summary.csv"))
                    if "abs_alpha_error" in z:
                        zz=z[z.abs_alpha_error.notna()]
                        if not zz.empty:plot(zz.groupby(["case","method"]).abs_alpha_error.mean().unstack(),"alpha_mae_"+panel,"Mean absolute exponent error")
                    if "erg_old_gap" in z and "erg_new_gap" in z:
                        g=z.assign(old_abs=z.erg_old_gap.abs(),new_abs=z.erg_new_gap.abs())
                        plot(g.groupby("method")[["old_abs","new_abs"]].mean(),"erg_"+panel,"Mean absolute ERG rank gap")
    if not r.empty:
        for keys,g in r.groupby(["cohort","checkpoint","layer"]):
            g=g.sort_values("rank");fig,ax=plt.subplots(figsize=(7,4));ax.plot(g["rank"],g["nll_delta"]);ax.axhline(.01,ls="--");ax.set_xlabel("Retained SVD rank");ax.set_ylabel("Validation NLL increase");ax.grid(alpha=.25);fig.tight_layout()
            tag=keys[0]+"-"+keys[2]+"-"+str(g.index.min());fig.savefig(a.out/(tag+".pdf"));fig.savefig(a.out/(tag+".png"),dpi=180);plt.close(fig)
    if not i.empty:
        i.groupby(["cohort","layer","method"])[["rank","rank_error","test_accuracy_delta","test_nll_delta","energy"]].agg(["count","mean"]).to_csv(a.out/"functional_summary.csv")
    (a.out/"counts.json").write_text(json.dumps({"fit_rows":len(f),"rank_rows":len(r),"intervention_rows":len(i)},indent=2))
if __name__=="__main__":main()
