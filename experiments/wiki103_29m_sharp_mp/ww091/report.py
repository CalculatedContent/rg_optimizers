#!/usr/bin/env python3
"""Generate replay plots from measured data only; no interpolated checkpoints."""
from pathlib import Path
import argparse
import re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

METHODS=("ww","sharp_mp","silverstein")
LABELS={"ww":"WW MLE (empirical)","sharp_mp":"Sharp MP (empirical)",
        "silverstein":"Silverstein (population)"}


def series(ax, d, x, y, label, *, scatter=False):
    if x not in d or y not in d:
        return
    a=pd.to_numeric(d[x],errors="coerce")
    b=pd.to_numeric(d[y],errors="coerce")
    if not (a.notna() & b.notna()).any():
        return
    if scatter:
        ax.scatter(a,b,s=12,alpha=.7,label=label)
    else:
        ax.plot(a,b,marker=".",markersize=3,linewidth=.9,label=label)


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path,dpi=150,bbox_inches="tight")
    plt.close(fig)


def legend(ax):
    handles, labels=ax.get_legend_handles_labels()
    if handles:
        ax.legend(fontsize=7)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    layers=pd.read_csv(a.out/"layers.csv")
    traj=pd.read_csv(a.out/"trajectory.csv")
    plots=a.out/"plots"; plots.mkdir(exist_ok=True)
    if layers.empty or traj.empty:
        raise RuntimeError("No replay records")
    for variant in sorted(layers.variant.unique()):
        d=layers[layers.variant==variant].sort_values("step").copy()
        t=traj[traj.variant==variant].sort_values("step")
        # Preserve failed rows as NaN so lines cannot pass through a failure.
        fields=["alpha","ERG_gap_old","ERG_gap_new","D",
                "candidate_svd_relative_frobenius_error",
                "all_u_high_entropy_pct","all_v_high_entropy_pct"]
        for field in fields:
            if field in d:
                d[field]=pd.to_numeric(d[field],errors="coerce")
                d.loc[d.status!="success",field]=np.nan
        folder=plots/variant; folder.mkdir(exist_ok=True)
        for group in ("backbone","qk","all_matrices"):
            g=t[t.group==group]
            for x in ("step","train_ppl","training_ppl","validation_ppl","test_ppl"):
                if x not in g or pd.to_numeric(g[x],errors="coerce").notna().sum()==0:
                    continue
                fig,axs=plt.subplots(1,3,figsize=(13,4))
                for ax,y,title in zip(axs,("alpha_mean","alpha_tail_weighted","alpha_confidence_weighted"),
                                        ("Unweighted","Tail fraction weighted","Within-method KS weighted")):
                    for method in METHODS:
                        series(ax,g[g.method==method],x,y,LABELS[method],scatter=x!="step")
                    ax.axhline(2.,color=".5",linestyle=":",linewidth=.8)
                    ax.set(title=title,xlabel=x,ylabel="Alpha")
                    legend(ax)
                fig.suptitle(f"{variant} / {group}: alpha (population vs empirical labels retained)")
                save(fig,folder/f"{group}-alpha-vs-{x}.png")
        perf=t[(t.group=="backbone")&(t.method=="ww")]
        fig,ax=plt.subplots(figsize=(9,4))
        for k in ("train_ppl","training_ppl","validation_ppl","test_ppl"):
            series(ax,perf,"step",k,k)
        ax.set(xlabel="Step",ylabel="Recorded perplexity",title=f"{variant}: original checkpoint metrics")
        legend(ax); save(fig,folder/"perplexity-vs-step.png")
        for role in d.role.dropna().unique():
            rg=d[d.role==role]
            matrices=rg.matrix.drop_duplicates().tolist()
            # Each plot shows every available block independently, not a layer average.
            for x,y,tag in (("step","alpha","alpha-step"),
                            ("train_ppl","alpha","alpha-train-ppl"),
                            ("training_ppl","alpha","alpha-training-ppl"),
                            ("validation_ppl","alpha","alpha-validation-ppl"),
                            ("test_ppl","alpha","alpha-test-ppl"),
                            ("step","ERG_gap_old","erg-old-step"),
                            ("step","ERG_gap_new","erg-new-step"),
                            ("alpha","ERG_gap_old","erg-old-alpha"),
                            ("alpha","ERG_gap_new","erg-new-alpha"),
                            ("step","candidate_svd_relative_frobenius_error","candidate-rank-error"),
                            ("step","all_u_high_entropy_pct","u-high-entropy"),
                            ("step","all_v_high_entropy_pct","v-high-entropy")):
                if x not in rg or y not in rg or not (rg[x].notna()&rg[y].notna()).any():
                    continue
                cols=min(3,len(matrices)); rows=(len(matrices)+cols-1)//cols
                fig,axs=plt.subplots(rows,cols,figsize=(4.2*cols,3.2*rows),squeeze=False)
                for ax,name in zip(axs.flat,matrices):
                    for method in METHODS:
                        series(ax,rg[(rg.matrix==name)&(rg.method==method)],x,y,LABELS[method],
                               scatter=x!="step")
                    if y=="alpha":
                        ax.axhline(2.,color=".5",linestyle=":",linewidth=.8)
                    if y.startswith("ERG_gap"):
                        ax.axhline(0.,color=".5",linestyle=":",linewidth=.8)
                    ax.set(title=name,xlabel=x,ylabel=y)
                    legend(ax)
                for ax in list(axs.flat)[len(matrices):]:
                    ax.set_visible(False)
                safe=re.sub(r"[^A-Za-z0-9_.-]","_",str(role))
                save(fig,folder/f"{safe}-{tag}.png")
    print(f"Plots written to {plots}")


if __name__=="__main__":
    main()
