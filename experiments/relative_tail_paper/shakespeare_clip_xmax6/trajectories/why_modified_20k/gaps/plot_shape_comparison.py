"""Show matched within-seed spectral comparisons; each thin curve is one seed."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt

C="#087b6b"
T="#476070"
I="#15354a"
S="#7896a8"


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory",type=Path,default=Path(__file__).resolve().parent)
    args=p.parse_args();r=args.directory
    pairs=pd.read_csv(r/"modified20k_boundary_pairs.csv")
    shape=pd.read_csv(r/"matched_shape_differences.csv")
    plt.rcParams.update({"font.family":"DejaVu Sans","axes.edgecolor":"#adbdc5",
                         "axes.labelcolor":I,"xtick.color":T,"ytick.color":T,
                         "axes.spines.top":False,"axes.spines.right":False,"axes.axisbelow":True})
    fig=plt.figure(figsize=(6.0,8.66))
    fig.text(.074,.963,"Tiny Shakespeare GPT  ·  Five training seeds",color=T,fontsize=10.1,va="top")
    fig.text(.072,.917,"Upper spectral gaps at 20k updates",color=I,fontsize=18.5,weight="bold",va="top")
    fig.text(.074,.854,"Each comparison pairs the same matrix and seed.",color=T,fontsize=10.5,va="top")
    fig.text(.074,.788,"Gap at the selected clipping boundary",color=I,fontsize=12.6,weight="bold")
    fig.text(.074,.751,"All 36 fits clipped under modified AdamW at 20k",color=T,fontsize=9.5)
    ax=fig.add_axes([.151,.535,.777,.181])
    order=[("sgdm",20000),("sgdm",33000),("native",20000)]
    agg=(pairs.groupby(["arm","step","seed"]).paired_log_ratio.median().pipe(np.exp))
    seed_rows=np.array([[agg.loc[a,t,seed] for a,t in order] for seed in range(1340,1345)])
    for row in seed_rows:
        ax.plot(range(3),row,color=S,lw=1,alpha=.78,marker="o",ms=3.5)
    ax.axhline(1,color="#566b77",ls=(0,(4,3)),lw=.9)
    ax.set_ylim(.875,1.034);ax.set_xlim(-.19,2.19)
    ax.set_xticks(range(3),["SGDM\n20k","SGDM\n33k","AdamW\n20k"])
    ax.set_yticks([.90,.95,1.00]);ax.set_ylabel("Modified / comparator",fontsize=9.9)
    fig.text(.074,.453,"Each point is a seed’s median ratio of gaps at the same rank.",fontsize=9.0,color=T)
    fig.text(.074,.427,"Below one, the two eigenvalues sit closer under modified AdamW.",fontsize=9.0,color=T)
    fig.text(.074,.360,"Share of the trace in the six largest eigenvalues",color=I,
             fontsize=12.5,weight="bold")
    fig.text(.074,.323,"All 18 matrices at each common checkpoint",color=T,fontsize=9.45)
    bx=fig.add_axes([.151,.112,.777,.175])
    d=shape[shape.comparator.eq("sgdm")].groupby(["seed","step"]).top6_share_delta.median().unstack()*100
    for _,row in d.iterrows():
        bx.plot(d.columns/1000,row,color=S,lw=1,alpha=.74,marker="o",ms=3.2)
    bx.plot(d.columns/1000,d.mean(),color=C,lw=2.3,marker="o",ms=4.5)
    bx.axhline(0,color="#566b77",ls=(0,(4,3)),lw=.9)
    bx.set_xticks([20,40,60,80,100],["20k","40k","60k","80k","100k"])
    bx.set_ylabel("Modified − SGDM\n(percentage points)",fontsize=9.7)
    bx.set_xlabel("Training updates",fontsize=9.7,labelpad=3)
    ylo=min(-8,d.min().min()-.55);bx.set_ylim(ylo,.8)
    for panel in [ax,bx]:
        panel.grid(axis="y",lw=.65,color="#e1e8ec")
        panel.tick_params(axis="both",labelsize=9.25,length=3)
    fig.text(.074,.028,"Thin lines show within-seed medians. Teal shows the mean of five medians.",
             fontsize=8.9,color=T)
    fig.savefig(r/"paired_spectral_shapes.png",dpi=200)
    plt.close(fig)


if __name__=="__main__":
    main()
