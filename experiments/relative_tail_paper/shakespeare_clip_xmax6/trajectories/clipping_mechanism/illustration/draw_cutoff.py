"""Redraw the single-checkpoint SGDM rank-cut illustration using example.csv."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt

HERE=Path(__file__).resolve().parent
INK="#15354a"
TEXT="#466273"
TEAL="#087868"
GRAY="#82939c"


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,default=HERE/"example.csv")
    p.add_argument("--output",type=Path,default=HERE)
    args=p.parse_args()
    q=pd.read_csv(args.input).set_index("cut")
    if (list(q.index)!=list(range(7)) or not q.chosen.eq(4).all() or
            q.seed.nunique()!=1 or not q.N.eq(128).all()):
        raise ValueError("Expected the seven observed cuts of the selected matrix")
    plt.rcParams.update({"font.family":"DejaVu Sans","pdf.fonttype":42,"axes.labelcolor":INK,
                         "axes.edgecolor":"#acbbc3","axes.linewidth":.7,"axes.axisbelow":True,
                         "xtick.color":TEXT,"ytick.color":TEXT,"savefig.facecolor":"white"})
    fig=plt.figure(figsize=(6.06,8.5))
    fig.text(.069,.962,"Tiny Shakespeare GPT  ·  SGD with momentum",fontsize=10.2,color=TEXT,va="top")
    fig.text(.067,.923,"The fit switches at four removals",fontsize=19.3,color=INK,weight="bold",va="top")
    fig.text(.069,.865,"Block 1 MLP expansion  ·  Seed 1342  ·  33,000 updates",
             fontsize=10.15,color=TEXT,va="top")
    fig.text(.069,.796,"Fitted exponent α",fontsize=12.8,weight="bold",color=INK)
    left,width=.114,.829
    ax=fig.add_axes([left,.574,width,.190])
    bx=fig.add_axes([left,.284,width,.183])
    xlim=(-.44,6.44)
    for panel in [ax,bx]:
        panel.set_xlim(xlim);panel.set_xticks(q.index)
        panel.spines[["top","right"]].set_visible(False)
        panel.tick_params(axis="both",length=2.5,labelsize=8.8,pad=3)
        panel.grid(axis="y",lw=.6,color="#dce5e9")
        panel.axvspan(3.73,4.27,color="#e1f3ee",zorder=0)
    ax.set_ylim(0,13.65);ax.set_yticks([0,4,8,12]);ax.tick_params(axis="x",labelbottom=False)
    ax.axhline(q.loc[0,"alpha"]-1,color="#718992",ls=(0,(3,3)),lw=.95,zorder=1)
    ax.plot(q.index,q.alpha,color="#8ba1aa",lw=1.35,zorder=2)
    for r,row in q.iterrows():
        eligible=row.role in ["raw","not_accepted","accepted"]
        c=TEAL if r==4 else INK if eligible else GRAY
        ax.scatter(r,row.alpha,s=52 if r==4 else 31,marker="D" if r==4 else "o",
                   facecolor=c if eligible else "white",edgecolor=c,lw=1.05,zorder=3)
        dy=6.4 if r<4 else 4.5
        ax.annotate((f"{row.alpha:.2f}" if r<4 else f"{row.alpha:.3f}"),(r,row.alpha),xytext=(0,dy),textcoords="offset points",
                    ha="center",va="bottom" if dy>0 else "top",fontsize=9.2,
                    color=c,weight="bold" if r==4 else "normal",zorder=4)
    fig.text(.069,.511,"Eigenvalues in the fitted tail",fontsize=12.8,weight="bold",color=INK)
    bx.set_ylim(0,153);bx.set_yticks([0,64,128])
    colors=[TEAL if r==4 else "#8aa7b5" if r in [0,2,3] else "#c4d2d8" for r in q.index]
    bx.bar(q.index,q.k,width=.5,color=colors,zorder=2)
    for r,n in q.k.items():
        bx.annotate(str(n),(r,n),xytext=(0,3.5),textcoords="offset points",ha="center",va="bottom",
                    fontsize=9.6,color=TEAL if r==4 else INK,weight="bold" if r==4 else "normal")
    bx.tick_params(axis="x",labelbottom=False)
    def fig_x(r):
        return left+width*(r-xlim[0])/(xlim[1]-xlim[0])
    for r,row in q.iterrows():
        c=TEAL if r==4 else INK
        fig.text(fig_x(r),.255,str(r),ha="center",va="center",color=c,
                 weight="bold" if r==4 else "normal",fontsize=10.0)
        fig.text(fig_x(r),.183,f"{row.D:.3f}",ha="center",va="center",color=c,
                 weight="bold" if r==4 else "normal",fontsize=9.2)
    fig.text(.526,.218,"Number of largest eigenvalues removed",ha="center",va="center",
             color=INK,fontsize=10.2)
    fig.text(.038,.183,"KS D",ha="left",va="center",color=TEXT,fontsize=8.8,weight="bold")
    fig.text(.069,.116,"WeightWatcher tests two and three removals before accepting four.",
             fontsize=9.2,color=TEXT)
    fig.text(.069,.091,"The dashed line marks the acceptance threshold, one below the raw α.",
             fontsize=9.2,color=TEXT)
    fig.text(.069,.066,"At four removals, the lower cutoff falls from 16.53 to 0.078.",
             fontsize=9.2,color=TEXT)
    fig.text(.069,.041,"Open circles show diagnostic fits. All seven fits use the same spectrum.",
             fontsize=9.2,color=TEXT)
    args.output.mkdir(parents=True,exist_ok=True)
    fig.savefig(args.output/"cutoff_switch.png",dpi=210)
    fig.savefig(args.output/"cutoff_switch.pdf",
                metadata={"Title":"The fit switches at four removals","CreationDate":None,"ModDate":None})
    plt.close(fig)


if __name__=="__main__":
    main()
