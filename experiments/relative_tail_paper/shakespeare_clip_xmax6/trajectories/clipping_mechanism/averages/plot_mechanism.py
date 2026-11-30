"""Show the seed-level change in model alpha and fitted support for crossing layers."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd


ARMS={"sgdm":"SGD with momentum","modified":"Modified AdamW","native":"AdamW"}
INK="#223c4b"
TEXT="#455e6b"
TEAL="#09796f"


def plot(arm, all_models, all_layers):
    models=all_models[all_models.best & all_models.arm.eq(arm)].sort_values("seed")
    layers=all_layers[all_layers.best & all_layers.arm.eq(arm) & all_layers.cross]
    fig=plt.figure(figsize=(5.65,8.25))
    fig.text(.077,.958,"Tiny Shakespeare GPT",va="top",color=TEXT,fontsize=10.3)
    fig.text(.075,.925,ARMS[arm],va="top",color=INK,weight="bold",fontsize=19.3)
    fig.text(.077,.875,f"Minimum test perplexity  ·  {int(models.step.iloc[0]):,} updates",
             va="top",color=TEXT,fontsize=10.6)
    fig.text(.078,.803,"How clipping changes the model average",fontsize=13.3,color=INK,weight="bold")
    ax=fig.add_axes([.135,.551,.78,.217])
    modes=["raw","raw_weights","strict"]; means=models[modes].mean()
    for _,r in models.iterrows():
        ax.plot(range(3),r[modes].to_numpy(dtype=float),lw=1.2,marker="o",ms=3,
                color="#8daab7",alpha=.72)
    ax.plot(range(3),means,color=TEAL,lw=2.2,marker="o",ms=5.3)
    ax.errorbar(range(3),means,yerr=models[modes].sem(),fmt="none",color=TEAL,capsize=4,lw=1.5)
    ax.axhline(2,color="#6f8491",ls=(0,(4,3)),lw=.85,zorder=1)
    ax.set(xlim=(-.38,2.38),ylim=(1.48,3.08),ylabel="Model exponent α")
    ax.set_yticks([1.6,2,2.4,2.8])
    ax.set_xticks(range(3),["Raw fits\nraw weights","Clipped fits\nraw weights","Clipped fits\nupdated weights"])
    fig.text(.078,.463,"Thin lines trace five seeds. Teal shows their mean ±1 SE.",fontsize=9.0,color=TEXT)
    fig.text(.078,.434,"Clipping only raw α > 6 gives a model mean of " +
             f"{models.gate.mean():.3f} ± {models.gate.sem():.3f}.",fontsize=9.0,color=TEXT)
    fig.text(.078,.360,"How much of the spectrum enters the fit?",fontsize=13.2,color=INK,weight="bold")
    bx=fig.add_axes([.135,.143,.78,.185])
    for _,r in layers.iterrows():
        bx.plot([0,1],[100*r.q_r,100*r.q_c],color="#91acb7",marker="o",ms=2.4,lw=.8,alpha=.5)
    med=layers[["q_r","q_c"]].median().to_numpy()*100
    bx.plot([0,1],med,color=TEAL,marker="o",ms=5.2,lw=2.5)
    bx.set(xlim=(-.17,1.17),ylim=(-4,104),ylabel="Fitted spectrum (%)")
    bx.set_xticks([0,1],["Before clipping","After clipping"])
    bx.set_yticks([0,25,50,75,100])
    fig.text(.078,.084,f"Thin lines trace the {len(layers)} matrix fits that crossed from α ≥ 2 to α < 2.",
             fontsize=9,color=TEXT)
    fig.text(.078,.056,f"The median fitted fraction rose from {med[0]:.1f}% to {med[1]:.1f}%.",
             fontsize=9,color=TEXT)
    for a in [ax,bx]:
        a.tick_params(labelsize=9.2,length=3,pad=3)
        a.spines[["right","top"]].set_visible(False)
        a.grid(axis="y",lw=.6,color="#e0e7eb")
        a.set_axisbelow(True)
    return fig


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory",type=Path)
    path=p.parse_args().directory
    m=pd.read_csv(path/"model_by_seed.csv");l=pd.read_csv(path/"layer_pairs.csv")
    plt.rcParams.update({"font.family":"DejaVu Sans","pdf.fonttype":42,"axes.edgecolor":"#aabac2",
                         "axes.labelcolor":INK,"xtick.color":TEXT,"ytick.color":TEXT})
    with PdfPages(path/"crossing_mechanism.pdf",metadata={"CreationDate":None,"ModDate":None}) as pdf:
        for arm in ARMS:
            fig=plot(arm,m,l)
            pdf.savefig(fig);fig.savefig(path/f"mechanism_{arm}.png",dpi=180)
            plt.close(fig)


if __name__=="__main__":
    main()
