"""Compare original and reconstructed KS distances for the same matrix fits."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path(__file__).resolve().parents[1])
    root=p.parse_args().root
    f=pd.read_csv(root/"ks/fit_ks.csv")
    fig,axes=plt.subplots(1,2,figsize=(7.2,4),sharey=True)
    fig.subplots_adjust(left=.097,right=.987,top=.78,bottom=.27,wspace=.20)
    fig.text(.053,.94,"Did clipping improve the KS distance?",fontsize=17.5,weight="bold",color="#173849")
    fig.text(.055,.875,"Each point pairs the original and reconstructed fit of one matrix in one seed.",fontsize=9.1,color="#506772")
    for ax,(arm,step,title) in zip(axes,[("modified",20000,"Modified AdamW · 20k"),("sgdm",33000,"SGDM · 33k")]):
        g=f.query("arm==@arm and step==@step")
        old=g[g.removed==0];new=g[g.removed>0]
        ax.plot([0,.18],[0,.18],ls="--",color="#8f9eaa",lw=.85)
        ax.scatter(old.raw_D,old.strict_D,s=13,color="#9aadb5",alpha=.78,zorder=2)
        ax.scatter(new.raw_D,new.strict_D,s=17,color="#058475",alpha=.85,zorder=3)
        ax.set_title(title,fontsize=10.6,color="#173849",fontweight="bold")
        ax.set_xlim(0,.182);ax.set_ylim(0,.182);ax.set_aspect("equal");ax.grid(alpha=.15)
        ax.spines[["top","right"]].set_visible(False)
        ax.set_xlabel("Raw KS distance D",fontsize=9.1)
        ax.set_xticks([0,.04,.08,.12,.16]);ax.set_yticks([0,.04,.08,.12,.16])
        ax.tick_params(labelsize=7.5)
        ax.text(.03,.955,f"{len(new)} changed fits",transform=ax.transAxes,va="top",color="#087669",fontsize=8.7)
    axes[0].set_ylabel("Reconstructed KS distance D",fontsize=9.1)
    fig.text(.056,.124,"Green shows changed fits. Gray shows unchanged fits. The diagonal marks equal distances.",
             color="#334c57",fontsize=8.7)
    fig.text(.056,.070,"A wider fit covers different eigenvalues. The finite-sample comparison also repeats cutoff selection.",
             color="#536875",fontsize=8.2)
    for ext in ("png","pdf"):fig.savefig(root/f"figures/ks_before_after.{ext}",dpi=180)
    plt.close(fig)


if __name__=="__main__":
    main()
