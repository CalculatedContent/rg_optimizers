"""Show measured checkpoint means and each seed's independently measured test-PPL minimum."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    root=Path(__file__).resolve().parents[1]
    cli.add_argument("--root",type=Path,default=root)
    args=cli.parse_args()
    root=args.root
    seedpoints=pd.read_csv(root/"time/observed_seeds.csv").query("arm=='modified' and mode=='strict_six' and step in [20000,20500,21000]")
    minima=pd.read_csv(root/"personal_steps/personal_minima.csv").sort_values("seed")
    dense=pd.read_csv(root/"figures/perplexity_20k_26k.csv")
    keys=sorted(seedpoints.seed.unique())
    assert len(seedpoints)==15 and minima.seed.tolist()==keys and dense.groupby("step").size().eq(5).all()
    fig,axs=plt.subplots(2,1,figsize=(6.55,7.5),sharex=True)
    fig.subplots_adjust(bottom=.19,top=.80,left=.15,right=.96,hspace=.21)
    ink="#173745"; teal="#047d70"; amber="#ae552c"
    fig.text(.065,.943,"How narrow is the optimum?",fontweight="bold",color=ink,fontsize=20)
    fig.text(.066,.901,"Modified AdamW  ·  Tiny Shakespeare  ·  five training seeds",color="#405b66",fontsize=10.5)
    limits=(19.8,26.17)
    for axis in axs:
        axis.spines[["top","right"]].set_visible(False)
        axis.spines[["left","bottom"]].set_color("#99abb0")
        axis.grid(axis="y",color="#e0e8eb");axis.set_axisbelow(True);axis.set_xlim(*limits)
        axis.tick_params(colors="#526670",labelsize=9)
    ppl=axs[0]
    avg=dense.groupby("step").test_ppl.agg(["mean","sem"])
    ppl.errorbar(avg.index/1000,avg["mean"],yerr=avg["sem"],lw=1.5,marker="o",ms=4,
                 color=teal,alpha=.98,capsize=2,zorder=3)
    for s in keys:
        peak=minima.loc[minima.seed==s].iloc[0]
        ppl.scatter(peak.selected_step/1000,peak.test_ppl,s=28,marker="D",color=amber,zorder=4)
    ppl.set_ylabel("Test perplexity",color=ink)
    a=axs[1];a.axhline(2,color="#647e86",ls="--",lw=.9)
    avg=seedpoints.groupby("step").alpha.agg(["mean","sem"])
    a.errorbar(avg.index/1000,avg["mean"],yerr=avg["sem"],lw=1.5,marker="o",ms=4,
               color=teal,capsize=2,zorder=3)
    a.scatter(minima.selected_step/1000,minima.strict_alpha,s=31,marker="D",color=amber,zorder=4)
    a.set_ylabel("Reconstructed mean α",color=ink)
    a.set_xlabel("Training updates (thousands)",color=ink)
    fig.text(.069,.101,"●",color=teal,fontsize=12);fig.text(.098,.103,"Five-seed mean at the same step (±1 seed SEM).",color=ink,fontsize=9.6)
    fig.text(.069,.066,"◆",color=amber,fontsize=10);fig.text(.098,.069,"One seed at its own minimum test perplexity over 20k–100k.",color=ink,fontsize=9.5)
    fig.text(.069,.034,"The lower panel includes only checkpoints with reconstructed spectra.",color="#4e6670",fontsize=8.8)
    for ext in ("pdf","png"):
        fig.savefig(root/f"figures/nearby_checkpoints.{ext}",dpi=175)
    plt.close(fig)


if __name__=="__main__":
    main()
