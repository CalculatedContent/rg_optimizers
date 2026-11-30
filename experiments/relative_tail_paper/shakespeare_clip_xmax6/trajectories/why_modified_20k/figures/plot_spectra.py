"""Plot the observed eigenvalues and the actual fitting ranges of the same MLP matrix."""
import argparse
import io
from pathlib import Path
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, NullFormatter
import numpy as np
import pandas as pd


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args=cli.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    src=pd.read_csv(args.source/"layer_fits.csv")
    layer="transformer.h.0.mlp.c_fc.weight"
    seed=1342
    src=src[(src.layer==layer)&(src.seed==seed)]
    plt.rcParams.update({"font.family":"DejaVu Sans","axes.spines.right":False,"axes.spines.top":False,
                         "axes.edgecolor":"#95a6ad","axes.labelcolor":"#203d4b","xtick.color":"#4b5e68",
                         "ytick.color":"#4b5e68","legend.frameon":False,"pdf.fonttype":42})
    f,axs=plt.subplots(2,1,figsize=(6.3,7.1))
    f.subplots_adjust(left=.13,right=.95,bottom=.15,top=.83,hspace=.57)
    f.text(.065,.96,"One layer, two fitting ranges",size=21,weight="bold",color="#163747")
    f.text(.066,.916,"First-block MLP expansion  ·  seed 1342  ·  128 eigenvalues",size=10.5,color="#49636d")
    colors=["#9b4525","#00786e"]
    with ZipFile(args.source/"spectra.zip") as pack:
        for ax,(arm,step,title) in zip(axs,[("modified",20000,"Modified AdamW  ·  20,000 updates"),("sgdm",33000,"SGDM  ·  33,000 updates")]):
            rows=src[(src.arm==arm)&(src.step==step)].set_index("mode")
            with np.load(io.BytesIO(pack.read(f"spectra/{arm}_{seed}_{step}.npz"))) as spectra:
                values=np.sort(spectra[layer])
            n=len(values)
            ax.plot(values,np.arange(n,0,-1),"o",color="#354e5b",ms=2.7,alpha=.78)
            for mode,color in zip(["off","strict_six"],colors):
                row=rows.loc[mode]
                r=int(row.actual_removed); k=int(row.k_retained)
                # The full rank counts the removed values as well. Add r to the
                # conditional expected count when plotting the trimmed law.
                x=np.geomspace(row.xmin,row.xmax,180)
                y=r + k*(x/row.xmin)**(1-row.alpha)
                label=("Raw" if mode=="off" else "Fix-Fingers")+f"   α = {row.alpha:.2f}, k = {k}"
                ax.plot(x,np.maximum(y,.1),lw=2,color=color,label=label)
            ax.set_xscale("log");ax.set_yscale("log");ax.set_ylim(.72,175)
            ax.set_yticks([1,4,16,64,128],labels=["1","4","16","64","128"])
            ax.set_title(title,loc="left",weight="bold",fontsize=12.2,color="#17394b")
            ax.grid(axis="y",alpha=.22)
            ax.set_ylabel("Eigenvalues ≥ λ",fontsize=9.5);ax.set_xlabel("Eigenvalue λ",fontsize=9.5)
            ax.legend(loc="lower left",fontsize=8.7)
    f.text(.066,.061,"Dots show all observed eigenvalues. Lines show each fitted power law over",size=9,color="#475f69")
    f.text(.066,.038,"its selected range. The trimmed curve includes the removed values in its rank.",size=9,color="#475f69")
    for fmt in ("png","pdf"):
        f.savefig(args.output/f"empirical_spectra.{fmt}",dpi=175)
    plt.close(f)


if __name__=="__main__":
    main()
