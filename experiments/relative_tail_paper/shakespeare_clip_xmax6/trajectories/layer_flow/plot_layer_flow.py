"""Plot individual Shakespeare matrix exponents at every recorded training checkpoint."""
from pathlib import Path
import argparse
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd


ARMS = {"sgdm": "SGD with momentum", "modified": "Modified AdamW"}
PALETTE = {1340: "#0073ad", 1341: "#cd651d", 1342: "#00846c",
           1343: "#9c5891", 1344: "#273b4e"}
STEPS = np.arange(0, 100001, 500)
INK = "#183347"
TEXT = "#445f70"


def layers():
    mapping = {
        "transformer.wte.weight": "Token / output embedding",
        "transformer.wpe.weight": "Position embedding",
    }
    labels = {"attn.c_attn": "Attention QKV", "attn.c_proj": "Attention output",
              "mlp.c_fc": "MLP expansion", "mlp.c_proj": "MLP projection"}
    for block in range(4):
        for key, phrase in labels.items():
            mapping[f"transformer.h.{block}.{key}.weight"] = f"Block {block + 1} · {phrase}"
    return mapping


def get_data(path):
    raw = pd.read_csv(path, usecols=["arm", "seed", "step", "layer", "alpha"])
    raw = raw[raw.arm.isin(ARMS)]
    keys = ["arm", "layer", "seed", "step"]
    ix = raw.set_index(keys).sort_index()
    expected = pd.MultiIndex.from_product([ARMS, layers(), PALETTE, STEPS], names=keys)
    if ix.index.has_duplicates or len(expected.difference(ix.index)) or len(ix.index.difference(expected)):
        raise ValueError("Expected exactly five complete seed trajectories per layer and optimizer")
    if not np.isfinite(ix.alpha).all():
        raise ValueError("Non-finite exponent")
    limits = {}
    for key, group in raw.groupby("layer"):
        low = min(2., group.alpha.min())
        high = max(2., group.alpha.max())
        pad = max(.09, .065 * (high - low))
        limits[key] = (max(0,low-pad),high+pad)
    return ix.alpha, limits


def range_ticks(low, high):
    candidates = MaxNLocator(nbins=3, steps=[1, 2, 2.5, 4, 5, 10]).tick_values(low, high)
    return candidates[(candidates >= low) & (candidates <= high)]


def draw(arm, subset, series, limits, mobile, part=None):
    names = layers()
    nrows = math.ceil(len(subset) / 2)
    fig_h = 17.85 if mobile else 9.12
    fig_w = 5.82 if mobile else 6.60
    fig, axes = plt.subplots(nrows, 2, figsize=(fig_w,fig_h), squeeze=False)
    # Express header and footer positions in inches to keep type legible on both formats.
    fig.subplots_adjust(left=.079 if mobile else .080, right=.965,
                        bottom=.60/fig_h, top=1-1.76/fig_h,
                        wspace=.27,hspace=.60 if mobile else .44)
    fig.text(.055,1-.18/fig_h,"Tiny Shakespeare GPT",color=TEXT,fontsize=10.4,va="top")
    fig.text(.052,1-.425/fig_h,ARMS[arm],color=INK,fontsize=20.7,weight="bold",va="top")
    fig.text(.055,1-.82/fig_h,"Raw layer exponent α over training",color=INK,fontsize=14.5,va="top")
    subtitle = "One curve per seed  ·  Fits every 500 updates"
    if part:
        subtitle += f"  ·  Page {part}/3"
    fig.text(.055,1-1.125/fig_h,subtitle,color=TEXT,fontsize=9.35,va="top")
    # Custom legend has no heavy frame and uses the same stroke colors as the seed curves.
    legend_y = 1 - 1.461/fig_h
    fig.text(.055,legend_y,"Seed",fontsize=9.15,color=TEXT,va="center")
    for i,(seed,c) in enumerate(PALETTE.items()):
        left = .154+i*.162
        fig.add_artist(Line2D([left,left+.032],[legend_y,legend_y],transform=fig.transFigure,
                              color=c,lw=1.95 if seed==1344 else 1.55,solid_capstyle="round"))
        fig.text(left+.039,legend_y,str(seed),color=TEXT,fontsize=9.15,va="center")
    for ax,layer in zip(axes.flat, subset):
        ax.set_title(names[layer],loc="left",fontsize=10.0 if mobile else 11.3,
                     color=INK,weight="bold",pad=5)
        ax.set_xlim(-1200,101200)
        ax.set_ylim(limits[layer])
        ax.set_yticks(range_ticks(*limits[layer]))
        ticks=[0,50000,100000] if mobile else [0,25000,50000,75000,100000]
        ax.set_xticks(ticks,labels=["0" if s==0 else f"{s//1000}k" for s in ticks])
        ax.tick_params(labelsize=8.25 if mobile else 8.7, length=2.5, pad=2)
        ax.grid(axis="y",color="#e1e8ec",lw=.57)
        ax.axhline(2,color="#7a8c98",linestyle=(0,(3,2)),lw=.9,zorder=1.5)
        for seed,color in PALETTE.items():
            y = series.loc[(arm,layer,seed)]
            ax.plot(y.index,y,color=color,lw=(.94 if seed==1344 else .73),
                    alpha=(.94 if seed==1344 else .82),zorder=2,solid_capstyle="round")
        for side in ["top","right"]:
            ax.spines[side].set_visible(False)
    notes = "Horizontal dashes mark α = 2. Each layer has the same scale for both optimizers."
    fig.text(.52,.318/fig_h,"Training updates",ha="center",va="center",color=INK,fontsize=10.15)
    fig.text(.055,.120/fig_h,notes,va="center",color=TEXT,fontsize=7.9 if mobile else 8.5)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,default=Path("raw_layer_history.csv.gz"))
    parser.add_argument("--output",type=Path,default=Path("."))
    args = parser.parse_args()
    series,limits=get_data(args.input)
    args.output.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"font.family":"DejaVu Sans","pdf.fonttype":42,
                         "axes.edgecolor":"#aab9c1","axes.linewidth":.7,
                         "xtick.color":TEXT,"ytick.color":TEXT,"axes.axisbelow":True,
                         "path.simplify":False,"savefig.facecolor":"white"})
    all_layers=list(layers())
    metadata={"Title":"Individual Shakespeare layer exponents over training",
              "CreationDate":None,"ModDate":None}
    with PdfPages(args.output/"shakespeare_layer_flows.pdf",metadata=metadata) as pdf:
        for arm in ARMS:
            overview=draw(arm,all_layers,series,limits,mobile=True)
            overview.savefig(args.output/f"shakespeare_{arm}_layer_flows.png",dpi=205)
            plt.close(overview)
            for i in range(3):
                part=all_layers[i*6:(i+1)*6]
                fig=draw(arm,part,series,limits,mobile=False,part=i+1)
                pdf.savefig(fig)
                plt.close(fig)


if __name__=="__main__":
    main()
