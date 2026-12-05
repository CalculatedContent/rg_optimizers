"""Plot the matched Shakespeare experiment from the archived per-seed table."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LogNorm, ListedColormap
from matplotlib.cm import ScalarMappable
from matplotlib.ticker import MultipleLocator, MaxNLocator

HERE = Path(__file__).resolve().parent
LABEL = {"sgdm": "SGDM", "adamw": "AdamW", "graft": "Modified AdamW", "adamh": "AdamH",
         "lionplus": "Lion+", "htmuon": "HTMuon", "muonh": "MuonH", "kronh": "Kron-PSGD + Hyperball"}
ORDER = ("sgdm", "adamw", "graft", "adamh", "lionplus", "htmuon", "muonh", "kronh")
PALETTE = {"kronh":"#167263","muonh":"#187099","adamh":"#4a6a98",
           "adamw":"#8e6823","lionplus":"#b64431","graft":"#79559c",
           "htmuon":"#945333","sgdm":"#485564"}
AXLABEL = r"Confidence-weighted $k/N$ mean layer $\alpha$"
NSEEDS = 5
SPLITS = ("validation", "test", "train")
CMAP = ListedColormap(plt.cm.viridis(np.linspace(.15,.85,256)))
NORM = LogNorm(500, 20000)
plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":10.5,"axes.spines.top":False,
                     "axes.spines.right":False, "axes.edgecolor":"#818b90","axes.labelcolor":"#22333b",
                     "xtick.color":"#394951","ytick.color":"#394951","text.color":"#162832",
                     "pdf.fonttype":42,"savefig.facecolor":"white"})


def summarize(data):
    stats = []
    for (arm, step), group in data.groupby(["arm","step"], sort=False):
        for split in SPLITS:
            ppl = split + "_ppl"
            measured = group.dropna(subset=[ppl,"alpha"])
            if len(measured) == NSEEDS:
                stats.append(dict(arm=arm,step=step,split=split,n=NSEEDS,
                                  alpha=measured.alpha.mean(), alpha_sd=measured.alpha.std(),
                                  ppl=measured[ppl].mean(), ppl_sd=measured[ppl].std()))
    return pd.DataFrame(stats)


def make_endpoint(stats):
    fig, ax = plt.subplots(figsize=(10.0,5.9))
    fig.subplots_adjust(left=.115,right=.972,bottom=.17,top=.81)
    fig.text(.115,.94,"Test perplexity at 20,000 updates",fontsize=21,weight="bold",va="center")
    fig.text(.115,.876,"Tiny Shakespeare   ·   8 optimizers   ·   5 matched seeds per optimizer",fontsize=11,color="#4a5860")
    ends = stats.query("step == 20000 and split == 'test'").set_index("arm")
    label_at = {"kronh":(3.57,4.765),"muonh":(4.7,4.86),"lionplus":(1.43,5.14),
                "adamw":(2.89,5.000),"adamh":(1.69,4.899),"graft":(2.88,5.214),
                "htmuon":(4.80,5.269),"sgdm":(2.05,5.477)}
    for arm,r in ends.iterrows():
        color=PALETTE[arm]
        ax.errorbar(r.alpha,r.ppl,xerr=r.alpha_sd,yerr=r.ppl_sd,color=color,
                    fmt="o",ms=6.5,capsize=3,elinewidth=1.3,markeredgecolor="white",markeredgewidth=.7,zorder=3)
        ax.annotate(LABEL[arm],(r.alpha,r.ppl),xytext=label_at[arm],va="center",fontsize=10.5,
                    color=color,fontweight="semibold",
                    arrowprops=dict(arrowstyle="-",color=color,lw=.75,shrinkA=2,shrinkB=6))
    ax.set_xlim(1.24,5.73); ax.set_ylim(4.72,5.55)
    ax.axvline(2,c="#71818a",ls="--",lw=.9,zorder=0)
    ax.xaxis.set_major_locator(MultipleLocator(.5))
    ax.yaxis.set_major_locator(MultipleLocator(.1))
    ax.grid(axis="y",c="#dbe1e3",lw=.65,zorder=0)
    ax.set(xlabel=AXLABEL,ylabel="Test perplexity (per character)")
    fig.text(.115,.035,"Whiskers show ±1 sample SD across seeds on both axes.",fontsize=9.5,color="#52616a")
    return fig


def draw_validation_overlay(stats):
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 5.8))
    fig.subplots_adjust(left=.085,right=.98,top=.72,bottom=.21,wspace=.22)
    fig.text(.085,.94,"Validation perplexity across eight optimizers",fontsize=20,weight="bold",va="center")
    fig.text(.085,.876,"Tiny Shakespeare   ·   mean across five matched seeds at each checkpoint",
             fontsize=11,color="#52616a")
    vals=stats[(stats.split=="validation")&(stats.step>0)]
    markers={"sgdm":"s","adamw":"v","graft":"^","adamh":"P","lionplus":"o","htmuon":"X","kronh":"D","muonh":"h"}
    for ax, low, title in zip(axes,(500,10000),("500–20,000 updates","10,000–20,000 updates")):
        for arm in ORDER:
            g=vals[(vals.arm==arm)&(vals.step>=low)].sort_values("step")
            ax.plot(g.alpha,g.ppl,lw=1.45,color=PALETTE[arm],alpha=.90)
            ax.scatter(g.alpha.iloc[-1],g.ppl.iloc[-1],s=40,color=PALETTE[arm],marker=markers[arm],
                       edgecolor="white",linewidths=.5,zorder=3)
        ax.set_title(title,loc="left",fontsize=12,fontweight="bold")
        ax.set_xlim(1.32,5.9)
        ax.axvline(2,lw=.9,ls="--",c="#849196")
        ax.set_axisbelow(True);ax.grid(axis="y",lw=.65,c="#dbe1e3")
        ax.set_xlabel(AXLABEL,fontsize=10)
    axes[0].set_ylabel("Validation perplexity (per character)")
    handles=[plt.Line2D([],[],lw=1.6,color=PALETTE[a],marker=markers[a],ms=5,label=LABEL[a]) for a in ORDER]
    fig.legend(handles=handles,loc="lower center",bbox_to_anchor=(.52,.035),ncol=4,frameon=False,fontsize=9.5)
    fig.text(.085,.794,"Each line follows training in step order. Markers identify the final checkpoint.",
             fontsize=9.7,color="#52616a")
    return fig


def draw_panels(stats,split):
    display={"validation":"Validation","test":"Test","train":"Training"}[split]
    fig,axes=plt.subplots(4,2,figsize=(9.15,10.1),sharex=True,sharey=True)
    fig.subplots_adjust(left=.095,right=.973,top=.845,bottom=.105,hspace=.48,wspace=.13)
    fig.text(.095,.965,f"{display} perplexity vs. mean layer α",fontsize=20,weight="bold",va="center")
    fig.text(.095,.927,"Tiny Shakespeare   ·   5 matched seeds   ·   500 to 20,000 updates",fontsize=10.5,color="#52616a")
    scale=fig.add_axes([.55,.894,.39,.0095])
    cb=fig.colorbar(ScalarMappable(norm=NORM,cmap=CMAP),cax=scale,orientation="horizontal")
    cb.set_ticks([500,2000,5000,10000,20000],labels=["500","2k","5k","10k","20k"])
    cb.minorticks_off();cb.ax.tick_params(labelsize=8,pad=1,length=2);cb.outline.set_visible(False)
    fig.text(.095,.89,"Color shows training update",fontsize=9.5,color="#52616a")
    data=stats[(stats.step>0)&(stats.split==split)]
    all_trained=stats[stats.step>0]
    xlow=.2*np.floor((all_trained.alpha-all_trained.alpha_sd).min()/.2) - .05
    xhigh=.2*np.ceil((all_trained.alpha+all_trained.alpha_sd).max()/.2) + .10
    ymin=np.floor((data.ppl-data.ppl_sd).min()*2)/2-.1
    ymax=np.ceil((data.ppl+data.ppl_sd).max()*2)/2+.12
    for ax,arm in zip(axes.ravel(),ORDER):
        armdata=data[data.arm==arm].sort_values("step")
        ax.set_title(LABEL[arm],loc="left",fontsize=11.3,fontweight="bold",pad=3)
        ax.axvline(2,color="#859198",lw=.8,ls="--")
        ax.grid(axis="y",color="#e0e6e8",lw=.6)
        ax.set_axisbelow(True)
        # Never bridge a missing measurement.
        for _, segment in armdata.groupby(armdata.step.diff().ne(500).cumsum()):
            ax.plot(segment.alpha,segment.ppl,color="#50636b",lw=.64,alpha=.6,zorder=1)
        for r in armdata.itertuples():
            color=CMAP(NORM(r.step))
            ax.errorbar(r.alpha,r.ppl,xerr=r.alpha_sd,yerr=r.ppl_sd,fmt="none",
                        ecolor=color,capsize=0,alpha=.48,elinewidth=.74,zorder=2)
            ax.scatter(r.alpha,r.ppl,c=[color],s=12,zorder=3,edgecolors="none")
        endpoint=armdata[armdata.step==20000]
        ax.scatter(endpoint.alpha,endpoint.ppl,s=30,facecolors="white",edgecolors="#122d35",
                   marker="D",linewidths=1.,zorder=4)
        ax.set_xlim(xlow,xhigh); ax.set_ylim(ymin,ymax)
        ax.xaxis.set_major_locator(MultipleLocator(1));ax.yaxis.set_major_locator(MaxNLocator(4,integer=True))
        ax.tick_params(labelsize=9,pad=2,length=3)
        if len(armdata)<40:
            ax.text(.98,.93,f"{len(armdata)} of 40 checkpoints",transform=ax.transAxes,ha="right",va="top",
                    fontsize=8.3,color="#56666d",bbox=dict(facecolor="white",edgecolor="none",pad=1.1))
    fig.supylabel("Perplexity (per character)",x=.023,y=.475,fontsize=11)
    fig.supxlabel(AXLABEL,y=.06,fontsize=11)
    fig.text(.095,.023,"Points require all five seeds. Whiskers show ±1 SD. Open diamonds mark 20,000 updates.",
             fontsize=9.4,color="#52616a")
    return fig


def run():
    data=pd.read_csv(HERE/"per_seed.csv")
    if data.duplicated(["arm","seed","step"]).any() or set(data.arm)!=set(ORDER):
        raise ValueError("Invalid seed table")
    expected_index=pd.MultiIndex.from_product([ORDER,range(1340,1345),range(0,20001,500)])
    if set(data.set_index(["arm","seed","step"]).index)!=set(expected_index) or data[["alpha","validation_ppl"]].isna().any().any():
        raise ValueError("Expected complete validation and spectral measurements")
    stats=summarize(data)
    stats.to_csv(HERE/"trajectory_summary.csv",index=False)
    with PdfPages(HERE/"Shakespeare-perplexity-vs-alpha.pdf") as pdf:
        figures=[("endpoint",make_endpoint(stats)),("validation-overlay",draw_validation_overlay(stats))]
        figures.extend((split,draw_panels(stats,split)) for split in SPLITS)
        for key,figure in figures:
            pdf.savefig(figure)
            figure.savefig(HERE/f"Shakespeare-{key}-perplexity-vs-alpha.png",dpi=170)
            plt.close(figure)

if __name__=="__main__":
    run()
