"""Rebuild the Shakespeare paper panels and the full three-rule comparison from seed data."""
from pathlib import Path
import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
KEY=["arm","seed","step"]
SEEDS=set(range(1340,1345))
BLOCK=["attn.c_attn","attn.c_proj","mlp.c_fc","mlp.c_proj"]
LAYERS=["transformer.wte.weight","transformer.wpe.weight"]+[f"transformer.h.{i}.{m}.weight" for i in range(4) for m in BLOCK]
FONT="#20272c"
GRAY="#72818c"
COLORS={"sgdm":"#176a7b","modified":"#864a27"}


def summarize(data,groups):
    cols=[k for k in ["alpha","test_ppl"] if k in data]
    g=data.groupby(groups)
    assert g.seed.nunique().eq(5).all() and g.size().eq(5).all()
    means=g[cols].mean()
    return means.join(g[cols].sem(),rsuffix="_sem").reset_index()


def aggregate(data,group):
    assert data.groupby(group).layer.nunique().eq(18).all() and data.groupby(group).size().eq(18).all()
    w=(data.k_retained/data.N)/(data.D+0.02)
    d=data.assign(w=w,wa=w*data.alpha).groupby(group)[["w","wa"]].sum()
    return (d.wa/d.w).rename("alpha").reset_index()


def make_plot(arm,best,points,layer,output):
    color=COLORS[arm]
    fig=plt.figure(figsize=(3.44,3.58))
    ax=fig.add_axes([.145,.585,.814,.290])
    bx=fig.add_axes([.145,.105,.814,.248])
    fig.text(.12,.945,{"sgdm":"SGD with momentum","modified":"Corrected AdamW"}[arm],
             fontsize=10.3,fontweight="bold",color=FONT,ha="left")
    fig.text(.12,.895,"Original layer fits" if arm=="sgdm" else "Fix-Fingers reconstruction",fontsize=7.5,color=GRAY)
    valid=points[points.arm==arm].sort_values("step")
    norm=Normalize(20000,100000);cmap=plt.get_cmap("viridis")
    ax.axvline(2,c="#708087",lw=.83,ls=(0,(3.5,3)),zorder=0)
    ax.plot(valid.alpha,valid.test_ppl,c="#b7c3c8",lw=.83,zorder=1)
    display=valid[(valid.step%10000==0)|(valid.step==best)] if arm=="sgdm" else valid
    for row in display.itertuples():
        ax.errorbar(row.alpha,row.test_ppl,xerr=row.alpha_sem,yerr=row.test_ppl_sem,elinewidth=.75,
                    capsize=2,capthick=.75,ecolor="#896347" if row.step==best else cmap(norm(row.step)),fmt="none",zorder=2)
    ax.scatter(valid.alpha,valid.test_ppl,c=valid.step,norm=norm,cmap=cmap,s=10 if arm=="sgdm" else 20,
               linewidths=.26,edgecolors="white",zorder=3)
    star=valid[valid.step==best].iloc[0]
    ax.scatter(star.alpha,star.test_ppl,s=88,facecolor="#f1a545",edgecolors="#6e4521",marker="*",linewidths=.8,zorder=4)
    ax.set_ylabel("Test perplexity",fontsize=8.2)
    ax.set_xlabel(r"Relative-tail mean $\bar{\alpha}_{\rm w}$",fontsize=8.1,labelpad=1.4)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4));ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
    if arm=="sgdm":
        ax.set_xlim(1.78,2.335);ax.set_xticks([1.8,1.9,2.0,2.1,2.2,2.3])
    else:
        ax.set_xlim(1.91,2.465);ax.set_xticks([2.0,2.1,2.2,2.3,2.4])
    fig.text(.12,.428,f"Layer exponents at {best//1000}k updates",fontsize=8.9,fontweight="bold",color=FONT)
    xx=np.r_[[0.,.9],np.concatenate([2.65+i*4.52+np.arange(4)*.89 for i in range(4)])]
    values=layer[(layer.arm==arm)&(layer.step==best)]
    for raw in ([True] if arm=="sgdm" else [True,False]):
        part=values[values["mode"].eq("off" if raw else "strict_six")].set_index("layer").loc[LAYERS]
        delta=0 if arm=="sgdm" else (-.16 if raw else .16)
        gray=(arm!="sgdm" and raw)
        bx.errorbar(xx+delta,part.alpha,yerr=part.alpha_sem,fmt="o",ms=2.8 if gray else 3.5,
                    color=GRAY if gray else color,markerfacecolor="white" if gray else color,
                    markeredgewidth=.68,capsize=1.4,lw=.65,zorder=2 if gray else 3)
    bx.axhline(2,ls=(0,(3.5,3)),color="#74858d",lw=.75)
    bx.set_xticks(xx,["T","P"]+["Q","A","I","O"]*4)
    for pos,label in zip([.45]+[2.65+i*4.52+1.34 for i in range(4)],["Emb.","1","2","3","4"]):
        bx.text(pos,-.236,label,transform=bx.get_xaxis_transform(),fontstyle="italic",ha="center",va="top",fontsize=6.55)
    for end in [1.75,6.38,10.90,15.42]:
        bx.axvline(end,color="#dce2e5",lw=.48,zorder=0)
    bx.set_ylabel(r"Layer $\hat\alpha$",fontsize=8.2)
    bx.set_xlim(-.65,19.65);bx.set_ylim(.65,9.65);bx.set_yticks([2,4,6,8])
    for a in [ax,bx]:
        a.grid(axis="y",color="#dce3e6",lw=.5);a.set_axisbelow(True)
        a.spines[["top","right"]].set_visible(False)
        a.spines[["bottom","left"]].set_color("#8c9ba3")
        a.tick_params(labelsize=7,width=.55,length=2,pad=2)
    bx.tick_params(axis="x",labelsize=6.75,length=0)
    if arm=="modified":
        bx.plot([],[],'o',color=GRAY,mfc="white",ms=3,label="Original")
        bx.plot([],[],'o',color=color,ms=3.3,label="Refit")
        bx.legend(loc="upper right",frameon=False,ncol=2,handlelength=1,columnspacing=.7,
                  handletextpad=.2,fontsize=6.6,borderaxespad=.1)
    fig.savefig(output/f"shakespeare_{arm}.pdf",metadata={"CreationDate":None,"ModDate":None})
    plt.close(fig)


def main(inputs,results,figures):
    results.mkdir(exist_ok=True,parents=True);figures.mkdir(exist_ok=True,parents=True)
    obs=pd.read_csv(inputs/"evaluations.csv.gz");fits=pd.read_csv(inputs/"layer_fits.csv.gz")
    assert set(fits.seed)==SEEDS and set(fits.layer)==set(LAYERS)
    assert not fits[KEY+["layer","mode"]].duplicated().any()
    obs["test_ppl"]=np.exp(obs.test_loss)
    ppl=obs.groupby(["arm","step"]).test_ppl.mean().reset_index()
    best=ppl.loc[ppl.groupby("arm").test_ppl.idxmin()].set_index("arm").step.to_dict()
    assert best=={"modified":20000,"native":20000,"sgdm":33000}
    seeds=aggregate(fits,KEY+["mode"]).merge(obs,on=KEY,validate="many_to_one")
    raw=seeds.query("mode=='off'")
    np.testing.assert_allclose(raw.alpha,raw.original_weighted_alpha,rtol=5e-8)
    sel=(seeds.arm.eq("sgdm")&seeds["mode"].eq("off"))|(seeds.arm.eq("modified")&seeds["mode"].eq("strict_six"))
    plotdata=seeds[sel].copy()
    val=summarize(plotdata,["arm","step"])
    assert (val.groupby("arm").size().to_dict()=={"modified":7,"sgdm":161})
    at=fits[fits.step==fits.arm.map(best)].copy()
    raw=at.query("mode=='off'").set_index(KEY+["layer"])
    strict=at.query("mode=='strict_six'").set_index(KEY+["layer"])
    assert strict.index.is_unique and raw.index.equals(strict.index)
    parts=[]
    for rule,t in [("raw",raw),("raw_above_6",pd.concat([strict[raw.alpha.gt(6)],raw[raw.alpha.le(6)]])),("all_eligible",strict)]:
        parts.append(aggregate(t.reset_index(),KEY).assign(rule=rule))
    table_seeds=pd.concat(parts).sort_values(KEY+["rule"])
    table=summarize(table_seeds,["arm","step","rule"])
    assert (len(table)==9 and len(table_seeds)==45)
    layers=summarize(at,["arm","step","mode","layer"])
    for stem,d in [("trajectory_seeds",plotdata),("trajectory_means",val),("rule_seeds",table_seeds),("rule_means",table),("layer_means",layers)]:
        d.to_csv(results/f"{stem}.csv",index=False,float_format="%.12g")
    plt.rcParams.update({"font.family":"DejaVu Sans","pdf.fonttype":42,"mathtext.fontset":"dejavusans",
                         "axes.labelcolor":FONT,"axes.linewidth":.65,"xtick.color":"#37454e","ytick.color":"#37454e"})
    for arm in ["sgdm","modified"]:make_plot(arm,best[arm],val,layers,figures)
    print(table.to_string(index=False))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input",type=Path,default=HERE/"data")
    cli.add_argument("--results",type=Path,default=HERE/"results")
    cli.add_argument("--figures",type=Path,default=HERE.parent/"optimizer_images")
    a=cli.parse_args();main(a.input,a.results,a.figures)
