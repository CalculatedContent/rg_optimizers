"""Build the three-page Shakespeare technical note from the included tables and figure."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle

HERE=Path(__file__).resolve().parent
INK="#163748"
TEXT="#3e5868"
TEAL="#087b6b"
COPPER="#9d502e"
RULE="#cfdbdf"


def words(f,x,y,s,sz=10.3,bold=False,col=INK,**kw):
    return f.text(x,y,s,fontsize=sz,color=col,weight="bold" if bold else "normal",
                  va="top",**kw)


def para(f,y,lines,size=10.5):
    for i,line in enumerate(lines):
        words(f,.071,y-i*.029,line,size,col=TEXT)


def base(n,tag):
    f=plt.figure(figsize=(6.1,8.75))
    words(f,.071,.966,"TINY SHAKESPEARE GPT",8.6,True,col=TEAL)
    words(f,.932,.966,tag,8.9,col=TEXT,ha="right")
    f.add_artist(Rectangle((.070,.934),.862,.0014,transform=f.transFigure,facecolor=RULE))
    f.add_artist(Rectangle((.070,.056),.862,.0013,transform=f.transFigure,facecolor=RULE))
    words(f,.071,.042,"± denotes one standard error across five seeds",8.2,col=TEXT)
    source=("https://github.com/CalculatedContent/rg_optimizers/tree/"
            "b96d39e277370743ed542049ff1f0e29522230ad/experiments/relative_tail_paper/"
            "shakespeare_clip_xmax6/trajectories")
    words(f,.830,.042,"Archived fits",8.1,col=TEAL,ha="right",url=source)
    words(f,.931,.042,f"{n} / 3",8.2,col=TEXT,ha="right")
    return f


def table(f,xs,y,labels,rows,dy=.041,highlight=None):
    for x,lab in zip(xs,labels):
        words(f,x,y,lab,9.15,True,col=TEXT)
    f.add_artist(Rectangle((xs[0],y-.026),.862,.0015,transform=f.transFigure,facecolor=RULE))
    for i,row in enumerate(rows):
        yp=y-dy*(i+1)
        if i==highlight:
            f.add_artist(Rectangle((xs[0]-.009,yp-.021),.862,.031,transform=f.transFigure,
                                   facecolor="#eaf5f2",zorder=.5))
        for x,value in zip(xs,row):
            words(f,x,yp,str(value),10.1,i==highlight,col=TEAL if i==highlight else INK)


def first(root):
    f=base(1,"Model average")
    ranges=pd.read_csv(root/"support/range_controls.csv")
    r=ranges[(ranges.arm=="modified")&(ranges.step==20000)].set_index("method")
    ab=pd.read_csv(root/"weights/above_below.csv")
    ab=ab[ab.cohort.eq("modified_20k")].set_index("mode")
    off,strict=ab.loc["off"],ab.loc["strict_six"]
    for row in (off,strict):
        assert np.isclose(2+row.contribution_above_mean+row.contribution_below_mean,row.model_alpha_mean)
    words(f,.069,.899,"Why the average lands near two",19.5,True)
    para(f,.837,[
        "At 20,000 updates, clipping moves the model average from 2.520",
        "to 1.977 ± 0.021. Layers above and below two nearly cancel.",
        "The fitting rule can trim up to six top eigenvalues per matrix."])
    words(f,.071,.737,"How the 18 matrices add up",12.7,True)
    words(f,.071,.690,r"$\bar{\alpha}-2=\sum_i p_i(\alpha_i-2),\qquad p_i\propto (k_i/N_i)/(D_i+0.02)$",12.1)
    para(f,.628,[
        "Each layer fits k of N eigenvalues. A larger fraction or a smaller",
        "Kolmogorov–Smirnov distance D raises its weight. Within each",
        "seed the weights sum to one. The table averages across seeds."],9.9)
    rows=[]
    for regime,lab in [(off,"Raw"),(strict,"Clipped")]:
        rows.append((lab,f"{regime.contribution_above_mean:+.3f}",
                    f"{regime.contribution_below_mean:+.3f}",
                    f"{regime.model_alpha_mean:.3f}"))
    table(f,[.071,.319,.554,.765],.514,["Fit","Above 2","Below 2","Model α"],rows,
          dy=.040,highlight=1)
    words(f,.071,.360,"Changing the lower cutoff accounts for the shift",12.45,True)
    controls=[("Original","Intact","original_intact"),("Original","Trimmed","original_trimmed"),
              ("Refitted","Restored","clipped_intact"),("Refitted","Trimmed","clipped_trimmed")]
    rows=[(lower,upper,f"{r.loc[key,'alpha']:.3f} ± {r.loc[key,'sem']:.3f}") for lower,upper,key in controls]
    table(f,[.071,.397,.672],.308,["Lower cutoff","Top eigenvalues","Model α ± SE"],rows,dy=.034,highlight=3)
    att=pd.read_csv(root/"weights/model_attribution.csv")
    shift=att[(att.comparison=="raw_to_strict")&(att.source=="modified_20k")].iloc[0]
    old=off.model_alpha_mean+shift.fixed_initial_weights_exponent_mean
    para(f,.142,["Each control recomputes the weights over its fitted range.",
                 f"With the raw weights held fixed, the clipped exponents give {old:.3f}.",
                 "Updating the weights then lowers the model average to 1.977."],9.55)
    return f


def second(root):
    f=base(2,"Spectral evidence")
    im=plt.imread(root/"figures/empirical_spectra.png")
    # The supplied illustration includes its title, axes, legends and full caption.
    ax=f.add_axes([.04,.236,.92,.693]);ax.imshow(im);ax.axis("off")
    g=pd.read_csv(root/"ks/group_ks.csv")
    row=g[(g.arm=="modified")&(g.step==20000)&(g.subset=="changed")].iloc[0]
    m=pd.read_csv(root/"gaps/modified20k_boundary_pairs.csv")
    sgdm=m[(m.arm=="sgdm")&(m.step==20000)]
    mod=m[m.arm.eq("modified")]
    words(f,.071,.216,"The wider fit gives a larger KS distance",12.6,True)
    para(f,.170,[
        f"All {int(row.n)} changed modified AdamW fits increase D (median {row.raw_D_median:.3f} to {row.strict_D_median:.3f}).",
        "The smallest removed eigenvalue never reaches twice the largest",
        f"retained eigenvalue. Only {sgdm.paired_log_ratio.gt(0).sum()} of {len(sgdm)} gap ratios exceed SGDM at",
        "the same seed, layer, rank and training step."],9.9)
    return f


def third(root,personal_path):
    f=base(3,"Training history")
    ci=pd.read_csv(root/"time/paired_comparisons.csv").set_index(["comparison","measure"])
    co=pd.read_csv(root/"time/cohort_summary.csv")
    co=co[co["mode"].eq("strict_six") & co.arm.eq("modified")].set_index("case")
    words(f,.069,.899,"Near two spans several checkpoints",18.8,True)
    para(f,.835,["The five-seed mean test perplexity reaches its minimum at 20k",
                 "within the published 20k–100k window. The curve is flat near",
                 "that boundary. Clipping refits the saved weights after training."],10.2)
    cases=[("2k","fixed_2000"),("Validation-best¹","validation_selected_0_to_20k"),
           ("20k","fixed_20000"),("20.5k","fixed_20500"),("21k","fixed_21000")]
    def row(name,key):
        p=co.loc[key]
        return (name,f"{p.alpha:.3f} ± {p.alpha_sem:.3f}",f"{p.test_ppl:.3f} ± {p.test_ppl_sem:.3f}")
    rows=[row(name,key) for name,key in cases]
    personal=pd.read_csv(personal_path) if personal_path else None
    if personal is not None:
        assert len(personal)==personal.seed.nunique()==5
        rows.append(("Per-seed test min²",f"{personal.strict_alpha.mean():.3f} ± {personal.strict_alpha.sem():.3f}",
                     f"{personal.test_ppl.mean():.3f} ± {personal.test_ppl.sem():.3f}"))
    rows.append(row("100k","fixed_100000"))
    table(f,[.071,.415,.704],.692,["Selection","Clipped α ± SE","Test PPL ± SE"],rows,dy=.037,highlight=2)
    para(f,.383,["¹ Each seed uses its lowest validation loss through 20k (15.5k–20k).",
                 "² Each seed uses its lowest test perplexity from 20k to 100k."],9.2)
    words(f,.071,.277,"The choice of checkpoint matters",12.4,True)
    d=ci.loc["fixed_21000","test_ppl"];v=ci.loc["validation_selected_0_to_20k","test_ppl"]
    lines=[f"At 21k, α is closer to two than at 20k. Test PPL changes by",
           f"{d.mean_difference:+.4f} ± {d['sem']:.4f} in paired seeds. Validation-based selection",
           f"lowers test PPL by {abs(v.mean_difference):.4f} ± {v['sem']:.4f} relative to 20k."]
    if personal is not None:
        n=int((personal.delta_abs_alpha_minus_two<0).sum())
        delta=personal.delta_test_ppl
        lines+= [f"At their own test minima, test PPL falls by {abs(delta.mean()):.4f} ± {delta.sem():.4f}.",
                 f"At those checkpoints, {n} of five clipped exponents move closer to two."]
    lines.append("By 100k, both measures have risen in all five runs.")
    para(f,.231,lines,9.9)
    return f


def main():
    pa=argparse.ArgumentParser(description=__doc__)
    pa.add_argument("--root",type=Path,default=HERE)
    pa.add_argument("--output",type=Path,default=HERE/"why_modified_20k.pdf")
    pa.add_argument("--personal-minima",type=Path,help="Path to the verified five-seed minima table")
    a=pa.parse_args()
    personal=a.personal_minima
    if personal is None:
        found=list(a.root.rglob("personal_minima.csv"))
        if len(found)!=1:
            raise ValueError("Supply the verified personal_minima.csv table with --personal-minima")
        personal=found[0]
    plt.rcParams.update({"font.family":"DejaVu Sans","pdf.fonttype":42,"mathtext.fontset":"dejavusans"})
    meta={"Title":"Why the modified AdamW average lands near two", "CreationDate":None,"ModDate":None}
    with PdfPages(a.output,metadata=meta) as pdf:
        for fig in [first(a.root),second(a.root),third(a.root,personal)]:
            pdf.savefig(fig);plt.close(fig)


if __name__=="__main__":
    main()
