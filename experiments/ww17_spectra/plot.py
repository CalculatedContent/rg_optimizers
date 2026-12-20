"""Run python plot.py results to draw layer means from matrices.csv."""
import csv
from pathlib import Path
import sys
from statistics import mean, median, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

LABELS = {
    "transformer-muon": "Transformer++ 1B · Muon",
    "transformer-adamw": "Transformer++ 1B · AdamW",
    "gla-muon": "GLA 1B · Muon",
    "gla-adamw": "GLA 1B · AdamW",
    "pythia-410m": "Pythia 410M", "pythia-1p4b": "Pythia 1.4B",
    "pythia-6p9b": "Pythia 6.9B", "pythia-12b": "Pythia 12B",
    "qwen": "Qwen 2.5 7B", "olmo": "OLMo 2 7B",
    "moonlight": "Moonlight 16B · Muon",
    "ijepa": "I-JEPA H/14",
    "vjepal": "V-JEPA 2 L · encoder", "vjepal-pred": "V-JEPA 2 L · predictor",
    "vjepah": "V-JEPA 2 H · encoder", "vjepah-pred": "V-JEPA 2 H · predictor",
    "dinov2": "DINOv2 Large", "dit256": "DiT XL/2 · 256", "dit512": "DiT XL/2 · 512",
}


def plot(root):
    groups = {}
    with (root / "matrices.csv").open() as f:
        for r in csv.DictReader(f):
            if r['role'] not in ('K','Q'):
                continue
            component = r['key']
            if component in ("vjepal", "vjepah") and r['matrix'].startswith("predictor."):
                component += "-pred"
            groups.setdefault((component,r["role"]),[]).append(r)
    keys = [k for k in LABELS if (k, "Q") in groups]
    rows = {}
    for k in keys:
        for role in ("K","Q"):
            group = groups.get((k,role))
            if not group:
                continue
            sel = [r for r in group if r['paired']=="True"]
            shapes = sorted({(r['rows'],r['cols']) for r in group})
            rec = dict(key=group[0]['key'], component=LABELS[k], role=role,
                       shape=" / ".join(a+"x"+b for a,b in shapes),matrices=len(group),paired=len(sel))
            for method in ("ww","slope"):
                rec[method+'_ok'] = sum(r[method+'_status']=='ok' for r in group)
                a = [float(r[method+'_alpha']) for r in sel]
                rec[method+'_mean'] = mean(a) if a else None
                rec[method+'_sd'] = stdev(a) if len(a)>1 else None
                rec[method+'_median'] = median(a) if a else None
                rec[method+'_distance_to_two'] = mean(abs(v-2) for v in a) if a else None
            rows[k,role] = rec
    with (root/'kq.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(next(iter(rows.values()))))
        w.writeheader()
        w.writerows(rows.values())
    metrics = ("ww_mean","slope_mean")
    values = [float(r[m]) for (k, role),r in rows.items() for m in metrics
              if role in ('K','Q') and int(r['paired'])]
    if not values:
        raise ValueError("No eligible projections")
    limits = (max(1, min(min(values), 2) - .18), max(max(values), 2) + .18)
    ink = '#162e43'
    plt.rcParams.update({'font.size': 10.5, 'text.color': ink, 'svg.hashsalt': 'ww17',
                         'xtick.color': ink, 'ytick.color': ink, 'axes.labelcolor': ink})
    fig, axes = plt.subplots(1,2, figsize=(12.5, 2.65+.385*len(keys)))
    fig.subplots_adjust(left=.249, right=.93, top=.826, bottom=.17, wspace=.31)
    for j,(ax,role) in enumerate(zip(axes,['K','Q'])):
        ax.set_xlim(limits)
        ax.set_ylim(len(keys)-.5,-.5)
        ax.set_axisbelow(True)
        ax.xaxis.set_major_locator(MaxNLocator(6))
        ax.grid(axis="x", color="#dde5ea",linewidth=.65)
        ax.axvline(2, color="#7e8c99", linewidth=1.1, linestyle=":")
        ax.set_yticks(range(len(keys)), [LABELS[k] if j==0 else '' for k in keys])
        ax.set_xlabel("Mean power-law exponent α",labelpad=8)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=8)
        ax.set_title("Keys (K)" if not j else "Queries (Q)", loc="left",
                     color=ink, fontweight="bold",fontsize=13,pad=9)
        ax.text(1.105,1.021,"Paired",transform=ax.transAxes,fontsize=10,
                ha='right',color='#465d70',weight='bold')
        for y, k in enumerate(keys):
            if y%2==0:
                ax.axhspan(y-.5,y+.5,color='#f2f6f9',zorder=-2)
            r=rows.get((k, role))
            coverage=f"{r['paired']}/{r['matrices']}" if r else "—"
            ax.text(1.105,y,coverage,transform=ax.get_yaxis_transform(),
                    va='center',ha='right',fontsize=10,color='#41596b')
            if not r or not int(r["paired"]):
                ax.text(.5,y,'Latent KV factors' if k=='moonlight' and role=='K' else 'No eligible pairs',
                        transform=ax.get_yaxis_transform(),ha='center',va='center',color='#536674',fontsize=10)
                continue
            for m,dy,marker,col in zip(metrics,(-.14,.14),('s','o'),('#b64035','#0967af')):
                ax.scatter(float(r[m]),y+dy,s=49,marker=marker,color=col,
                           edgecolors='white',linewidth=.7,zorder=4)
    fig.text(.024,.939, "Key and query exponents across pretrained models", fontsize=19,weight="bold")
    fig.text(.025,.895, "Both estimates use the same eligible projections in each row.", fontsize=11)
    fig.text(.658,.895,"■  WWFit (MLE)", weight='bold',color='#b64035', fontsize=11)
    fig.text(.814,.895,"●  Slope MP", weight='bold',color='#0967af', fontsize=11)
    fig.text(.025,.049,"Paired counts show eligible / total. The dotted reference marks α = 2. "
             "Architecture, shape and training recipe vary by model.",fontsize=10,color='#455e74')
    fig.savefig(root/'kq.svg', metadata={'Date':None})
    plt.close(fig)


if __name__ == "__main__":
    plot(Path(sys.argv[1]))
