"""Draw separate per-optimizer contribution pages from the checked per-seed attribution tables."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
NAMES={'modified_20k':('Modified AdamW','20,000'),'native_20k':('Native AdamW','20,000'),
       'sgdm_33k':('SGDM','33,000'),'sgdm_20k':('SGDM','20,000')}
SEEDS=list(range(1340,1345))
COLORS=['#3C7AA6','#C26A36','#267D64','#B24B79','#7560AC']
INK='#172E3B'; MUTED='#47626C'


def draw(data,totals,cohort):
    d=data[(data.source==cohort)&data.comparison.eq('raw_to_strict')]
    t=totals[(totals.source==cohort)&totals.comparison.eq('raw_to_strict')]
    name,step=NAMES[cohort]
    labels=['Token embedding','Position embedding']+[f'B{i} {s}' for i in range(1,5) for s in ['QKV','Attention output','MLP expansion','MLP output']]
    fig,axes=plt.subplots(1,2,figsize=(8.15,9.2),sharey=True,gridspec_kw={'width_ratios':[1,1]})
    fig.subplots_adjust(left=.244,right=.97,bottom=.14,top=.786,wspace=.14)
    fig.text(.053,.945,f'{name} at {step} updates',fontsize=23,weight='bold',color=INK)
    v=t.final_mean.mean();se=t.final_mean.sem()
    fig.text(.053,.907,f'Model α after clipping: {v:.3f} ± {se:.3f} across five seeds',fontsize=13,color=MUTED)
    legend=[Line2D([],[],linestyle='',marker='o',markersize=5,color=c,label=str(seed)) for c,seed in zip(COLORS,SEEDS)]
    legend.append(Line2D([],[],linestyle='',marker='D',markersize=5,mec=INK,mfc='white',label='Seed mean'))
    fig.legend(handles=legend,loc='upper left',bbox_to_anchor=(.047,.887),frameon=False,
               ncol=6,fontsize=9.7,handlelength=1.0,handletextpad=.35,columnspacing=1.25)
    axrows=np.arange(len(labels))[::-1]
    for ax,col,title,limits,ticks in zip(axes,['final_term','net'],
               ['Contribution to final ᾱ − 2','Change from raw fit'],
               [(-.112,.112),(-.225,.123)],[[-.10,-.05,0,.05,.10],[-.2,-.1,0,.1]]):
        ax.set_title(title,fontsize=13,weight='bold',color=INK,pad=10)
        for stripe in [(3.5,7.5),(11.5,15.5)]:
            ax.axhspan(*stripe,color='#F0F5F4',zorder=0)
        for y in [15.5,11.5,7.5,3.5]:
            ax.axhline(y,color='#CCD9D7',lw=.6,zorder=.5)
        for seed,color,offset in zip(SEEDS,COLORS,np.linspace(.27,-.27,5)):
            group=d[d.seed.eq(seed)].set_index('label').loc[labels]
            ax.scatter(group[col],axrows+offset,s=17,c=color,edgecolors='white',linewidths=.35,zorder=3)
        mean=d.groupby('label')[col].mean().loc[labels]
        ax.scatter(mean,axrows,s=23,c='white',edgecolors=INK,linewidths=1.,marker='D',zorder=4)
        ax.axvline(0.,color='#536C72',lw=1.2,zorder=2)
        ax.grid(axis='x',color='#DAE2E2',lw=.6,zorder=.5)
        ax.set(xlim=limits,ylim=(-.6,17.57),xticks=ticks,yticks=axrows,yticklabels=labels)
        ax.tick_params(axis='both',length=0,labelsize=10.15,colors=INK,pad=6)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda z,_:'0' if abs(z)<1e-10 else f'{z:+.2f}'.rstrip('0')))
        for sp in ax.spines.values():sp.set_visible(False)
    fig.text(.053,.074,'Left: normalized weight × (layer α − 2). The 18 terms sum to model α − 2.',
             fontsize=10.0,color=MUTED)
    fig.text(.053,.048,'Right: each layer’s change in that term when the fit and its weight are recalculated.',
             fontsize=10.0,color=MUTED)
    return fig


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--dir',type=Path,default=ROOT)
    root=ap.parse_args().dir
    d=pd.read_csv(root/'layer_attribution_by_seed.csv');t=pd.read_csv(root/'model_attribution_by_seed.csv')
    plt.rcParams.update({'pdf.fonttype':42,'font.family':'DejaVu Sans'})
    with PdfPages(root/'layer_contributions.pdf',metadata={'Title':'Layer contributions to Shakespeare model alpha',
                                                          'CreationDate':None,'ModDate':None}) as pdf:
        for cohort in NAMES:
            fig=draw(d,t,cohort)
            pdf.savefig(fig);fig.savefig(root/f'layer_contributions_{cohort}.png',dpi=190)
            plt.close(fig)


if __name__=='__main__':
    main()
