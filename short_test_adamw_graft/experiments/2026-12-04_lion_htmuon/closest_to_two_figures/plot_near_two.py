"""Plot split perplexity at each seed's closest recorded spectral mean to two."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import MultipleLocator
from scipy.stats import t

out=Path(__file__).resolve().parent
data=pd.read_csv(out/'Shakespeare-nearest-alpha-seeds.csv')
display={'test':'Test','validation':'Validation','train':'Training'}
styles={'Lion+':('#ab4027','v'), 'HTMuon':('#306889','P'), 'AdamW':('#725493','o'),
        'AdamH':('#85602c','s'), 'SGDM':('#38664c','X'), 'Modified AdamW':('#6b5366','^'),
        'Kron-PSGD+H':('#007a77','D'), 'MuonH':('#3e5396','h'), 'SGDM, ≥20k':('#203e31','*')}
places={'test':{'AdamH':(2.13,4.88),'SGDM, ≥20k':(2.13,5.48),'SGDM':(2.13,6.25),
                'Lion+':(2.13,7.85),'Kron-PSGD+H':(2.73,5.30),'HTMuon':(3.55,7.60),'MuonH':(3.55,9.03)},
        'validation':{'AdamH':(1.66,3.96),'SGDM, ≥20k':(2.12,3.82),'AdamW':(2.21,4.67),
                      'SGDM':(2.23,5.31),'Modified AdamW':(2.20,6.10),'Lion+':(2.13,7.76),
                      'Kron-PSGD+H':(2.75,4.64),'HTMuon':(3.55,7.41),'MuonH':(3.55,8.99)},
        'train':{'AdamH':(2.13,3.86),'Lion+':(2.13,7.29),'Kron-PSGD+H':(2.73,4.12),
                 'HTMuon':(3.55,7.05),'MuonH':(3.55,8.55)}}
missing={'test':'Test scores unavailable at the selected AdamW and modified AdamW checkpoints.',
         'validation':'All eight optimizers have validation scores at their selected checkpoints.',
         'train':'Full-training scores unavailable at the selected SGDM and both AdamW checkpoints.'}
plt.rcParams.update({'font.family':'DejaVu Sans','text.color':'#203941','axes.labelcolor':'#203941',
                     'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#a1b0b8',
                     'xtick.color':'#4d626b','ytick.color':'#4d626b','pdf.fonttype':42})
def make(split):
    d=data[data.split==split].dropna(subset=['perplexity']).copy()
    d['series']=np.where(d.selection=='closest_alpha_to_2_from_20000','SGDM, ≥20k',d.optimizer)
    assert set(d.series)==set(places[split])
    fig=plt.figure(figsize=(7.55,5.40),facecolor='white')
    fig.text(.098,.924,f'{display[split]} perplexity at the closest α to 2',fontsize=19.6,weight='bold')
    fig.text(.099,.865,'Tiny Shakespeare  ·  One checkpoint per seed  ·  Five matched seeds',fontsize=11,color='#4b6169')
    ax=fig.add_axes([.10,.260,.86,.53])
    ax.set_axisbelow(True);ax.grid(axis='y',color='#e0e7e9',lw=.72)
    ax.axvline(2,color='#829698',ls=(0,(3,3)),lw=1,zorder=0)
    for label,coords in places[split].items():
        g=d[d.series==label];assert len(g)==g.seed.nunique()==5
        c,marker=styles[label];means=g[['alpha','perplexity']].mean()
        dx,dy=g[['alpha','perplexity']].sem()*t.ppf(.975,len(g)-1)
        ax.scatter(g.alpha,g.perplexity,marker=marker,s=19,linewidths=.55,
                   edgecolors=c,facecolors=c,alpha=.20,zorder=1)
        ax.errorbar(means.alpha,means.perplexity,xerr=dx,yerr=dy,fmt='none',ecolor=c,
                    lw=1.4,elinewidth=1.3,capthick=1.1,capsize=3.3,zorder=2)
        ax.scatter(means.alpha,means.perplexity,s=125 if label=='SGDM, ≥20k' else 65,marker=marker,
                   facecolors=c,edgecolors='white',linewidth=.5,zorder=4)
        ax.annotate(label,(means.alpha,means.perplexity),xytext=coords,va='center',ha='left',
                    color=c,weight='bold',fontsize=9.25,zorder=5,
                    arrowprops={'arrowstyle':'-','color':c,'lw':.7,'shrinkA':1.8,'shrinkB':5})
    ax.set_xlim(1.58,3.90);ax.set_ylim(2.85,11.65)
    ax.set_xticks([1.6,2.,2.4,2.8,3.2,3.6]);ax.set_yticks([3,5,7,9,11])
    ax.tick_params(length=3,labelsize=9.5)
    ax.set_xlabel('Confidence-weighted k/M mean layer α',fontsize=11)
    ax.set_ylabel(f'{display[split]} perplexity',fontsize=11)
    fig.text(.099,.136,'Large markers show means. Bars show 95% t intervals on both axes. Faint points show seeds.',fontsize=9.25,color='#4b6169')
    if split!='train':
        fig.text(.099,.094,'The star shows SGDM when the search starts at 20,000 steps.',fontsize=9.25,color='#4b6169')
    fig.text(.099,.052,missing[split],fontsize=9.25,color='#4b6169')
    return fig
with PdfPages(out/'Shakespeare-closest-alpha-to-two.pdf') as pdf:
    for split in ['test','validation','train']:
        f=make(split);pdf.savefig(f);f.savefig(out/f'Shakespeare-closest-alpha-{display[split].lower()}.png',dpi=190);plt.close(f)
