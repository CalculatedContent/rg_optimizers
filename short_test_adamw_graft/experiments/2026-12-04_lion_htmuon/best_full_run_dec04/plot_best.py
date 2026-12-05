"""Draw the three Tiny Shakespeare full-run minimum-perplexity comparisons."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import MaxNLocator
import pandas as pd

folder=Path(__file__).resolve().parent
selected=pd.read_csv(folder/'Shakespeare-selected-checkpoints.csv').query("selection=='minimum'")
summary=pd.read_csv(folder/'Shakespeare-best-and-near-two.csv').query("selection=='minimum'")
style={'Kron-PSGD+H':('#00776f','D'),'MuonH':('#3c579e','h'),'HTMuon':('#227cae','P'),
       'AdamH':('#896424','s'),'AdamW':('#7550a1','o'),'Lion+':('#c45230','v'),
       'Modified AdamW':('#556678','^'),'SGDM':('#427344','X')}
title={'train':'training','validation':'validation','test':'test'}
ink='#233943'; muted='#536874'
plt.rcParams.update({'font.family':'DejaVu Sans','text.color':ink,'axes.labelcolor':ink,'axes.edgecolor':'#97a9b0',
'axes.spines.top':False,'axes.spines.right':False,'xtick.color':muted,'ytick.color':muted,'pdf.fonttype':42})
def panel(split):
    g=summary[summary.split==split].set_index('optimizer').sort_values('mean_perplexity')
    points=selected[selected.split==split]
    fig=plt.figure(figsize=(7.05,7.1),facecolor='white')
    fig.text(.105,.944,f'Best {title[split]} perplexity',weight='bold',fontsize=22)
    fig.text(.105,.899,'Tiny Shakespeare  ·  8 optimizers  ·  5 matched seeds',fontsize=11.6,color=muted)
    ax=fig.add_axes([.115,.410,.824,.419]);ax.set_axisbelow(True);ax.grid(axis='y',color='#dce5e8',lw=.7)
    ax.axvline(2,color='#819496',lw=.9,ls='--')
    for arm,row in g.iterrows():
        color,marker=style[arm];ss=points[points.optimizer==arm]
        ax.scatter(ss.alpha,ss.perplexity,s=23,marker=marker,facecolors='none',edgecolors=color,linewidth=.8,alpha=.62,zorder=2)
        ax.errorbar(row.mean_alpha,row.mean_perplexity,xerr=row.alpha_ci95,yerr=row.perplexity_ci95,
                    fmt='none',ecolor=color,elinewidth=1.4,capsize=3.2,capthick=1.1,zorder=3)
        ax.scatter(row.mean_alpha,row.mean_perplexity,marker=marker,s=76,edgecolor='white',linewidth=.65,facecolor=color,zorder=4)
    xlo=min(2,points.alpha.min(),(g.mean_alpha-g.alpha_ci95).min());xhi=max(points.alpha.max(),(g.mean_alpha+g.alpha_ci95).max())
    ylo=min(points.perplexity.min(),(g.mean_perplexity-g.perplexity_ci95).min());yhi=max(points.perplexity.max(),(g.mean_perplexity+g.perplexity_ci95).max())
    ax.set_xlim(xlo-.055*(xhi-xlo),xhi+.055*(xhi-xlo));ax.set_ylim(ylo-.09*(yhi-ylo),yhi+.09*(yhi-ylo))
    ax.xaxis.set_major_locator(MaxNLocator(6));ax.yaxis.set_major_locator(MaxNLocator(6))
    ax.tick_params(labelsize=10,length=3);ax.set_xlabel('Confidence-weighted k/M mean layer α',fontsize=11.5)
    ax.set_ylabel(title[split].capitalize()+' perplexity',fontsize=11.4)
    fig.text(.105,.303,'Optimizer',color=muted,fontsize=9.6);fig.text(.326,.303,'PPL ± 95% CI',color=muted,fontsize=9.6)
    fig.text(.550,.303,'Optimizer',color=muted,fontsize=9.6);fig.text(.770,.303,'PPL ± 95% CI',color=muted,fontsize=9.6)
    for i,(arm,r) in enumerate(g.iterrows()):
        col,ii=divmod(i,4);left=[.105,.550][col];y=.263-.042*ii
        c,m=style[arm];fig.add_artist(plt.Line2D([left],[y+.0065],marker=m,markerfacecolor=c,markeredgecolor=c,
             linestyle='',markersize=6.7,transform=fig.transFigure));fig.text(left+.022,y,arm,fontsize=9.8)
        fig.text(left+.221,y,f'{r.mean_perplexity:.3f} ± {r.perplexity_ci95:.3f}',fontsize=10.0,weight='bold' if i==0 else 'normal')
    fig.text(.105,.075,"Open symbols show each seed’s minimum. Filled symbols show five-seed means.",fontsize=9.35,color=muted)
    fig.text(.105,.045,"Bars are pointwise 95% t intervals across seeds on both axes. Dashed line marks α = 2.",fontsize=8.9,color=muted)
    return fig
with PdfPages(folder/'Shakespeare-best-perplexities.pdf') as pdf:
    for split in ['test','validation','train']:
        fig=panel(split);fig.savefig(folder/f'Shakespeare-best-{title[split]}.png',dpi=195);pdf.savefig(fig);plt.close(fig)
