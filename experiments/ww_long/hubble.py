"""Display all sampled Hubble checkpoints. Labels are calculated from the unrounded tables."""
import sys
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator,FixedFormatter,NullLocator

def main(path):
    d=Path(path)
    z=pd.read_csv(d/'means.csv')
    z=z[(z.estimator=='slope_mp')&(z.method=='erwam')&z.model.str.startswith('hubble')]
    ink='#172f43'; mid='#445c71'
    fig,axes=plt.subplots(2,3,figsize=(12.1,7.1),sharex='col',sharey=True)
    fig.subplots_adjust(left=.096,right=.982,bottom=.196,top=.769,hspace=.32,wspace=.17)
    fig.text(.036,.917,'Hubble 1B — query α approaches 2 on both schedules',fontsize=20.7,weight='bold',color=ink)
    fig.text(.036,.855,'Slope-MP   /   Frozen effective-rank weights   /   WikiText-2 validation   /   Each dot is a checkpoint',fontsize=12,color=mid)
    for j,(s,label,xt,lim) in enumerate([('K','Keys',[2.60,2.70,2.80],(2.56,2.9)),('Q','Queries',[2,2.4,2.8,3.2,3.6],(1.88,3.73)),('KQ','Keys + queries',[2.4,2.7,3,3.3],(2.24,3.44))]):
        for i,(sfx,clr) in enumerate([('100b','#115E96'),('500b','#007866')]):
            q=z[(z.scope==s)&z.model.str.contains(sfx+'_')].sort_values('step')
            rho=q.mean_alpha.rank().corr(q.ppl.rank())
            ax=axes[i,j]; ax.set_yscale('log')
            ax.set_xlim(lim);ax.set_ylim(12.2,58)
            ax.set_axisbelow(True);ax.grid(axis='y',color='#D7E3E9')
            ax.yaxis.set_major_locator(FixedLocator([13,16,20,30,40,50]));ax.yaxis.set_major_formatter(FixedFormatter(['13','16','20','30','40','50']))
            ax.yaxis.set_minor_locator(NullLocator())
            ax.set_xticks(xt)
            ax.tick_params(length=0,labelsize=10.2,colors=mid,pad=5)
            for a in ax.spines.values():a.set_visible(False)
            if s=='Q':ax.axvline(2,ls='--',lw=1.05,color='#99450D')
            if i==0:ax.set_title(label,loc='left',pad=10,color=ink,fontsize=14,weight='bold')
            if j==0:ax.set_ylabel(sfx[:-1]+'B tokens',weight='bold',fontsize=13,color=clr,labelpad=9)
            ax.text(.98,1.055,f'ρ = {rho:+.2f}',color=clr,fontsize=12,ha='right',transform=ax.transAxes,weight='bold')
            ax.plot(q.mean_alpha,q.ppl,color=clr,lw=1,alpha=.35)
            ax.scatter(q.mean_alpha,q.ppl,c=clr,edgecolor='white',lw=.7,s=40,zorder=3)
            last=q.iloc[-1]
            ax.scatter([last.mean_alpha],[last.ppl],s=126,edgecolor='#B8510A',facecolor='none',lw=1.6,zorder=4)
            x=last.mean_alpha
            left=x>sum(lim)/2
            ax.annotate(f'{x:.2f}',(x,last.ppl),xytext=((-12 if left else 12),(-11 if i==1 and j==0 else -2 if i==1 else -8)),textcoords='offset points',
                ha='right' if left else 'left',va='center',color=ink,weight='bold',fontsize=10.5)
    fig.text(.019,.489,'Perplexity (log scale)',va='center',ha='center',rotation=90,fontsize=11,color=mid)
    fig.text(.54,.116,'Mean α',fontsize=12.5,color=ink,weight='bold',ha='center')
    fig.text(.036,.068,'Lines follow training order. Rings label α at the last sampled checkpoint. The dashed line marks α = 2. Horizontal scales differ by column.',fontsize=10.2,color=mid)
    fig.text(.036,.035,'Spearman ρ uses 8 checkpoints for the 100B schedule and 16 for 500B. Valid fits cover all keys and 370 of 384 queries.',fontsize=10.2,color=mid)
    fig.savefig(d/'Hubble_alpha.png',dpi=180,bbox_inches='tight',pad_inches=.18)
    plt.close(fig)
if __name__=='__main__':main(sys.argv[1])
