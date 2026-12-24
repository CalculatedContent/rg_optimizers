"""Same two steps of the five main Gemstone trajectories, with unchanged aggregation."""
from pathlib import Path
import sys
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator
from matplotlib.patches import FancyArrowPatch
from matplotlib import transforms

names=['256x23','256x27','384x13','256x71','512x12']
sizes=['48M','52M','67M','96M','99M']
palette=['#15609A','#AC4D1F','#097964','#753F9D','#47535C']
ink='#152f44';mid='#476071'
def chart(dest):
    path=Path(dest)
    t=pd.read_csv(path/'means.csv')
    a=t[t.model.isin(['Gemstone-'+n for n in names])&t.step.isin([23373,82998])]
    assert len(a)==640
    a.to_csv(path/'gemstone_endpoints.csv',index=False)
    m=a[(a.scope=='all')&(a.method=='erwam')]
    plt.rcParams.update({'font.family':'DejaVu Sans','axes.titleweight':'bold','xtick.color':mid,'ytick.color':mid,'axes.labelcolor':ink})
    fig,axes=plt.subplots(1,2,figsize=(12.4,6.5),sharey=True)
    fig.subplots_adjust(left=.085,right=.97,top=.727,bottom=.205,wspace=.126)
    fig.text(.04,.91,'Gemstones improved as whole-model α increased',fontsize=22.5,fontweight='bold',color=ink)
    fig.text(.04,.85,'Five standard runs   /   WikiText-2 validation   /   Each arrow connects the same two training steps',fontsize=12,color=mid)
    for j,(ax,e,title) in enumerate(zip(axes,['mle','slope_mp'],['MLE','Slope-MP'])):
        ax.set_title(title,fontsize=16,loc='left',pad=9,color=ink)
        ax.set_axisbelow(True);ax.grid(axis='y',color='#D9E4EA',linewidth=.85)
        ax.tick_params(axis='both',length=0,labelsize=11,pad=5)
        for sp in ax.spines.values():sp.set_visible(False)
        ax.set_xlim((4.38,5.78) if j==0 else (3.31,4.23))
        ax.xaxis.set_major_locator(MultipleLocator(.2));ax.set_ylim(29.4,44.7)
        ax.set_xlabel('Mean α across block projections',fontsize=12,labelpad=9)
        ax.set_yticks([30,32,34,36,38,40,42,44])
        if not j:ax.set_ylabel('Validation perplexity',fontsize=12,labelpad=10)
        for n,s,col in zip(names,sizes,palette):
            u=m[(m.model=='Gemstone-'+n)&(m.estimator==e)].sort_values('step')
            first,last=u.iloc[0],u.iloc[1]
            x=first.mean_alpha,last.mean_alpha
            y=first.ppl,last.ppl
            assert x[1]>x[0] and y[1]<y[0]
            ax.add_patch(FancyArrowPatch((x[0],y[0]),(x[1],y[1]),shrinkA=3.2,shrinkB=0,arrowstyle='-|>',mutation_scale=16,lw=2,color=col,zorder=3))
            ax.plot(*[[x[0]],[y[0]]],marker='o',ms=6.3,mec=col,mew=1.8,mfc='white',zorder=4)
            offset=(7,0)
            if s=='48M' and j:offset=(-39,-2)
            if s=='96M':offset=(7,-3)
            if s=='99M':offset=(7,3)
            ax.annotate(s,xy=(x[1],y[1]),xytext=offset,textcoords='offset points',ha='left',va='center',color=col,fontsize=11,weight='bold')
        ax.text(.99,1.03,'○  23,373     →  82,998 steps',transform=ax.transAxes,ha='right',va='bottom',fontsize=10.2,color=mid)
    fig.text(.04,.065,'Steps 23,373 and 82,998 correspond to about 98B and 348B tokens. Arrows show net change, with intermediate checkpoints omitted.',fontsize=10.3,color=mid)
    fig.text(.04,.03,'Weights are fixed by effective-rank order. MLE fit every projection. Slope-MP averages use valid fits at each step.',fontsize=10.3,color=mid)
    fig.savefig(path/'Gemstone_training.png',dpi=185,bbox_inches='tight',pad_inches=.22)
    plt.close(fig)

if __name__=='__main__':chart(sys.argv[1])
