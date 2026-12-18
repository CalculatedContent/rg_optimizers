"""Regenerate Appendix M from the unbinned spectrum and fitted sample CDFs."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FormatStrFormatter
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

P = Path(__file__).resolve().parent
O = Path(sys.argv[1]) if len(sys.argv) > 1 else P.parents[1]/'figures'
O.mkdir(exist_ok=True, parents=True)
mpl.rcParams.update({'pdf.fonttype':42,'font.size':13,'axes.spines.top':False,
 'axes.spines.right':False,'axes.titleweight':'bold','axes.titlesize':14,
 'axes.labelcolor':'#1c3449','axes.titlecolor':'#1c3449','axes.edgecolor':'#82909e',
 'xtick.color':'#293f50','ytick.color':'#293f50','xtick.labelsize':12,'ytick.labelsize':12})
R,B,G,K = '#BD3D35','#1262B3','#087550','#202934'
for key,name,out in [(True,'L3_K','casekey'),(False,'L5_MLP_OUT','casedown')]:
 d=pd.read_csv(P/(name+'.csv')); t=pd.read_csv(P/(name+'_cdf.csv'))
 r=pd.read_csv(P/'results.csv'); m,s,h=r[r.matrix==name].itertuples(index=False)
 n=len(t); hi=t.x.max()
 fig=plt.figure(figsize=(10.2,6.0))
 gs=fig.add_gridspec(2,2,height_ratios=[1.13,1],left=.084,right=.988,top=.845,
                     bottom=.098,hspace=.72,wspace=.245)
 a,b,c=[fig.add_subplot(i) for i in (gs[0,:],gs[1,0],gs[1,1])]
 for ax in a,b,c:
    ax.grid(axis='y',color='#dce4eb',lw=.8);ax.set_axisbelow(True)
    ax.tick_params(which='minor',labelbottom=False,labelleft=False)
 for ax in a,c:
    ax.set_xscale('log');ax.set_yscale('log')
 centers=np.sqrt(d.left*d.right)
 a.bar(d.left,d.observed,width=d.right-d.left,align='edge',color='#bcc8d4',
       edgecolor='white',linewidth=.75)
 z=np.geomspace(m.cutoff,hi,180)
 y=m.tested*(z/m.cutoff)**(1-m.alpha)
 a.plot(z,y/n*(m.alpha-1)/z,color=R,lw=3,zorder=6)
 low,high=(1.30,2.05) if key else (3.0,4.55)
 a.axvspan(low,high,color='#f7c448',alpha=.32,zorder=2)
 for ax in [b,c]:
    ax.scatter(t.x,(1-t.emp)*n,color=K,s=18,zorder=5)
    ax.plot(z,y,color=R,lw=2.7,zorder=4)
 for j,col in [('slope',B),('silver',G)]:
    a.plot(centers,d[j].where(d[j]>0),color=col,lw=2.6)
    for ax in [b,c]:ax.plot(t.x,((1-t[j])*n).where(t[j]<1),color=col,lw=2.6)
 c.plot(t.x,(1-t.stratified)*n,color='#7748A6',lw=2.1,ls='--',zorder=5)
 a.set_ylim((.001,19) if key else (.0001,1.2)); a.set_xlim(.94*d.left.min(),1.06*d.right.max())
 a.set_ylabel('Density')
 a.set_title('Block 3 key   /   128 eigenvalues' if key else 'Block 5 MLP down projection   /   384 eigenvalues',loc='left',pad=6)
 a.set_xlabel('Squared singular value',labelpad=0)
 handles=[Patch(fc='#bcc8d4',label='Measured')]+[Line2D([],[],lw=3,c=col,label=f'{label}  {row.alpha:.2f}') for label,col,row in [('WWFit',R,m),('Slope MP',B,s),('Silverstein',G,h)]]
 handles.append(Line2D([],[],lw=2.1,ls='--',c='#7748A6',label='Finer grid'))
 fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,1.006),ncol=5,
            frameon=False,columnspacing=1.3,handlelength=1.55,fontsize=12.6)
 b.set_title('Where the sample test starts',loc='left')
 b.set_xlim(low,high); b.set_ylim((5,35) if key else (23,104))
 b.set_xticks([1.3,1.5,1.7,1.9] if key else [3,3.5,4,4.5])
 b.set_yticks([10,20,30] if key else [30,50,70,90])
 b.set_facecolor('#fff9eb')
 for row,col in [(s,B),(m,R),(h,G)]:
    for ax in [a,b]:
        if ax==b and row.cutoff<low:continue
        ax.axvline(row.cutoff,color=col,lw=1.55,ls=(0,(3,2)),alpha=.87)
    if low<row.cutoff<high:
        b.text(row.cutoff,.96,f'{row.cutoff:.3f}',transform=b.get_xaxis_transform(),ha='center',
               va='top',color=col,weight='bold',fontsize=11.5,bbox=dict(facecolor='#fff9eb',edgecolor='none',pad=.8))
    else:
        a.text(row.cutoff*.92,.05,f'{row.cutoff:.3f}',transform=a.get_xaxis_transform(),ha='right',
               va='bottom',color=col,weight='bold',fontsize=12)
 c.set_title('Upper tail on log scales',loc='left')
 c.set_xlim((1.25,4.4) if key else (3,17));c.set_ylim((.14,40) if key else (.10,125))
 c.xaxis.set_major_locator(FixedLocator([1.5,2,3,4] if key else [3,4,6,8,12,16]))
 c.xaxis.set_major_formatter(FormatStrFormatter('%g'))
 c.yaxis.set_major_locator(FixedLocator([1,3,10,30] if key else [.25,1,4,16,64]))
 c.yaxis.set_major_formatter(FormatStrFormatter('%g'))
 for ax in b,c:
    ax.set_ylabel('Modes above'); ax.set_xlabel('Squared singular value',labelpad=1)
 fig.savefig(O/(out+'.pdf'));plt.close(fig)
