"""Use the measured spectrum of one query to explain both thresholds."""
from pathlib import Path
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
from figure import plt,ink,sub,blue,red,line,teal
from report import extract, RAW, OUT

r=next(o for o in extract(9) if o['role']=='Q')
with np.load(RAW/'block_09'/'spectra.npz') as data:
    x=np.sort(data['Q'])
u=r['slope_cutoff']
c=r['common_cutoff']
assert u==r['slope_onset'] and c==r['ww_cutoff']
assert (r['slope_h'],r['ww_k'],r['common_n'])==(2782,82,82)
fig=plt.figure(figsize=(16,10.5))
def txt(x,y,s,fs=12,c=ink,w='normal',ha='left'):
    return fig.text(x,y,s,size=fs,color=c,weight=w,ha=ha,va='center')
def rule(y):
    fig.add_artist(Line2D([.031,.969],[y,y],transform=fig.transFigure,color='#c5d3df',lw=1))
txt(.031,.949,'Why the two exponents differ in block 9',24,ink,'bold')
txt(.969,.949,'Amazon Ergo   /   Query 9',15,blue,'bold','right')
txt(.032,.899,'The two fits describe different portions of the same query spectrum.',14,sub)
handles=[Line2D([],[],ls='',marker='o',mfc=ink,mec='none',ms=7,label='Observed'),
         Line2D([],[],color=red,lw=2.5,label=f"WWFit   α = {r['ww_alpha']:.3f}"),
         Line2D([],[],color=blue,lw=2.5,label=f"Slope MP   α = {r['slope_alpha']:.3f}")]
fig.legend(handles=handles,frameon=False,ncol=3,fontsize=12,handlelength=1.7,handletextpad=.45,
           columnspacing=1.35,bbox_to_anchor=(.969,.899),loc='center right',borderaxespad=0)
rule(.862)
def curve(ax,threshold,numer,alpha,color):
    xx=np.geomspace(threshold,x.max(),200)
    ax.plot(xx,numer*(xx/threshold)**(1-alpha),lw=2.3,color=color,zorder=3)
for j in range(2):
    start=.032+j*.487
    txt(start,.815,['A    Each fit at its own cutoff','B    Both fits at the same cutoff'][j],16,ink,'bold')
    txt(start,.771,['Slope MP keeps 2,782 values above its threshold. WWFit keeps 82.',
                     'WWFit follows the upper 82 values more closely.'][j],12.7,sub)
    ax=fig.add_axes([start+.060,.312,.383,.407])
    xx=x[x>=(c if j else u)]
    count=len(xx)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlim((c if j else u)*.87,330)
    ax.set_ylim((.002 if j else .25), (1.34 if j else 4500))
    ax.grid(True,which='major',color=line,lw=.75)
    xticks=[[.6,1,2,5,10,20,50,100,200],[10,20,30,50,100,200,300]][j]
    yticks=[[1,10,100,1000],[.003,.01,.03,.1,.3,1]][j]
    for axis, ticks in [(ax.xaxis,xticks),(ax.yaxis,yticks)]:
        axis.set_minor_locator(NullLocator())
        axis.set_major_locator(FixedLocator(ticks))
        axis.set_major_formatter(FuncFormatter(lambda val,pos:f'{val:g}'))
    ax.tick_params(length=0,pad=7,labelsize=12)
    ax.set_xlabel('Eigenvalue λ  (log scale)',labelpad=10)
    ax.set_ylabel(['Count above λ  (log scale)','Fraction above λ  (log scale)'][j],labelpad=9)
    ax.scatter(xx,(np.arange(count,0,-1)-.5)/(count if j else 1),s=18 if j else 11,
               color=ink,alpha=.8,edgecolor='none',zorder=4)
    curve(ax,c,1 if j else r['ww_k'],r['ww_alpha'],red)
    curve(ax,c if j else u,1 if j else r['slope_h'],r['slope_alpha'],blue)
    if j==0:
        for t,col in [(u,blue),(c,red)]:
            ax.axvline(t,color=col,ls=(0,(3,3)),alpha=.8,lw=1.3)
    labels=[('WWFit','ww',red),('Slope MP','slope',blue)]
    for k,(method,key,col) in enumerate(labels):
        y=.187-.045*k
        txt(start,y,method,13,col,'bold')
        txt(start+.114,y,(f"Cutoff   {r[key+'_cutoff']:.3f}" if not j else f"Log–log RMSE   {r[key+'_common_log_rmse']:.3f}"),13,ink)
        if not j:
            txt(start+.438,y,f"{r['ww_k' if k==0 else 'slope_h']:,} eigenvalues",12.7,ink,ha='right')
rule(.094)
txt(.032,.063,'Curves use the fitted Pareto survival exponent 1 − α. Panel B holds both exponents fixed and conditions each curve on the larger cutoff.',11.8,sub)
txt(.032,.029,'This local-attention block illustrates the cutoff effect. Its fitted MP edge (0.471) is below the tail onset (0.575), so the fitted components do not overlap.',11.8,sub)
fig.savefig(OUT/'Query_9.pdf')
plt.close(fig)
