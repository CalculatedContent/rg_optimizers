"""Plot matched cutoff recovery and real-spectra spacing sensitivity."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
import numpy as np, pandas as pd
from matplotlib.ticker import PercentFormatter

P=Path(__file__).resolve().parent
ink='#122947'; muted='#496077'; blue='#2078A2'; gold='#BD621C'; teal='#068477'; gray='#DFE6EC'
plt.rcParams.update({'font.size':10,'text.color':ink,'xtick.color':muted,'ytick.color':ink,'axes.labelcolor':ink,
   'axes.titleweight':'bold','axes.titlecolor':ink,'axes.labelsize':10,'axes.titlesize':12})
methods=['AD','log_sqrt2','log_2','log_4']
df=pd.read_csv(P/'controls.csv.gz')
df=df.loc[(df.suite=='rnd')&df.true_alpha.notnull()].copy()
df['ape']=100*abs(df.onset/df.true_onset-1)
a=df.pivot(index=['kind','rep'],columns='method',values='ape').sort_index()[methods].to_numpy()
assert a.shape==(48,4)
rng=np.random.default_rng(6119)
index=np.hstack([rng.integers(i,i+16,(10000,16)) for i in (0,16,32)])
ci=np.quantile(a[index].mean(axis=1),[.025,.975],axis=0)
means=a.mean(axis=0); medians=np.median(a,axis=0)
s=pd.read_csv(P/'sensitivity.csv').query("method=='log_sqrt2' and reference=='log_4'").set_index('group')
s=s.loc[['KQ','other','AdamW','SGDM','Muon','Modern29M','JEPA-1k','JEPA-22k','Fashion','SETOL','VGG']]
fig,(left,right)=plt.subplots(1,2,figsize=(13.6,6.25),gridspec_kw={'width_ratios':[.94,1.06]})
fig.subplots_adjust(top=.744,bottom=.21,left=.105,right=.967,wspace=.5)
fig.text(.03,.932,'How much does logarithmic eigenvalue spacing matter?',fontsize=18,fontweight='bold')
fig.text(.03,.879,'All fits use the same Silverstein grid. Starting at the median, each interval multiplies its lower edge by the indicated factor.',fontsize=10.6,color=muted)
for ax in (left,right):
    for sp in ax.spines.values(): sp.set_visible(False)
    ax.grid(axis='x',color=gray,lw=.8)
    ax.set_axisbelow(True); ax.tick_params(length=0,pad=5)
    ax.xaxis.set_major_formatter(PercentFormatter(100,decimals=0))
left.set_title('Known cutoff error',loc='left',pad=25)
left.text(0,1.024,'48 paired random Pareto controls',transform=left.transAxes,color=muted)
left.set_yticks(range(4),['AD alone','AD + √2×','AD + 2×','AD + 4×'])
left.set_ylim(3.65,-.6)
left.set_xlim(0,ci.max()*1.06)
left.barh(range(4),means,height=.49,color=blue,label='Mean')
left.errorbar(means,range(4),xerr=np.abs(ci-means),fmt='none',capsize=4,ecolor=ink,lw=1.4)
left.scatter(medians,range(4),marker='D',s=43,edgecolor='white',c=gold,zorder=4,label='Median')
for j,m in enumerate(means):left.text(m,j-.38,f'{m:.1f}%',ha='center',va='center',fontsize=10,fontweight='bold')
left.set_xlabel('Absolute percentage error in the population onset',labelpad=8)
left.legend(loc='upper left',bbox_to_anchor=(-.025,-.163),frameon=False,ncol=2)
right.set_title('Sensitivity on trained matrices',loc='left',pad=25)
right.text(0,1.024,'Share of fits that changed when spacing went from √2× to 4×',transform=right.transAxes,color=muted)
ys=np.arange(len(s),dtype=float)
ys[2:]+=.32
right.set_ylim(ys[-1]+.55,-.56)
right.set_yticks(ys,[f'{name}  ({n})' for name,n in zip(['K and Q','Other layers','AdamW','SGDM','Muon','Modern 29M','JEPA-1k','JEPA-22k','Fashion','MNIST','VGG'],s.rows)])
right.axhline(1.65,color=gray,lw=1.3)
for k,offset,col,title in [('factor_two',-.15,teal,'Cutoff shift ≥ 2×'),('delta_alpha_ge1',.15,gold,'|Δα| ≥ 1')]:
    v=100*s[k]/s.rows
    right.barh(ys+offset,v,height=.25,color=col,label=title)
right.set_xlim(0,max(5,(100*s[['factor_two','delta_alpha_ge1']].div(s.rows,axis=0)).to_numpy().max()*1.1))
right.set_xlabel('Fraction of matched spectra',labelpad=8)
right.legend(loc='upper left',bbox_to_anchor=(-.025,-.163),frameon=False,ncol=2)
fig.text(.03,.029,'Whiskers show 95% stratified bootstrap intervals for mean error. Real-matrix comparisons exclude 151 ten-mode layers and include boundary fits. Sensitivity does not measure truth.',fontsize=9,color=muted)
fig.savefig(P/'spacing.png',dpi=145,facecolor='white')
