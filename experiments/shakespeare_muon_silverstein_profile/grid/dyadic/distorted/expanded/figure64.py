"""Visualize how the 48 new independent seed clusters change the comparison."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE=Path(__file__).resolve().parent
ink='#172d41'; muted='#496179'; text='#173143'
orange='#ac481a'; teal='#016e72'; blue='#405799'; shade='#e1e8ed'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':ink,
    'axes.labelcolor':muted,'axes.spines.top':False,'axes.spines.right':False,
    'axes.spines.left':False,'axes.edgecolor':shade,'xtick.color':muted,'ytick.color':muted,
    'xtick.major.size':0,'ytick.major.size':0})
d=pd.read_csv(HERE/'contrasts.csv')
p=d.query("stage=='local' and metric=='hit' and reference=='AD'")
widths=['128','160','384','all'];labels=['Q = 1','Q = 1.25','Q = 3','Pooled']
fig,axes=plt.subplots(1,2,figsize=(11,5.7),sharex=True,sharey=True)
fig.subplots_adjust(left=.099,right=.973,top=.68,bottom=.235,wspace=.1)
fig.text(.042,.909,'The initial square-matrix gain did not replicate',fontsize=19,weight='bold')
fig.text(.042,.837,'Paired difference in cutoff hit rates versus full AD after Silverstein refinement, in percentage points',fontsize=11,color=muted)
y=np.array([3,2,1,0])
for ax,key,title in zip(axes,['joint','drop2'],['10%, 20% and 30% windows','Four logarithmic windows']):
    ax.set_axisbelow(True);ax.grid(axis='x',color=shade)
    ax.axvline(0,color=muted,lw=1.3)
    for stage,name,color,dy in [('first16','First 16 seeds',blue,.22),('next48','Next 48 seeds',orange,0),('all64','All 64 seeds',teal,-.22)]:
        v=p[(p.method==key)&(p.cohort==stage)].set_index('width').loc[widths]
        ax.errorbar(v.delta,y+dy,xerr=[v.delta-v.low,v.high-v.delta],ls='',fmt='o',capsize=2.7,
               color=color,ms=5,lw=1.5,label=name)
    ax.set(xlim=(-48,39),xticks=np.arange(-40,40,10),ylim=(-.53,3.53),yticks=y,yticklabels=labels)
    ax.set_title(title,fontsize=12,loc='left',weight='bold',pad=13,color=ink)
axes[0].legend(loc='lower left',bbox_to_anchor=(-.13,-.42),frameon=False,ncol=3,fontsize=10)
fig.text(.042,.048,'Positive differences favor the windowed start. Intervals use 10,000 paired seed resamples. A hit requires onset within 25% of truth.',fontsize=9.1,color=muted)
fig.savefig(HERE/'replication.png',dpi=160)
