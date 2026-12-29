"""Render additive-control comparison independent of the numerical workflow."""
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
folder=Path(__file__).resolve().parent
s=pd.read_csv(folder/'out'/'recovery.csv').query('suite=="add"').set_index(['kind','method'])
fig,axes=plt.subplots(1,2,figsize=(12,6.2))
fig.subplots_adjust(left=.06,right=.975,top=.75,bottom=.21,wspace=.22)
navy='#172d42';gray='#455568'
fig.text(.045,.93,'Which cutoffs survive a change in tail structure?',color=navy,weight='bold',fontsize=19)
fig.text(.045,.87,'Mean absolute error in the observed Pareto onset  •  32 independent matrices per design  •  Lower is better',fontsize=11,color=gray)
design=['separated','overlap','sparse']
rules=['native','KS','joint','dyadic','drop2']
colors=['#3a556e','#20887d','#1065b0','#bd4b33','#df9035']
names=['Native WW','KS rescore','Joint 10 / 20 / 30%','Six log windows','Four log windows']
for ax,family,title in zip(axes,['MLE','Slope'],['MLE cutoffs','Slope-MP bulk with a new tail search']):
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#d3dce3',lw=.7)
    for j,(rule,color,name) in enumerate(zip(rules,colors,names)):
        v=[s.loc[(d,family+'_'+rule),'mean_abs_onset_pct'] for d in design]
        bars=ax.bar(np.arange(3)+.174*(j-2),v,.159,color=color,label=name)
        ax.bar_label(bars,labels=[f'{value:.0f}' for value in v],padding=3,fontsize=8,color=navy)
    ax.set_title(title,fontsize=13,color=navy,fontweight='bold',loc='left',pad=14)
    ticks=np.arange(0,101,20) if family=='MLE' else np.arange(0,301,50)
    ax.set_yticks(ticks,[f'{k}%' for k in ticks])
    ax.set_ylim(0,ticks[-1])
    ax.set_xticks(range(3),['Separated\n32 modes','Overlap\n16 modes','Sparse overlap\n6 modes'])
    ax.tick_params(length=0,pad=6,colors=gray)
    ax.spines[:].set_visible(False)
fig.legend(*axes[0].get_legend_handles_labels(),ncol=5,loc='lower center',bbox_to_anchor=(.51,.06),frameon=False,fontsize=10)
fig.text(.045,.021,'Axes differ. MLE rescoring requires 10 strict exceedances. The Slope-MP search keeps the native bulk scale and aspect ratio fixed.',fontsize=9,color=gray)
fig.savefig(folder/'out'/'cutoffs.png',dpi=160)
