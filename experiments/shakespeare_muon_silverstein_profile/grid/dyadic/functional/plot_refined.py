"""Render measured rank and paired validation/test preservation against proposal coverage."""
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from weights import HERE
order={'MLE_native':'MLE','Slope_native':'Slope-MP','grid_AD':'AD grid','refine_default':'WW default',
       'refine_slope':'Slope-MP start','refine_mle':'MLE start','refine_AD':'AD start',
       'refine_dyadic':'Six-window start','refine_drop2':'Four-window start',
       'refine_poolAD':'Pool, full AD','refine_pool6':'Pool, six windows',
       'refine_pool4':'Pool, four windows','refine_poolKS':'Pool, tail KS'}
allrows=pd.read_csv(HERE/'refined_summary.csv')
a=allrows.query("cohort=='all' and group=='all'").set_index('method').loc[list(order)]
assert (a.n==240).all()
fig,axs=plt.subplots(1,2,figsize=(11.5,7.9),sharey=True)
fig.subplots_adjust(left=.186,right=.94,bottom=.175,top=.815,wspace=.19)
fig.text(.04,.932,'Do the fitted ranks preserve perplexity?',fontsize=20,weight='bold',color='#152A3B')
fig.text(.04,.886,'240 Shakespeare K/Q matrices   /   One block projection changed at a time   /   Five schedules per optimizer',fontsize=11,color='#435B6B')
pos=np.arange(len(a))
L,R=axs
for ax in axs:
    for y in [2.5,3.5,8.5]:ax.axhline(y,color='#C9D5DC',lw=.8)
    ax.grid(axis='x',color='#E4E8EB')
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False);ax.tick_params(length=0,labelsize=10)
    ax.set_ylim(len(a)-.5,-.5)
L.set_title('Fraction of rank retained',loc='left',fontsize=12,weight='bold',pad=12)
R.set_title('Fidelity and coverage',loc='left',fontsize=12,weight='bold',pad=12)
L.barh(pos,100*a.rank_fraction,color='#306988',height=.57)
L.set_yticks(pos,list(order.values()))
L.set_xticks([0,20,40,60],['0','20%','40%','60%'])
L.set_xlim(0,74)
for y,v in enumerate(100*a.rank_fraction):
    L.text(v+1,y,f'{v:.1f}%',va='center',color='#1C4762',fontsize=9)
R.barh(pos,a.returned,color='#BDC9D2',height=.57,label='Returned rank')
R.barh(pos,a.both5,color='#078174',height=.57,label='Within 5% on both splits')
R.set_xlim(0,265);R.set_xticks([0,60,120,180,240])
for y,v in enumerate(a.both5):
    R.text(244,y,str(v),color='#006758',fontweight='bold',fontsize=9,va='center')
fig.text(.04,.102,'Blue shows mean retained rank among fits that returned a rank. Gray shows their count out of 240.',fontsize=10.3,color='#435B6B')
fig.text(.04,.071,'Green counts edits within ±5% of baseline on both validation and test panels (2,048 targets each).',fontsize=10.3,color='#006758')
fig.text(.04,.04,'Repeated layers share checkpoints. The five Muon schedules share one seed. Results summarize these matrices.',fontsize=10.3,color='#435B6B')
fig.savefig(HERE/'refined.png',dpi=150)
