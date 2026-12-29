"""Comparison of paired near-overlap mixtures by matrix aspect and fitting route."""
import numpy as np,pandas as pd
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
HERE=Path(__file__).resolve().parent
ink='#183454'; slate='#456479'; soft='#eaf2f7'
rows=[('grid','KS','Full KS'),('grid','AD','Full AD'),('grid','joint','Joint 10%, 20%, 30%'),
      ('grid','dyadic','Joint 6 windows'),('grid','drop2','Joint 4 windows'),
      ('grid','log_2','AD + 2× bins'),('grid','pure_2','2× bins only'),
      ('refine','slope','Slope-MP start'),('refine','AD','Full AD start'),
      ('refine','dyadic','6-window start'),('refine','drop2','4-window start'),('refine','log_2','AD + 2× start')]
d=pd.read_csv(HERE/'recovery.csv',dtype={'width':str}).query("scenario=='all'").set_index(['stage','method','width'])
fig=plt.figure(figsize=(12.1,7.6))
fig.text(.031,.929,'Which fits recover the generating cutoff?',fontsize=20,color=ink,weight='bold')
sample=int(d.loc['grid','AD','128']['attempts'])
fig.text(.031,.874,f'Each column uses {sample} matched overlap matrices, with {sample//4} seeds across four bulk and tail conditions. Resolution alone does not imply accuracy.',fontsize=11,color=slate)
fig.text(.031,.774,'GRID SELECTION',fontsize=10.5,color=slate,weight='bold')
fig.text(.031,.385,'CONTINUOUS CDF FIT',fontsize=10.5,color=slate,weight='bold')
labels=['Q = 1','Q = 1.25','Q = 3']
tops=(.718,.333); sizes=(7,5)
for col,(title,metric,color) in enumerate([('Onset within 25%','cutoff_hits','#026655'),('Onset, α and rank','joint_hits','#136499'),('Returned a fit','resolved','#544987')]):
    start=.247+.252*col
    fig.text(start+.112,.797,title,fontsize=12,ha='center',color=ink,weight='bold')
    cmap=LinearSegmentedColormap.from_list('family'+str(col),['#f1f6f8',color])
    for j,glist in enumerate([rows[:7],rows[7:]]):
        h=.041*sizes[j]
        ax=fig.add_axes([start,tops[j]-h,.224,h])
        a=np.array([[d.loc[stage,method,w][metric] / sample for w in ['128','160','384']] for stage,method,_ in glist])
        ax.imshow(a,vmin=0,vmax=1,cmap=cmap,aspect='auto')
        ax.set_yticks(np.arange(len(glist)),[g[-1] for g in glist] if col==0 else ['']*len(glist),fontsize=10,color=ink)
        ax.set_xticks(np.arange(3),labels,color=slate,fontsize=9)
        ax.xaxis.tick_top()
        ax.tick_params(length=0,pad=7)
        for y in range(len(glist)):
            for x in range(3):
                ax.text(x,y,f'{a[y,x]:.0%}',ha='center',va='center',color='white' if a[y,x]>.55 else ink,weight='bold',fontsize=10)
            ax.axhline(y+.5,c='white',lw=2)
        for x in [.5,1.5]:ax.axvline(x,c='white',lw=2)
        for sp in ax.spines.values():sp.set_visible(False)
fig.text(.031,.063,'Joint recovery requires an onset within 25% of 1.2, |α − 2| ≤ 0.25 and rank within four of six. Refusals earn no hit.',fontsize=10,color=slate)
fig.text(.031,.033,'For curved tails, α = 2 is the undistorted reference. A grid fit can lie at a boundary or lose to a simpler model.',fontsize=10,color=slate)
fig.savefig(HERE/'recovery.png',dpi=145)
