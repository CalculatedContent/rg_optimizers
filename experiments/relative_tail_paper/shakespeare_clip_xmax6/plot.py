"""Render the before-and-after exponent for each seed, grouped by optimizer."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

base = Path(__file__).resolve().parent
data = pd.read_csv(base/'results/seed_averages.csv')
name = {'sgdm': 'SGD with momentum', 'native': 'Native AdamW', 'modified': 'Modified AdamW'}
colors = ['#3E688C', '#168479', '#B97329', '#7B5790', '#A1506B']
fig, axes = plt.subplots(3, 1, figsize=(4.65, 7.9))
fig.subplots_adjust(left=.23, right=.91, top=.825, bottom=.08, hspace=.53)
fig.text(.065,.969,'Shakespeare GPT',color='#456474',fontsize=11)
fig.text(.064,.928,'Effect of clipping the largest eigenvalues',fontsize=13.2,color='#19364a',weight='bold')
fig.text(.066,.892,'Each line follows one seed at the same checkpoint.',fontsize=9.4,color='#456474')
limits = (np.floor(data.alpha_retained.min()*10)/10-.08,
          np.ceil(data.alpha_retained.max()*10)/10+.05)
for ax,(arm,title) in zip(axes,name.items()):
    subset=data[data.arm==arm]
    pooled=subset[subset['mode'].isin(['off','strict_six'])].pivot(index='seed',columns='mode',values='alpha_retained')
    step=int(subset.step.iloc[0])
    ax.set_title(f'{title}  ·  {step//1000}k updates',loc='left',fontsize=11.5,color='#19364a',weight='bold',pad=5)
    ax.axhline(2,lw=.95,ls='--',color='#7c8993')
    ax.set_axisbelow(True)
    ax.grid(axis='y',lw=.55,color='#dce5e8')
    for i,row in enumerate(pooled.itertuples()):
        ax.plot([0,1],[row.off,row.strict_six],color=colors[i],lw=.95,alpha=.78,marker='o',ms=3.1)
    ax.errorbar([-.06,1.06],pooled[['off','strict_six']].mean(),yerr=pooled[['off','strict_six']].sem(),ls='none',color='#1b303c',fmt='D',ms=4.2,elinewidth=1.1,capsize=3)
    ax.set_xlim(-.18,1.18)
    ax.set_ylim(*limits)
    ax.set_xticks([0,1],['Original','Up to six removed'],fontsize=9)
    ax.tick_params(length=2.5,colors='#456474',labelsize=8.5)
    ax.set_ylabel('Mean α',fontsize=9,color='#19364a')
    for side in ['right','top']: ax.spines[side].set_visible(False)
    for side in ['left','bottom']: ax.spines[side].set_color('#a6b6be')
fig.text(.066,.022,'Diamonds and bars show mean ± one standard error across five seeds.',fontsize=8.1,color='#456474')
fig.savefig(base/'results/clip_xmax_six.png',dpi=220)
plt.close(fig)
