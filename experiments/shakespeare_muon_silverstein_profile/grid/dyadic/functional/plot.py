"""Measured Tiny Shakespeare degradation, independent of sample rank estimation."""
from weights import HERE
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import pandas as pd
import numpy as np

d=pd.read_csv(HERE/'K1.csv').sort_values('rank')
assert set(d['rank'])=={1,3,8,11,16,32,64,80,96,122,127,128}
assert np.allclose(d.test_ppl, np.exp(d.test_nll)) and (d.test_targets==55769).all()
assert np.allclose(d.test_ppl_pct,100*(d.test_ppl/d.test_ppl_base-1))
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False})
fig,ax=plt.subplots(figsize=(10.7,5.3))
fig.subplots_adjust(left=.09,bottom=.19,top=.79,right=.965)
fig.text(.09,.915,'Muon K1 loses little test performance at rank 64',fontsize=19,fontweight='bold',color='#192D42')
fig.text(.09,.855,'One 128 × 128 key projection   /   Shakespeare   /   Control, step 547,250   /   Full test split',fontsize=11.5,color='#4D6271')
ax.set_axisbelow(True)
ax.grid(axis='y',color='#DCE4EA')
ax.set(xlim=(-3,132),ylim=(-3,52),xticks=[0,16,32,48,64,80,96,112,128])
ax.tick_params(axis='both',which='both',length=0,pad=8)
ax.spines['bottom'].set_color('#CAD8DF')
ax.yaxis.set_major_formatter(PercentFormatter(xmax=100,decimals=0))
ax.plot(d['rank'],d.test_ppl_pct,'-o',lw=1.9,color='#176485',markersize=5,zorder=3)
ax.axhline(0,color='#758E9B',lw=1.1)
for r,label,offset in [(1,'Slope-MP   +47.0%',(26,2)),(11,'MLE   +35.1%',(42,-2)),(64,'Half rank   +0.84%',(-27,48)),(122,'Dense six-window AD   +0.003%',(-139,93))]:
    y=float(d.loc[d['rank']==r,'test_ppl_pct'].iloc[0])
    ax.scatter(r,y,s=70,color='#AA4729',edgecolors='white',linewidth=1,zorder=5)
    ax.annotate(label,(r,y),xytext=offset,textcoords='offset points',color='#85391D',va='center',fontweight='bold',arrowprops=dict(arrowstyle='-',lw=.8,color='#AA4729',shrinkB=6))
ax.set_xlabel('Singular values retained',labelpad=9)
fig.text(.09,.026,'Change in character perplexity relative to the unmodified model (34.14145). Dots show measured ranks.',fontsize=10,color='#4D6271')
fig.savefig(HERE/'K1.png',dpi=165)
