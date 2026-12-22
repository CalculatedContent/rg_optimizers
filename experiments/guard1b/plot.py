"""Correlation flow in the historical ID order, one point per projection, identical axes."""
import sys
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.font_manager import fontManager
for f in Path('/usr/share/fonts/truetype/artifacts/inter').glob('*.ttf'):
    fontManager.addfont(str(f))
family='Inter' if any(f.name=='Inter' for f in fontManager.ttflist) else 'DejaVu Sans'
ink='#142640'
grey='#485c76'
plt.rcParams.update({'font.family':family,'font.size':12,'figure.facecolor':'white','axes.facecolor':'white','text.color':ink,
 'axes.edgecolor':'#5b6678','axes.linewidth':.82,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,'axes.unicode_minus':False})
d=pd.read_csv('Llama_Guard_1B_Alpha.csv')
assert len(d)==112 and d.id.tolist()==list(range(1,113))
y=d[['website_alpha','mle_alpha','slope_alpha']].to_numpy()
lo=min(1.35,np.floor((np.nanmin(y)-.075)*10)/10)
hi=max(3.20,np.ceil((np.nanmax(y)+.075)*10)/10)
assert lo>0
fig=plt.figure(figsize=(8.6,10.8))
def label(x,y,s,z,c=ink,w=400,ha='left'):
    fig.text(x,y,s,fontsize=z,weight=w,ha=ha,va='center',color=c)
label(.059,.955,'Llama Guard 3 1B',25,ink,720)
label(.955,.952,'Correlation flow',16,grey,550,'right')
label(.060,.911,'ΔW = Llama Guard 3 1B  −  Llama 3.2 1B',15,ink,500)
for j,(name,title,color,bottom) in enumerate([('mle_alpha','MLE  ·  WWFit','#c32f3d',.547),('slope_alpha','Slope-MP','#075bbb',.132)]):
    h=.268
    a=fig.add_axes([.102,bottom,.85,h])
    a.set_xlim(-1,114)
    a.set_ylim(lo,hi)
    a.set_yticks(np.arange(np.ceil(lo*4),np.floor(hi*4)+1)/4 if hi-lo<2.4 else np.arange(np.ceil(lo*2),np.floor(hi*2)+1)/2)
    a.tick_params(axis='both',labelsize=11.3,length=3.1,width=.7,direction='out')
    a.set_xticks([1,14,28,42,56,70,84,98,112])
    a.set_ylabel('α',rotation=0,labelpad=11,fontsize=17,va='center')
    a.axhspan(lo,2,color='deeppink',alpha=.085,lw=0)
    a.axhline(2,color='#d81578',linestyle='dotted',lw=1.6,zorder=2)
    a.scatter(d.id,d.website_alpha,s=57,facecolors='none',edgecolors='#8793a5',lw=1.05,zorder=3)
    a.scatter(d.id,d[name],s=23,facecolors=color,edgecolors='none',zorder=4)
    label(.101,bottom+h+.029,title,16,color,680)
    label(.95,bottom+h+.029,f'{d[name].lt(2).sum()} of {d[name].count()} below 2',13,ink,550,'right')
    if j==1:a.set_xlabel('Data     ⟶     Layer ID     ⟶     Labels',fontsize=12.7,labelpad=8,fontname='DejaVu Sans')
    else:a.set_xlabel('Layer ID',fontsize=12.1,labelpad=5)
fig.add_artist(Line2D([.07],[.030],transform=fig.transFigure,marker='o',mec='#8793a5',mfc='none',markersize=7.7,ls='',mew=1.3))
label(.087,.030,'WeightWatcher.ai reference',11.5,grey)
label(.950,.030,'16 blocks  ·  112 projections  ·  WW 0.9.4',11.5,grey,400,'right')
out=Path(sys.argv[1] if len(sys.argv)>1 else '.')
fig.savefig(out/'Llama_Guard_1B_Flow.png',dpi=230)
