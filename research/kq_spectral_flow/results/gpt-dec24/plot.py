import pandas as pd,matplotlib.pyplot as p
from matplotlib.ticker import FuncFormatter,MaxNLocator
s=pd.read_csv('GPT77.csv')
fig,axs=p.subplots(4,3,figsize=(12,12))
fig.subplots_adjust(top=.87,bottom=.105,left=.065,right=.98,hspace=.65,wspace=.21)
fig.text(.06,.95,'GPT decoder training  /  spectral flow',fontsize=24,weight='bold',color='#152f46')
fig.text(.06,.913,'Tail-weighted α   •   Matched matrices   •   WeightWatcher 0.9.3',fontsize=13)
for i,(j,name) in enumerate([(3,'Semsimula FF14 4B'),(4,'Semsimula FF14 2B'),(10,'Pritam nanoGPT'),(12,'EPFL modded nanoGPT')]):
 for l,(scope,label) in enumerate([('K','Keys'),('Q','Queries'),('All','All matrices')]):
  ax=axs[i,l];d=s[(s.job==j)&(s.scope==scope)&(s.step>0)].sort_values('step')
  ax.axhline(2,color='#727d89',ls='--',lw=1)
  for fit,col,marker in [('MLE','#2362aa','o'),('Slope-MP','#c74b1d','s')]:
   t=d[d.fit==fit];ax.plot(t.step,t.paired_tail,color=col,marker=marker,ms=4,label=fit)
   u=t[t.paired<t.n*.8];ax.scatter(u.step,u.paired_tail,s=18,facecolor='white',edgecolor=col,zorder=4)
  ax.set_title((name+'  ·  ' if l==0 else '')+label,loc='left',fontsize=11,weight='bold')
  ax.spines[['top','right','left']].set_visible(False);ax.grid(axis='y',alpha=.25);ax.tick_params(length=0,pad=5,labelsize=9)
  ax.xaxis.set_major_locator(MaxNLocator(4));ax.xaxis.set_major_formatter(FuncFormatter(lambda v,_,j=j:f'{v/1000:g}k' if j<5 else f'{v:g}'))
  ax.set_ylim([(1.8,3.6),(1.8,3.3),(1.8,5.1),(1.8,6.5)][i])
fig.legend(*axs[0,0].get_legend_handles_labels(),loc='upper right',bbox_to_anchor=(.98,.946),ncol=2,frameon=False,fontsize=13)
fig.text(.06,.049,'Training step  •  Positive numbered steps only. Hollow markers indicate less than 80% paired coverage.',fontsize=11)
fig.text(.06,.023,'Dashed line at α = 2. Each estimator uses its own fitted tail fraction. Coverage varies across steps, especially for EPFL.',fontsize=10)
fig.savefig('GPT77.png',dpi=160)
