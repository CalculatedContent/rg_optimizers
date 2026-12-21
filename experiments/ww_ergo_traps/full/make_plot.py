"""Plot each ERGO matrix including the packed experts, separating missing entries."""
from pathlib import Path
import math,sys
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
def render(table,folder):
    df=pd.read_csv(table,low_memory=False)
    red='#bf401f'; teal='#18766f'; navy='#142f46'; line='#d8e0e7'; muted='#4b6476'
    mpl.rcParams.update({'font.size':12,'font.family':'DejaVu Sans','text.color':navy,
        'axes.spines.top':False,'axes.spines.left':False,'axes.spines.right':False,'axes.spines.bottom':False,
        'axes.labelcolor':muted,'xtick.color':muted,'ytick.color':muted,'pdf.fonttype':42})
    layers=['K','Q','V','QKV','O','gate','sd','su','dd','du','emb','head','norm']
    labels=['Key (split)','Query (split)','Value (split)','Fused QKV','Attention output','Router','Shared down','Shared up','Dense down','Dense up','Embedding','Output head','Expert scales']
    native=df[~df.role.isin(['K','Q','V'])]
    target=native[native.role!='norm']
    pos=df[df.num_traps>0].sort_values('num_traps',ascending=False)
    full=native.num_traps.notna().sum()
    count=int((target.num_traps>0).sum())
    colors=['#fafbfc',line,teal,'#fbb657','#f48133','#db4b25','#a91b32','#611039']
    names=['Absent','Missing','Zero','1','2–5','6–20','21–50','51+']
    fig=plt.figure(figsize=(16,15))
    fig.text(.033,.955,'ERGO   /   Correlation traps by matrix and shard',fontsize=25,fontweight='bold')
    fig.text(.033,.919,f'{full:,} of {len(native):,} stored matrices checked.  {count:,} weight matrices triggered the trap test.  Expert scale tables appear separately.',fontsize=14)
    fig.legend(handles=[Patch(facecolor=c,label=l,edgecolor=line if i==0 else c) for i,(c,l) in enumerate(zip(colors,names))],
        ncol=len(names),loc='center left',bbox_to_anchor=(.027,.883),frameon=False,handlelength=1.2,columnspacing=2.2)
    def chart(y,h,rolelist,title,ys,yt,lbl=None):
        ax=fig.add_axes([.147,y,.817,h])
        expert=rolelist[0] in ['ed','eu']
        a=np.zeros((256 if expert else len(rolelist),65),int)
        for r in df[df.role.isin(rolelist)].itertuples(index=False):
            i=int(r.expert) if expert else rolelist.index(r.role)
            j=int(r.shard)-1
            assert a[i,j]==0
            a[i,j]=1 if pd.isna(r.num_traps) else 2+np.searchsorted([0,1,5,20,50],r.num_traps)
        ax.imshow(a,extent=(.5,65.5,len(a)-.5,-.5),aspect='auto',vmin=-.5,vmax=len(colors)-.5,cmap=ListedColormap(colors),interpolation='nearest')
        if expert:
            ii,jj=np.nonzero(a>2)
            if 0<len(ii)<550:
                ax.scatter(jj+1,ii,c=[colors[v] for v in a[ii,jj]],marker='o',edgecolor='white',lw=.42,s=24,zorder=8)
        ax.set_xticks([1,3,5]+list(range(10,66,5)))
        ax.set_yticks(ys,yt)
        ax.tick_params(length=0,pad=7,labelsize=10.7)
        if lbl:ax.set_ylabel(lbl,labelpad=14)
        ax.vlines(np.arange(.5,66.5),-.5,len(a)-.5,color='white',lw=.55,alpha=.82)
        if not expert:ax.hlines(np.arange(.5,len(a)),.5,65.5,color='white',lw=1.2)
        ax.set_title(title,loc='left',fontsize=15,weight='bold',color=navy,pad=9)
        ax.set_title('Safetensors shard',loc='right',color=muted,fontsize=11,pad=9)
    chart(.631,.206,layers,'Attention, feed-forward layers and vocabulary matrices',list(range(len(layers))),labels)
    ticks=[0,32,64,96,128,160,192,224,255]
    chart(.364,.204,['ed'],'Routed experts   /   Down projections',ticks,ticks,'Expert ID')
    chart(.097,.204,['eu'],'Routed experts   /   Up projections',ticks,ticks,'Expert ID')
    fig.text(.034,.046,'Each cell is one matrix with one entry shuffle. Shards 2–65 map to blocks 0–63. Shard 1 stores the vocabulary matrices.',fontsize=12,color=muted)
    fig.text(.034,.023,'The 192 split projections are additional checks on the individual K, Q and V slices. Counts for a fused QKV matrix can differ.',fontsize=12,color=muted)
    p=Path(folder);p.mkdir(exist_ok=True,parents=True)
    for ext in ('png','pdf'):fig.savefig(p/('Ergo_All_Traps.'+ext),dpi=170)
    plt.close(fig)
if __name__=='__main__':render(*sys.argv[1:3])
