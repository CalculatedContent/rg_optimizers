"""Render the same correlation-flow axes for the published 1B and a single Guard replica.
Supply reference1B.json as the published alpha values (in increasing ID order).
The analysis inputs are the five shakespeare-measured artifacts extracted to results/.
"""
import sys, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from summarize import read, ROLES

out=Path(sys.argv[2])
pub=np.asarray(json.loads(Path(sys.argv[1]).read_text()),dtype=float)
assert len(pub)==112 and np.isfinite(pub).all()
metrics, spectra, metadata=read()
seed=int(metadata.loc[metadata.validation_ppl.idxmin(),'seed'])
end=spectra.query('arm=="guard" and step==1024 and kind=="dW" and block>=0').copy()
end['layer_id']=end.block*len(ROLES)+end.role.map({r:i+1 for i,r in enumerate(ROLES)})
raw=end.query('seed==@seed').sort_values('layer_id')
assert list(raw.layer_id)==list(range(1,25)) and end.groupby('layer_id').size().eq(5).all()
sh=raw.alpha_slope.to_numpy()
assert np.isfinite(sh).all()
print('Plotted seed',seed)
plt.rcParams.update({'font.size':12,'font.family':'DejaVu Sans','axes.linewidth':.88,'axes.labelsize':13,'xtick.labelsize':11.8,'ytick.labelsize':12,'figure.facecolor':'white'})
def flow(ax,alpha,ticks,ms=40,ymax=3.2):
    x=np.arange(1,len(alpha)+1)
    assert min(alpha)>1.2 and max(alpha)<ymax
    ax.set_ylim(1.2,ymax)
    ax.set_xlim(1-len(x)*.042,len(x)*1.042)
    ax.axhspan(1.2,2,facecolor='deeppink',alpha=.10,label='α < 2',lw=0)
    ax.axhline(2,ls='dotted',lw=1.8,c='deeppink')
    ax.scatter(x,alpha,color='darkblue',s=ms,lw=0,zorder=3)
    ax.set_xticks(ticks)
    ax.set_yticks(np.arange(1.2,ymax+.001,.4 if ymax>3 else .2))
    ax.set_ylabel(r'Alpha $\alpha$',labelpad=6)
    ax.set_xlabel('data   ⟶   Layer ID   ⟶   labels',labelpad=7)
    ax.tick_params(direction='out',width=.85)
    print(len(alpha),[int((v<2).sum()) for v in np.split(alpha,4)])
fig=plt.figure(figsize=(8.0,10.0))
fig.text(.10,.956,'Correlation flow',fontsize=23,weight='bold',color='#121742')
fig.text(.10,.917,'Each point is one matrix. The pink band marks α below 2.',fontsize=12.8,color='#353d57')
for y,data,title,ticks,ms in [(.554,pub,'Llama Guard 3 1B  ·  published α',[1,14,28,42,56,70,84,98,112],40),(.105,sh,'Shakespeare Guard  ·  α of ΔW',[1,3,6,9,12,15,18,21,24],52)]:
    ax=fig.add_axes([.115,y,.845,.282])
    ax.set_title(title,loc='left',fontsize=15.4,weight='bold',color='#141a3e',pad=12)
    flow(ax,data,ticks,ms)
fig.text(.115,.015,'WeightWatcher.ai  ·  Shakespeare uses Slope-MP, seed '+str(seed)+', step 1,024.',fontsize=11,color='#464b62')
fig.savefig(out/'Shakespeare_Guard_WW_Flow.png',dpi=215)
plt.close(fig)
fig,ax=plt.subplots(figsize=(7,7))
fig.subplots_adjust(left=.135,right=.955,top=.870,bottom=.132)
flow(ax,sh,[1,3,6,9,12,15,18,21,24],46,2.2)
ax.set_title('Shakespeare Guard · Correlation Flow',fontsize=16,pad=29)
ax.text(.50,1.021,'ΔW  ·  Slope-MP  ·  seed '+str(seed)+'  ·  step 1,024',ha='center',transform=ax.transAxes,fontsize=11.8)
ax.legend(loc='upper left',fontsize=10.2,framealpha=1)
fig.savefig(out/'Shakespeare_Guard_DeltaW.png',dpi=220)
