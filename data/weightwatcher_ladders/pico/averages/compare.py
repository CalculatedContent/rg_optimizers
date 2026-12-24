"""Reproduce the pooled K/Q weighting comparison from archived Pico native metrics."""
import gzip,json
from pathlib import Path
import numpy as np,pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator,FixedLocator,FuncFormatter,NullLocator
here=Path(__file__).resolve().parent
base=here.parent if (here.parent/'native.jsonl.gz').exists() else here
w=pd.read_csv(here/'Shakespeare_rank_weights.csv').sort_values('rank_descending').weight.to_numpy()
assert len(w)==36 and np.isclose(w.sum(),1)
w24=np.diff(np.interp(np.linspace(0,1,25),np.linspace(0,1,37),np.r_[0,w.cumsum()]))
assert np.isclose(w24.sum(),1) and min(w24)>0
pd.DataFrame({'position':np.arange(1,25),'weight':w24}).to_csv(here/'Pico_rank_weights.csv',index=False)
data=[]
for r in map(json.loads,gzip.open(base/'native.jsonl.gz')):
    m=r['metrics']
    assert m['M']==m['matrix_rank'] and m['entropy']>0
    er=np.exp(m['entropy']*np.log(m['matrix_rank']+1e-10))
    data.append((r['revision'],r['block'],r['role'],r['estimator'],er,m['alpha'] if m['fit_ok'] else np.nan,m['num_pl_spikes']/m['N']))
x=pd.DataFrame(data,columns=['revision','block','role','estimator','effective_rank','alpha','tail'])
assert len(x)==18336 and x.groupby(['revision','block','role']).effective_rank.nunique().max()==1
keys=['revision','estimator']
x=x.sort_values(keys+['effective_rank','role','block'],ascending=[True,True,False,True,True])
assert x.groupby(keys).size().eq(24).all()
x['position']=x.groupby(keys).cumcount()+1
x['profile']=w24[x.position-1]
ref=pd.read_csv(here/'Pico_KQ_tail.csv')
rows=[]
for key,g in x.groupby(keys):
    t=g.dropna(subset=['alpha'])
    row=dict(zip(keys,key))
    row['n']=len(t)
    for label,weight in [('tail','tail'),('erwam','profile'),('direct','effective_rank')]:
        v=t[weight]/t[weight].sum()
        row[label]=t.alpha@v if len(t) else np.nan
        row[label+'_K_share']=v[t.role=='K'].sum() if len(t) else np.nan
    rows.append(row)
d=ref[['size','step','primary','revision','paloma','estimator','alpha','nK','nQ']].merge(pd.DataFrame(rows),on=keys,validate='one_to_one')
assert len(d)==764 and (d.nK+d.nQ==d.n).all()
np.testing.assert_allclose(d.alpha,d['tail'],atol=1e-10,equal_nan=True)
d.drop(columns='alpha').to_csv(here/'Pico_KQ_weighting.csv',index=False)
x.to_csv(here/'Pico_rank_audit.csv.gz',index=False)
p=d[d.primary & (d.step>0)]
assert len(p)==752 and p.n.min()>0
methods={'tail':('Tail fraction','#c44e19'),'erwam':('ERWAM','#006ab0'),'direct':('Direct rank','#00816e')}
stats=[]
for (s,e),g in p.groupby(['size','estimator']):
    best=g.loc[g.paloma.idxmin()]
    for k in methods:
        r=dict(size=s,estimator=e,method=k,best_ppl=best.paloma,step=best.step,alpha_best=best[k],K_share=best[k+'_K_share'])
        for label,t in [('all',g),('full24',g[g.n==24]),('late',g[g.step>=10000])]:
            r['rho_'+label]=t.paloma.corr(t[k],method='spearman')
            r['rho_dist_'+label]=t.paloma.corr((t[k]-2).abs(),method='spearman')
        stats.append(r)
stats=pd.DataFrame(stats)
stats.to_csv(here/'Pico_rank_stats.csv',index=False)
print(stats.iloc[:,:9].round(4).to_string(index=False))
def graph(mode):
    fig,axes=plt.subplots(3,2,figsize=(12,11))
    fig.subplots_adjust(left=.092,right=.972,top=.835,bottom=.1,wspace=.17,hspace=.40)
    fig.text(.038,.95,'Pico   /   Mean α for keys and queries',fontsize=21,color='#122f49',weight='bold')
    fig.text(.038,.906,{'trained':'All trained checkpoints','best':'100 lowest perplexities per model','direct':'Direct effective rank vs. tail fraction'}[mode]+'   •   Lower perplexity is to the left',fontsize=12,color='#425b72')
    which=['tail','direct' if mode=='direct' else 'erwam']
    fig.legend(handles=[Line2D([],[],marker='o',ls='',color=methods[k][1],label=methods[k][0],ms=8) for k in which],loc='upper right',bbox_to_anchor=(.985,.935),frameon=False,ncol=2)
    for i,(size,title) in enumerate([('tiny','Tiny 11M'),('small','Small 65M'),('medium','Medium 181M')]):
        subset=p[p['size']==size].sort_values('paloma')
        if mode=='best':subset=subset.groupby('estimator').head(100)
        low=min(subset[which].min().min(),2)
        high=max(subset[which].max().max(),2)
        for j,(est,name) in enumerate([('mle','MLE'),('slope_mp','Slope-MP')]):
            ax=axes[i,j]
            z=subset[subset.estimator==est]
            ax.set_title(title+'   /   '+name,loc='left',color='#16354e',fontsize=13,weight='bold',pad=8)
            ax.axhline(2,color='#394b5d',lw=1,ls='--',zorder=0)
            for k in which:
                color=methods[k][1]
                for full,h in z.groupby(z.n==24):
                    ax.scatter(h.paloma,h[k],s=20 if full else 34,alpha=.68 if full else 1,facecolors=color if full else 'none',edgecolors='none' if full else color,lw=1)
                ax.scatter(z.iloc[0].paloma,z.iloc[0][k],marker='D',s=77,color=color,edgecolors='white',lw=1,zorder=4)
            if mode!='best':
                ax.set_xscale('log')
                ax.xaxis.set_major_locator(FixedLocator([[150,300,600,1200,2000],[50,100,200,400,800],[30,80,200,500,1200]][i]))
                ax.xaxis.set_major_formatter(FuncFormatter(lambda n,_: f'{n:g}'))
                ax.xaxis.set_minor_locator(NullLocator())
            else:ax.xaxis.set_major_locator(MaxNLocator(6))
            ax.set_ylim(low-.09*(high-low),high+.09*(high-low))
            ax.yaxis.set_major_locator(MaxNLocator(6))
            ax.grid(alpha=.13)
            ax.spines[['right','top']].set_visible(False)
            ax.spines[['bottom','left']].set_color('#c3cdd8')
            ax.tick_params(colors='#415971')
            if j==0:ax.set_ylabel('Mean α')
    fig.text(.52,.05,'Paloma perplexity'+('   ·   log scale' if mode!='best' else ''),ha='center',fontsize=12)
    fig.text(.52,.017,'Diamonds mark minimum perplexity. Dashed lines mark α = 2. Open circles indicate fewer than 24 valid fits.',ha='center',fontsize=10,color='#415971')
    fig.savefig(here/f'Pico_rank_{mode}.png',dpi=155)
    plt.close(fig)
for mode in ['trained','best','direct']:graph(mode)
