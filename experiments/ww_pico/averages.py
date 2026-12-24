"""Five native K/Q alpha averages. Run with python averages.py from this folder."""
from pathlib import Path
import json, gzip, math, statistics
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullLocator, FuncFormatter, MaxNLocator

base=Path(__file__).resolve().parents[2]/'data/weightwatcher_ladders/pico'
out=base/'averages'
out.mkdir(exist_ok=True)
a=pd.read_csv(base/'layers.csv.gz')
manifest=pd.read_csv(base/'checkpoints.csv')
keys=['revision','role','estimator']
assert len(a)==382*48 and not a.duplicated(keys+['block']).any()
assert set(a.revision)==set(manifest.revision) and a.analysis_complete.all()
assert (a.paloma>0).all() and a.fit_ok.equals(a.alpha_valid.notna())
assert (a.columns.size>0) and (a.rows<=a['columns']).all()
assert a.groupby(['size','step','role','estimator','block']).alpha_valid.nunique().max()==1
# Validate the dimensions, counts and KS field against the archived native records.
with gzip.open(base/'native.jsonl.gz') as f:
    rows=[]
    for rec in map(json.loads,f):
        m=rec['metrics']
        rows.append([rec[k] for k in keys+['block']]+[m['N'],m['num_pl_spikes'],m['D']])
raw=pd.DataFrame(rows,columns=keys+['block','N','k','ks'])
a=a.merge(raw,on=keys+['block'],validate='one_to_one')
assert len(a)==18336 and (a.N==a['columns']).all()
v=a[a.fit_ok]
assert np.allclose(v.D,v.ks) and np.allclose(v.k,v.num_pl_spikes)
assert (v.D>0).all() and (v.k>0).all() and (v.alpha_valid>1).all()
methods={'arithmetic':'Arithmetic','inverse_ks':'Inverse KS','tail_fraction':'Tail fraction','harmonic':'Harmonic','rg_multiplicative':'RG multiplicative'}
sizes={'tiny':'Tiny   11M','small':'Small   65M','medium':'Medium   181M'}
colors={'mle':'#bd4b1d','slope_mp':'#0068ae'}
a['inverse_ks']=1/a.ks.where(a.fit_ok)
a['tail_fraction']=a.k.where(a.fit_ok)/a.N
for col in ['inverse_ks','tail_fraction']:
    a[col+'_share']=a[col]/a.groupby(keys)[col].transform('sum')
a[['size','step','revision','primary','paloma','block','role','estimator','fit_ok','alpha_valid','D','k','N','inverse_ks_share','tail_fraction_share']].to_csv(out/'layer_weights.csv.gz',index=False)
rows=[]
for _,g in a.groupby(keys):
    assert set(g.block)==set(range(12)) and len(g)==12 and g.paloma.nunique()==1
    r=g.iloc[0][['size','step','revision','primary','paloma','role','estimator']].to_dict()
    t=g[g.fit_ok]
    x=t.alpha_valid.to_numpy()
    r.update(n_valid=len(x),missing_blocks=','.join(map(str,sorted(g[~g.fit_ok].block))))
    if len(x):
        y=[np.mean(x),np.average(x,weights=1/t.D),np.average(x,weights=t.k/t.N),1/np.mean(1/x),np.exp(np.mean(np.log(x)))]
        check=[statistics.mean(x),x@t.inverse_ks_share.to_numpy(),x@t.tail_fraction_share.to_numpy(),statistics.harmonic_mean(x),math.prod(x)**(1/len(x))]
        np.testing.assert_allclose(y,check,rtol=1e-11)
        assert min(x)-1e-10<=min(y) and max(y)<=max(x)+1e-10 and y[3]<=y[4]+1e-10<=y[0]+2e-10
    else:y=[np.nan]*5
    rows.append({**r,**dict(zip(methods,y))})
d=pd.DataFrame(rows).sort_values(['size','step','role','estimator','primary'])
assert len(d)==1528
d.to_csv(out/'averages.csv',index=False)
p=d[d.primary]
assert len(p)==379*4 and not p.duplicated(['size','step','role','estimator']).any()
assert p.loc[p.step>0,'n_valid'].min()>0
groups=['size','role','estimator']
b=p.loc[p.groupby(groups).paloma.idxmin()].copy()
assert b.n_valid.eq(12).all()
b.to_csv(out/'best.csv',index=False)
tr=[]
for key,g in p.groupby(groups):
    for scope,sel in [('post_init',g.step>0),('complete', (g.step>0)&(g.n_valid==12)),('late',g.step>=10000),('all',g.step>=0)]:
        for method in methods:
            z=g.loc[sel].dropna(subset=[method])
            tr.append({**dict(zip(groups,key)), 'scope':scope,'method':method,'n':len(z),
                'rho_alpha':z.paloma.corr(z[method],method='spearman'),
                'rho_distance':z.paloma.corr((z[method]-2).abs(),method='spearman')})
tr=pd.DataFrame(tr)
tr.to_csv(out/'correlations.csv',index=False)
def scatter(role,window):
    fig,axs=plt.subplots(5,3,figsize=(13.5,14.2))
    fig.subplots_adjust(left=.167,right=.982,top=.862,bottom=.074,hspace=.35,wspace=.185)
    fig.text(.027,.956,'Pico   /   Mean α   /   '+('Keys' if role=='K' else 'Queries'),fontsize=24,weight='bold',color='#142d45')
    handles=[Line2D([],[],color=c,marker='o',ls='',ms=8,label=l) for c,l in zip(colors.values(),['MLE','Slope-MP'])]
    fig.legend(handles=handles,ncol=2,frameon=False,loc='upper right',bbox_to_anchor=(.98,.989),fontsize=13)
    note={'all':'All steps, including initialization','trained':'All trained checkpoints','late':'Step 10,000 onward'}[window]
    fig.text(.028,.922,note+'    /    Lower perplexity is to the left    /    Diamonds mark minimum perplexity',fontsize=12,color='#445e74')
    for j,(size,title) in enumerate(sizes.items()):
        data=d[(d.role==role)&(d['size']==size)&(d.step>={'all':0,'trained':1,'late':10000}[window])]
        lo,hi=data.paloma.min(),data.paloma.max()
        if window=='all':ticks=[{'tiny':150,'small':50,'medium':30}[size],300,2000,10000,50000]
        elif window=='trained':ticks={'tiny':[150,300,600,1200,2000],'small':[50,100,200,400,800],'medium':[30,80,200,500,1200]}[size]
        else:ticks={'tiny':[150,200,300,400,550],'small':[43,48,53,60,65],'medium':[31,35,40,45,50]}[size]
        for i,(method,label) in enumerate(methods.items()):
            ax=axs[i,j]
            if i==0:ax.set_title(title,weight='bold',fontsize=15,color='#142d45',pad=12)
            if j==0:ax.text(-.195,.5,label.replace(' ','\n'),ha='right',va='center',transform=ax.transAxes,fontsize=12,color='#142d45',weight='bold')
            ax.axhline(2,color='#526475',ls='--',lw=1,zorder=0)
            for est,c in colors.items():
                z=data[data.estimator==est].dropna(subset=[method])
                for valid,grp in z.groupby(z.n_valid==12):
                    ax.scatter(grp.paloma,grp[method],s=16 if valid else 30,edgecolors='none' if valid else c,
                          facecolors=c if valid else 'none',lw=.95,alpha=.63 if valid else 1)
                best=z.loc[z.paloma.idxmin()]
                ax.scatter(best.paloma,best[method],s=64,marker='D',facecolor=c,edgecolor='white',lw=.9,zorder=5)
            ax.set_xscale('log')
            pad=(hi/lo)**.063
            ax.set_xlim(lo/pad,hi*pad)
            ax.xaxis.set_major_locator(FixedLocator(ticks))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda n,_: f'{n:g}'))
            ax.xaxis.set_minor_locator(NullLocator())
            if window=='all':
                ax.set_yscale('log')
                ax.yaxis.set_major_locator(FixedLocator([1.5,2,3,5,10,20,40]))
                ax.yaxis.set_major_formatter(FuncFormatter(lambda n,_: f'{n:g}'))
                ax.yaxis.set_minor_locator(NullLocator())
            else:ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
            ax.grid(alpha=.13)
            ax.spines[['top','right']].set_visible(False)
            ax.spines[['bottom','left']].set_color('#bbc9d2')
            ax.tick_params(labelsize=9,colors='#435871',length=3)
    fig.text(.56,.035,'Paloma perplexity   ·   log scale',ha='center',fontsize=13)
    fig.text(.53,.012,'Dashed line at mean α = 2. Open circles indicate fewer than 12 valid layers. '+('Both axes use log scales.' if window=='all' else 'Panel scales vary.')+' Duplicate saves overlap.',ha='center',color='#425970',fontsize=10)
    fig.savefig(out/f'{role}_{window}.png',dpi=150)
    plt.close(fig)
for role in 'KQ':
    for window in ['trained','all','late']:scatter(role,window)

def table(frame):
    return ['| '+' | '.join(frame.columns)+' |','|'+'---|'*len(frame.columns)]+['| '+' | '.join(f'{v:.4f}' if isinstance(v,float) else str(v) for v in row)+' |' for row in frame.itertuples(index=False,name=None)]
s=tr[tr.scope=='post_init']
assert len(s)==60 and s.rho_alpha.min()>0
lines=['# Pico mean α and Paloma perplexity','',
'All 60 within-model Spearman correlations of mean α with perplexity are positive after initialization. Lower α can mean a larger deviation from 2. For Tiny queries, every Slope-MP mean has a negative correlation between absolute distance from 2 and perplexity. Checkpoints are serially dependent, and the trends are descriptive.','',
'## All checkpoints','',
'![Keys](K_all.png)','![Queries](Q_all.png)','',
'## Training detail','',
'[All trained keys](K_trained.png) · [All trained queries](Q_trained.png) · [Keys from 10k](K_late.png) · [Queries from 10k](Q_late.png)','',
'## At each model’s lowest observed perplexity','',*table(b[["size","step","paloma","role","estimator",*methods]]),'',
'## Spearman correlation between mean α and perplexity after initialization','',
*table(s.pivot(index=groups,columns="method",values="rho_alpha")[list(methods)].reset_index()),'',
'## Method and audit','',
'Each mean is across the valid native blocks of one projection, model, revision and estimator. No clipping or pooling across K and Q. Arithmetic uses equal weights. Inverse KS uses normalized 1/D as a fit-quality proxy, without a tail factor. D is the native WeightWatcher distance, not a calibrated confidence probability. Tail fraction uses normalized k/N, where k is num_pl_spikes and N is the larger matrix dimension, constant within each group. Harmonic uses the reciprocal of the mean reciprocal. RG multiplicative uses exp(mean(log(α))).',
'',
'All 382 weight saves are included. Each model has two saves at 50k with identical native α. Statistics use one primary save per step, giving 379 model-steps including three initializations. All 18,336 native records were checked for coverage and all valid input weights checked against the archived native metrics. Every mean was checked with an independent arithmetic expression. The original per-checkpoint Paloma scores are used directly.',
'',
'Of 1,528 projection-estimator groups, 1,503 have all 12 fits, 23 have partial coverage, and two (Tiny K and Q at step 0 with Slope-MP) have no valid fit. Those two groups retain missing means. The all-step panels show the initial MLE and available Slope-MP estimates. Vertical and horizontal limits vary by panel.',
'',
'- [averages.csv](averages.csv) has all five means, revision, valid count, missing blocks, and perplexity.',
'- [best.csv](best.csv) shows the 12 combinations at minimum perplexity.',
'- [layer_weights.csv.gz](layer_weights.csv.gz) includes normalized shares and fit inputs.',
'- [correlations.csv](correlations.csv) covers all steps, post-initialization, complete 12-fit post-initialization, and step 10,000 onward. Positive rho_distance means |mean α − 2| tends to shrink as perplexity falls.',
'- [Reproduction code](../../../../experiments/ww_pico/averages.py) reads the original [Pico archive](../).']
(out/'README.md').write_text('\n'.join(lines)+'\n')
