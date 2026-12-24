"""Rebuild all tables and figures from archived layers and paired spectra."""
import json,gzip,shutil,sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, FixedLocator, NullLocator, ScalarFormatter
base=Path('../../data/weightwatcher_ladders/pico')
out=base/'study'
out.mkdir(exist_ok=True)
orig=pd.read_csv(base/'layers.csv.gz')
ids=['size','step','revision','primary','paloma','block']
a=orig[ids+['role','estimator','alpha_valid','num_traps','fit_ok','num_pl_spikes']].rename(columns={'alpha_valid':'alpha'})
assert a.paloma.notna().all() and (a.paloma>0).all()
assert a.groupby(['revision','block','role']).num_traps.nunique().eq(1).all()
assert a.groupby(['size','step','block','role','estimator']).alpha.nunique().max()==1
a['abs_error']=(a.alpha-2).abs()
a.to_csv(out/'native_ppl.csv.gz',index=False)
points=a[a.primary & (a.step>0)].copy()
best=points.loc[points.groupby('size').paloma.idxmin(),['size','step','paloma']]
best.to_csv(out/'best.csv',index=False)
sizes={'tiny':'11M','small':'65M','medium':'181M'}
colors={'tiny':'#007e86','small':'#ca500f','medium':'#6849b0'}
names={'K':'Keys','Q':'Queries','Sum':'Head-summed QK','Matched':'Shape-matched queries'}
labels={'mle':'WWFit / MLE','slope_mp':'Slope-MP'}
def plot(data,role,est,late=False):
    fig,axs=plt.subplots(4,3,figsize=(13,12))
    fig.subplots_adjust(left=.065,right=.985,top=.874,bottom=.083,hspace=.47,wspace=.21)
    sub=data[(data.role==role)&(data.estimator==est)&data.alpha.notna()]
    if late: sub=sub[sub.step>=10000]
    for i,ax in enumerate(axs.flat):
        ax.axhline(2,color='#54677a',ls=(0,(4,3)),lw=1,zorder=0)
        for s,c in colors.items():
            z=sub[(sub['size']==s)&(sub.block==i)]
            if z.empty:continue
            ax.scatter(z.paloma,z.alpha,s=13,color=c,alpha=.55,edgecolors='none')
            b=z[z.step==best.loc[best['size']==s,'step'].iloc[0]]
            ax.scatter(b.paloma,b.alpha,s=60,marker='D',color=c,edgecolor='white',lw=.9,zorder=5)
        ax.set_xscale('log')
        ax.set_xlim((27,600) if late else (25,2500))
        ticks=[30,50,100,200,500] if late else [30,100,300,1000,2000]
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.xaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.grid(alpha=.13)
        ax.set_title(f'Block {i}',loc='left',fontsize=12,color='#172e46',weight='bold')
        ax.spines[['top','right']].set_visible(False)
        ax.spines[['bottom','left']].set_color('#c0cbd4')
        ax.tick_params(labelsize=9,colors='#395168',length=3)
    fig.text(.065,.958,f'Pico   /   {names[role]}',fontsize=23,weight='bold',color='#152e46')
    fig.text(.065,.921,labels[est]+' α by block    •    '+('Steps ≥ 10,000' if late else 'All post-initialization steps')+'    •    Lower perplexity is to the left',fontsize=12,color='#425970')
    handles=[Line2D([],[],marker='o',ls='',ms=8,color=colors[s],label=s.title()+' '+label) for s,label in sizes.items()]
    fig.legend(handles=handles,ncol=3,loc='upper right',bbox_to_anchor=(.99,.988),frameon=False,fontsize=11,handletextpad=.25,columnspacing=1.2)
    fig.text(.52,.038,'Paloma perplexity   ·   log scale',ha='center',fontsize=13)
    fig.text(.52,.012,'Diamonds mark each model’s minimum perplexity. Dashed lines mark α = 2. Each block has its own α scale. Invalid fits are omitted.',ha='center',fontsize=10,color='#425970')
    fig.supylabel('α',x=.008,fontsize=16)
    fig.savefig(out/(role+'_'+est+('_late' if late else '')+'.png'),dpi=145)
    plt.close(fig)
def trends(data,group):
    result=[]
    for key,g in data.groupby(group):
        b=g[g.step==best.loc[best['size']==g['size'].iloc[0],'step'].iloc[0]]
        item=dict(zip(group,key))
        item.update(best_alpha=b.alpha.iloc[0] if len(b) else np.nan)
        for start,suffix in [(1,''),(10000,'_late')]:
            v=g[(g.step>=start)&g.alpha.notna()]
            item['n'+suffix]=len(v)
            if len(v)>=3:
                item['rho_alpha'+suffix]=v.paloma.corr(v.alpha,method='spearman')
                item['rho_distance'+suffix]=v.paloma.corr((v.alpha-2).abs(),method='spearman')
        result.append(item)
    return pd.DataFrame(result)
group=['size','role','estimator','block']
t=trends(points,group)
t.to_csv(out/'layer_trends.csv',index=False)
def summary(t):
    return t.groupby(group[:3]).agg(best_median=('best_alpha','median'),rho=('rho_alpha','median'),
         closer=('rho_distance',lambda x:(x>0).sum()),late_closer=('rho_distance_late',lambda x:(x>0).sum()),blocks=('rho_distance','count')).reset_index()
sm=summary(t)
print(sm.to_string(index=False))
sm.to_csv(out/'overview.csv',index=False)
def trap_summary(z,fields):
    z=z[z.alpha.notna()].copy()
    z['below_two']=z.alpha<2
    z['any_traps']=z.num_traps>0
    return z.groupby(fields+['below_two']).agg(matrices=('alpha','size'),with_traps=('any_traps','sum'),frequency=('any_traps','mean'),total=('num_traps','sum')).reset_index()
trap_summary(points,group).to_csv(out/'traps_by_block.csv',index=False)
traps=trap_summary(points,group[:3])
traps.to_csv(out/'traps.csv',index=False)
z=points.pivot(index=ids+['role'],columns='estimator',values='alpha').reset_index().dropna()
z['delta']=z.slope_mp-z.mle
z['abs_delta']=z.delta.abs()
z['same_side']=(z.slope_mp<2)==(z.mle<2)
z.to_csv(out/'estimator_pairs.csv.gz',index=False)
ez=z.groupby(['size','role','block']).agg(n=('delta','size'),median_delta=('delta','median'),median_abs_delta=('abs_delta','median'),agreement=('same_side','mean'))
ez.to_csv(out/'estimators_by_block.csv')
def gap(data):
    p=data.pivot(index=ids+['estimator'],columns='role',values='alpha').reset_index().dropna()
    p['K_minus_Q']=p.K-p.Q
    return p
native=gap(points)
native.to_csv(out/'native_gaps.csv.gz',index=False)
if 'preview' in sys.argv:
    for role in 'KQ':
        plot(points,role,'slope_mp')
    sys.exit()
# Reconcile all additional spectra against the original checkpoint inventory.
folder=Path('paired' if 'local' in sys.argv else 'incoming')
plan=json.loads((base/'plan.json').read_text())
records=[]
meta=a[ids].drop_duplicates()
assert len(meta)==382*12
with gzip.open(out/'spectra.jsonl.gz','wt',compresslevel=4) as raw:
    for shard,refs in plan.items():
        need={(x['revision'],b) for x in refs for b in range(12)}
        with gzip.open(folder/(shard+'.jsonl.gz'),'rt') as f:
            for line in f:
                r=json.loads(line)
                need.remove((r['revision'],r['block']))
                raw.write(line)
                assert len(r['matched_q'])==3 and len(r['heads'])==12
                for role,arr in [('Sum',[r['combined']]),('Head',r['heads']),('Matched',r['matched_q'])]:
                    for i,u in enumerate(arr):
                        assert len(u['spectrum'])==u['shape'][0]
                        for est in labels:
                            v=u[est]
                            records.append(dict(revision=r['revision'],block=r['block'],role=role,index=i,kv_head=i//3 if role=='Head' else None,
                                estimator=est,rank=len(u['spectrum']),stable_rank=u['stable_rank'],alpha=v['alpha'],status=v['status'],D=v.get('D'),tail=v.get('tail')))
        assert not need
m=pd.DataFrame(records).merge(meta,on=['revision','block'],validate='many_to_one')
assert len(m)==382*12*16*2
assert m.status.isin(['success','failed']).all(),m.status.value_counts()
m.to_csv(out/'products_and_controls.csv.gz',index=False)
m.groupby(['size','role','estimator']).alpha.agg(attempted='size',valid='count').to_csv(out/'fit_coverage.csv')
p=m[m.primary & (m.step>0)].copy()
sums=p[p.role=='Sum'].copy()
heads=p[p.role=='Head'].copy()
assert heads[heads['size']=='tiny']['rank'].eq(8).all()
ht=trends(heads,group+['index'])
ht.to_csv(out/'head_trends.csv',index=False)
st=trends(sums,group)
st.to_csv(out/'summed_trends.csv',index=False)
sts=summary(st)
sts.to_csv(out/'summed_summary.csv',index=False)
print(sts.to_string(index=False))
ctrl=p[p.role=='Matched'].pivot(index=ids+['estimator'],columns='index',values='alpha').reset_index()
ctrl['matched_q']=ctrl[[0,1,2]].median(axis=1,skipna=False)
ctrl=ctrl.rename(columns={i:f'Q{i}' for i in range(3)})
both=native.merge(ctrl,on=ids+['estimator'],validate='one_to_one')
both['K_minus_matched']=both.K-both.matched_q
both['absolute_gap_change']=both.K_minus_matched.abs()-both.K_minus_Q.abs()
both.to_csv(out/'geometry_pairs.csv.gz',index=False)
both=both.dropna(subset=['matched_q'])
def geometry(g,fields):
    return g.groupby(fields).agg(n=('K','size'),median_gap=('K_minus_Q','median'),matched_gap=('K_minus_matched','median'),
          median_abs_change=('absolute_gap_change','median'),fraction_narrower=('absolute_gap_change',lambda x:(x<0).mean())).reset_index()
geometry(both.merge(best,on=['size','step','paloma']),['size','estimator']).to_csv(out/'geometry_best.csv',index=False)
geo=geometry(both,['size','estimator'])
print(geo.to_string(index=False))
geo.to_csv(out/'geometry.csv',index=False)
geometry(both,['size','estimator','block']).to_csv(out/'geometry_by_block.csv',index=False)
ctrl['role']='Matched'
ctrl['alpha']=ctrl.matched_q
trends(ctrl,group).to_csv(out/'matched_trends.csv',index=False)
for e in labels:
    for role in 'KQ':
        plot(points,role,e)
        plot(points,role,e,True)
    plot(sums,'Sum',e)
    plot(ctrl,'Matched',e)
def table(data,fields):
    return ['| '+' | '.join(fields)+' |','|'+'---|'*len(fields)]+['| '+' | '.join(f'{x:.3f}' if isinstance(x,float) else str(x) for x in row)+' |' for row in data[fields].itertuples(index=False,name=None)]
lines=['# Pico attention spectra and Paloma perplexity','',
'The [analysis run](https://github.com/CalculatedContent/rg_optimizers/actions/runs/51484906728) used all 382 snapshots from the [original manifest](../plan.json). Each model has 12 blocks. The three extra saves at 50k repeat the native α values. They remain in the archive. For plots and summaries we use the later save once per step and exclude initialization (376 trained model-step pairs).',
'',
'The x axis is the checkpoint author’s pico-paloma-tinsy perplexity, on a logarithmic scale. Diamonds mark the lowest observed perplexity for each model. The y axis is a single matrix fit. Each block has its own vertical scale. Missing estimates stay missing. Models are compared within their own trajectories. Serially correlated checkpoint counts are descriptive.',
'',*table(best,['size','step','paloma']),'',
'## Native projections','',
'![Keys](K_slope_mp.png)','![Queries](Q_slope_mp.png)','',
'[MLE keys](K_mle.png) · [MLE queries](Q_mle.png) · [Late keys](K_slope_mp_late.png) · [Late queries](Q_slope_mp_late.png) · [All measurements](native_ppl.csv.gz) · [Block statistics](layer_trends.csv)','',
'Best median is the median across blocks at the lowest perplexity. Rho is the median of per-block Spearman correlations between α and perplexity. Closer counts blocks with positive rank correlation between |α − 2| and perplexity. Late closer repeats that test from step 10,000 onward. A positive coefficient measures a tendency toward 2 as perplexity falls, without requiring monotonicity or convergence.',
'',*table(sm,list(sm.columns)),'',
'## Correlation traps','',
'Each entry counts block-step observations conditional on a valid native fit. A trap event means at least one WW randomized-spectrum spike. Both estimators share the same trap measurement. Empty strata are omitted. Sparse events and shared training history limit interpretation.',
'',*table(traps,list(traps.columns)),'','[By block](traps_by_block.csv)','',
'## Estimator agreement','',
'Paired differences use Slope-MP minus MLE on identical block-steps with two valid fits. Agreement measures whether both fall on the same side of the strict α < 2 threshold.',
'',*table(z.groupby(['size','role']).agg(n=('delta','size'),median_delta=('delta','median'),median_abs_delta=('abs_delta','median'),agreement=('same_side','mean')).reset_index(),['size','role','n','median_delta','median_abs_delta','agreement']),'',
'[By block](estimators_by_block.csv) · [All pairs](estimator_pairs.csv.gz)','',
'## Geometry control','',
'For each of four KV groups, select query head 0, 1 or 2 within that group. Stacking corresponding selections produces three disjoint query matrices with the same dimensions as K. Compare K to the median of all three valid α estimates. Require both native fits and all three subfits. Gaps are K minus Q at the same block and checkpoint. Negative absolute change means the gap shrank. Subselection also changes correlations, so this cannot isolate shape causally.',
'',*table(geo,list(geo.columns)),'','[At the best checkpoint](geometry_best.csv) · [By block](geometry_by_block.csv) · [Paired rows](geometry_pairs.csv.gz) · [Controlled Q](Matched_slope_mp.png)','',
'## Grouped-query products','',
'The [implementation check](https://github.com/CalculatedContent/rg_optimizers/actions/runs/51484805047) confirms three adjacent queries share one key. Using input-by-output weights, each static product is W_Q,h W_K,floor(h/3)ᵀ divided by √d for head width d. With PyTorch storage this is q.T @ k / √d. This is the position-neutral bilinear operator before softmax. It excludes token activations and relative rotary phases.',
'',
'We evaluate every head and also the sum of 12 products, equivalent to the expanded weight product with each key repeated three times. The sum is a diagnostic. Actual attention uses separate head scores. QR reduction yields the exact nonzero singular values and excludes structural null modes. We checked against direct SVD on the first block of the first snapshot of each batch. Slope-MP uses the square reduced core as a reference, so product α is exploratory and has a different spectral null from raw weights. Tiny has eight modes per head, below the Slope-MP minimum of 12. Its individual MLE fits also have very little data. The sums have 32, 128 and 256 modes.',
'',*table(sts,list(sts.columns)),'',
'[Summed Slope-MP](Sum_slope_mp.png) · [Summed MLE](Sum_mle.png) · [Head statistics](head_trends.csv) · [Coverage](fit_coverage.csv) · [Product and control fits](products_and_controls.csv.gz) · [Squared singular values and diagnostics](spectra.jsonl.gz)','',
'The [scripts](../../../../experiments/ww_pico) pin WeightWatcher 0.9.4. The weight downloads were temporary and checked against the original SHA-256 values. No training was performed.']
(out/'README.md').write_text('\n'.join(lines)+'\n')
