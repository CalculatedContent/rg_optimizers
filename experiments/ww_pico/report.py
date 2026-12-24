"""Validate the entire pinned Pico inventory, archive raw metrics, draw trajectories."""
import os, json, gzip, shutil
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.ticker import MaxNLocator
src=Path('incoming')
dest=Path('../../data/weightwatcher_ladders/pico')
dest.mkdir(parents=True,exist_ok=True)
plan=json.loads((src/'plan.json').read_text())
shutil.copy(src/'plan.json',dest)
rows=[]
with gzip.open(dest/'native.jsonl.gz','wt') as raw:
    for part,snaps in plan.items():
        expected={(r['revision'],r['step'],r['size'],b,k,e) for r in snaps
                  for b in range(12) for k in 'KQ' for e in ['mle','slope_mp']}
        with gzip.open(src/(part+'.jsonl.gz'),'rt') as f:
            for line in f:
                raw.write(line)
                d=json.loads(line)
                expected.remove(tuple(d[x] for x in ['revision','step','size','block','role','estimator']))
                m=d.pop('metrics')
                d.pop('aliases')
                d['rows'],d['columns']=d.pop('shape')
                for k in ['alpha','D','sigma','xmin','num_pl_spikes','num_traps','ERG_gap','analysis_complete','analysis_error','fit_ok','status']:
                    d[k]=m.get(k)
                rows.append(d)
        assert not expected, list(expected)[:2]
df=pd.DataFrame(rows)
assert df.analysis_complete.eq(True).all(),df.analysis_error.value_counts()
assert df.groupby('revision').sha256.nunique().eq(1).all()
# Inventory order is newest first within a step on the primary training branch.
df['primary']=~df.duplicated(['size','step','role','block','estimator'])
df['alpha_valid']=df.alpha.where(df.fit_ok.eq(True))
df['distance']=(df.alpha_valid-2).abs()
df['tokens_nominal']=df.step*1024*2048
df.sort_values(['size','step','block','role','estimator'],inplace=True,kind='stable')
df.to_csv(dest/'layers.csv.gz',index=False)
df.drop_duplicates('revision')[['size','step','primary','revision','sha256','repo','branch','paloma']].to_csv(dest/'checkpoints.csv',index=False)
main=df[df.primary]
stats=[]
for (size,role,block,est),g in main.groupby(['size','role','block','estimator']):
    g=g[g.step>0]
    valid=g.dropna(subset=['alpha_valid'])
    stats.append(dict(size=size,role=role,block=block,estimator=est,n=len(valid),
        first_10k=g[g.step<=10000].alpha_valid.median(),last_10k=g[g.step>g.step.max()-10000].alpha_valid.median(),
        first_abs=g[g.step<=10000].distance.median(),last_abs=g[g.step>g.step.max()-10000].distance.median(),
        final=g.alpha_valid.iloc[-1],rho_alpha=valid.step.corr(valid.alpha_valid,method='spearman'),
        rho_distance=valid.step.corr(valid.distance,method='spearman')))
st=pd.DataFrame(stats)
st.to_csv(dest/'trends.csv',index=False)
colors={'K':'#0066a1','Q':'#c45414'}
sizes={'tiny':'11M','small':'65M','medium':'181M'}
for est,title in [('slope_mp','Slope-MP'),('mle','WWFit / MLE')]:
    fig,axes=plt.subplots(3,2,figsize=(14,10))
    cmap=plt.get_cmap('RdBu_r').copy()
    cmap.set_bad('#b4b8bf')
    norm=TwoSlopeNorm(vmin=1,vcenter=2,vmax=4 if est=='slope_mp' else 6)
    for i,(size,label) in enumerate(sizes.items()):
        subset=main[(main['size']==size)&(main.estimator==est)]
        for j,k in enumerate('KQ'):
            a=axes[i,j]
            z=subset[subset.role==k].pivot(index='block',columns='step',values='alpha_valid')
            im=a.imshow(z.to_numpy(),aspect='auto',cmap=cmap,norm=norm,origin='lower',interpolation='nearest')
            a.set_yticks(range(12))
            a.set_ylabel('Block')
            a.set_title(f'Pico {size.title()}   {label}    /    '+('Keys' if k=='K' else 'Queries'),loc='left',color=colors[k],weight='bold')
            a.set_xticks([0,25,50,75,100,len(z.columns)-1])
            if i==2:a.set_xlabel('Training step (thousands)')
    fig.subplots_adjust(left=.06,right=.89,top=.90,bottom=.09,hspace=.39)
    fig.colorbar(im,cax=fig.add_axes([.915,.22,.016,.58]),extend='both',label='Fitted α')
    fig.suptitle(f'Pico   /   {title} α by block and training step',x=.06,ha='left',fontsize=19,weight='bold')
    fig.text(.06,.015,'White marks α = 2. Gray indicates an invalid fit. Colors saturate at the scale limits. Step 50k uses the later save.')
    fig.savefig(dest/(est+'.png'),dpi=160)
    plt.close(fig)
    for size,label in sizes.items():
        fig,axes=plt.subplots(4,3,figsize=(15,11),sharex=True)
        part=df[(df['size']==size)&(df.estimator==est)]
        for b,a in enumerate(axes.flat):
            a.axhline(2,ls='--',color='#606976',lw=1)
            for k in 'KQ':
                z=part[(part.block==b)&(part.role==k)]
                g=z[z.primary]
                other=z[~z.primary]
                a.plot(g.step/1000,g.alpha_valid,color=colors[k],lw=1.25,label=k)
                a.scatter(other.step/1000,other.alpha_valid,color=colors[k],marker='x',s=42)
            a.set_title('Block '+str(b),loc='left',weight='bold')
            a.grid(alpha=.14)
            a.yaxis.set_major_locator(MaxNLocator(nbins=5))
            a.spines[['top','right']].set_visible(False)
        axes[0,0].legend(ncol=2,frameon=False)
        fig.suptitle(f'Pico {size.title()}   {label}   /   {title} α by block',x=.055,ha='left',fontsize=19,weight='bold')
        fig.subplots_adjust(left=.055,right=.985,top=.91,bottom=.09,hspace=.35)
        fig.text(.055,.022,'Training steps (thousands)   •   Dashed line at α = 2   •   × alternate save at 50k   •   Separate vertical scales   •   Gaps indicate invalid fits')
        fig.savefig(dest/(size+'_'+est+'.png'),dpi=150)
        plt.close(fig)
lines=['# Pico key and query spectra','',
       f'[{len(plan)} analysis jobs](https://github.com/CalculatedContent/rg_optimizers/actions/runs/{os.getenv("GITHUB_RUN_ID")}) measured {df.revision.nunique()} weight snapshots. Each has 12 blocks, two projections and two estimators.',
       '', '![Slope-MP](slope_mp.png)','', '![MLE](mle.png)','',
       '|Model|Estimator|Projection|Valid fits / attempts|Median final α|Blocks trending closer to 2 / measurable|',
       '|---|---|---|---:|---:|---:|']
for (s,e,k),g in df.groupby(['size','estimator','role']):
    t=st[(st['size']==s)&(st.estimator==e)&(st.role==k)]
    lines.append(f'|[{s}](./{s}_{e}.png)|{e}|{k}|{g.alpha_valid.count()} / {len(g)}|{t.final.median():.3f}|{(t.rho_distance<0).sum()} / {t.rho_distance.count()}|')
lines.extend(['','## Reading the results','',
'Each row links to twelve block plots. Blue shows keys and orange shows queries. Each fit uses the full native matrix, with four KV heads and twelve query heads. The smaller K sample size can affect fit quality. No tail weighting is applied.',
'',
'The trend counts use negative Spearman correlation between step and |α − 2| after initialization. Each model contributes its own full time range. These counts describe direction only. Endpoint medians use valid layers at the last step. Coverage includes both saves at step 50,000. The later training-branch save defines the main series and the alternate is marked with a cross. Invalid fits stay missing in plots and summaries.',
'',
'## Files','',
'- [trends.csv](trends.csv) has one row per block, role, model and estimator. Early and late windows each span 10,000 steps.',
'- [checkpoints.csv](checkpoints.csv) records immutable revisions, weight SHA-256 and available author Paloma scores. Scores are step-level metadata and cannot distinguish alternate saves.',
'- [layers.csv.gz](layers.csv.gz) contains individual measurements and fit flags. Use alpha_valid for analysis.',
'- [native.jsonl.gz](native.jsonl.gz) contains paired native WeightWatcher metrics including traps, ERG and fit diagnostics.',
'- [plan.json](plan.json) maps each checkpoint to its source. Identical files at the same step are recorded as aliases. The runners download only safetensors weights and metadata. Raw weights are temporary.',
'',
'WeightWatcher 0.9.4 at 8fcfe6d1b358b790921ea4e2d8050686bf1963d6 uses the paired protocol from the DataDecide and Pythia ladder. See [analysis code](../../../experiments/ww_pico).'])
# Matched-step comparisons avoid giving Tiny an extra thousand steps.
last=min(main.groupby('size').step.max())
paired=main[main.step==last].pivot(index=['size','block'],columns=['estimator','role'],values='alpha_valid')
paired.columns=['_'.join(x) for x in paired.columns]
paired.to_csv(dest/'matched.csv')
fig,axs=plt.subplots(2,3,figsize=(14,7.3),sharex=True,sharey='row')
for i,(est,title) in enumerate([('slope_mp','Slope-MP'),('mle','WWFit / MLE')]):
    for j,(size,label) in enumerate(sizes.items()):
        ax=axs[i,j]
        ax.axhline(2,color='#6c7280',ls='--',lw=1.1)
        for role in 'KQ':
            ax.plot(range(12),paired.loc[size][est+'_'+role].reindex(range(12)),marker='o',ms=4,lw=2,
                    color=colors[role],label='Keys' if role=='K' else 'Queries')
        if j==0:ax.set_ylabel(title+'   α')
        if i==0:ax.set_title(size.title()+'   /   '+label,loc='left',weight='bold',fontsize=14)
        if i==1:ax.set_xlabel('Block')
        ax.set_xticks(range(12))
        ax.spines[['top','right']].set_visible(False)
        ax.grid(axis='y',alpha=.16)
fig.subplots_adjust(top=.83,bottom=.12,left=.07,right=.98,hspace=.2,wspace=.11)
fig.suptitle(f'Pico   /   Key and query α at step {last:,}',x=.07,ha='left',fontsize=19,weight='bold')
fig.legend(*axs[0,0].get_legend_handles_labels(),frameon=False,loc='upper right',ncol=2,fontsize=13)
fig.text(.07,.018,'All models at the same training step. Each point is one projection. Dashed lines mark α = 2. Invalid fits are omitted.')
fig.savefig(dest/'matched.png',dpi=165)
plt.close(fig)
lines[3:3]=['![Matched endpoint](matched.png)','',f'[Per-block estimates](matched.csv) at the last shared step ({last:,}). Tiny has one additional checkpoint.','']
print(paired.round(3).to_string())
(dest/'README.md').write_text('\n'.join(lines)+'\n')
print('\n'.join(lines[:24]))
