"""Analyze two paired 20k–100k Tiny Shakespeare continuations.

python analyze_cohort.py --runs runs --output analysis --sgdm-seeds original_seeds.csv

Each runs/{native,modified}/seed_1340 ... seed_1344 directory contains
per_seed.csv, per_matrix.csv, and parent_validation_best.json. The last file
contains the metrics of the validation-selected 0–20k checkpoint for that seed.
"""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from scipy.stats import t

SEEDS = tuple(range(1340, 1345))
STEPS = np.arange(20000, 100001, 500)
METRICS = ['alpha', 'test_loss', 'test_ppl', 'validation_loss', 'validation_ppl',
           'sampled_train_loss', 'test_accuracy_pct']
KEY = ['arm','seed','step']
NAMES = {'native':'Native AdamW', 'modified':'Modified AdamW', 'sgdm':'SGDM'}
SELECTORS = {'fixed_endpoint':'last', 'best_validation':'validation_loss',
             'lowest_test_common_window':'test_loss'}

def require(condition, message):
    if not condition:
        raise ValueError(message)

def need(df, columns, label):
    missing = set(columns) - set(df.columns)
    require(not missing, f'{label}: missing columns {sorted(missing)}')

def finite(df):
    return np.isfinite(df.to_numpy(dtype=float)).all()

def validate_identity(df, arm, seed, label):
    require(df.arm.eq(arm).all() and df.seed.eq(seed).all(), f'{label}: run identity mismatch')

def relative_alpha(fits):
    need(fits, [*KEY,'layer','alpha','k','N','D'], 'per_matrix.csv')
    require(not fits.duplicated([*KEY,'layer']).any(), 'Repeated matrix in a checkpoint')
    ls = fits.groupby(KEY).layer.agg(frozenset)
    require(ls.map(len).eq(18).all() and ls.nunique()==1, 'Each checkpoint must have the same 18 unique matrices')
    require(finite(fits[['alpha','k','N','D']]),'Non-finite matrix fit')
    require(((fits.k>0) & (fits.k<=fits.N) & (fits.D>=0) & (fits.D<=1) &
             fits.N.mod(1).eq(0) & fits.k.mod(1).eq(0)).all(), 'Invalid tail support or KS distance')
    weight = (fits.k/fits.N)/(fits.D+.02)
    sums = fits.assign(weight=weight, wa=weight*fits.alpha).groupby(KEY)[['weight','wa']].sum()
    return (sums.wa/sums.weight).rename('recomputed_alpha').reset_index()

def check_stats(df, label, allow_missing_train=False):
    need(df, [*KEY,*METRICS], label)
    must = [m for m in METRICS if m!='sampled_train_loss' or not allow_missing_train]
    require(finite(df[must]),f'{label}: missing or non-finite observations')
    require(df.test_accuracy_pct.between(0,100).all(), f'{label}: invalid accuracy units or value')
    for split in ['test','validation']:
        ce, pp = split+'_loss', split+'_ppl'
        require(df[ce].ge(0).all(), f'{label}: negative cross-entropy')
        pp_calc = np.exp(df[ce])
        np.testing.assert_allclose(df[pp], pp_calc, rtol=3e-8, atol=1e-10,
                                   err_msg=f'{label}: {split} perplexity disagrees with exp(seed CE)')
        df[pp] = pp_calc
    return df[[*KEY,*METRICS]].copy()

def read_run(base,arm,seed):
    folder = base/arm/f'seed_{seed}'
    measures = pd.read_csv(folder/'per_seed.csv')
    fits = pd.read_csv(folder/'per_matrix.csv')
    for data,name in [(measures,'per_seed.csv'),(fits,'per_matrix.csv')]:
        need(data,KEY,name)
        validate_identity(data,arm,seed,name)
    measures = measures.sort_values('step').reset_index(drop=True)
    require(np.array_equal(measures.step,STEPS),f'{folder}: missing, extra or duplicate trajectory step')
    require(np.array_equal(sorted(fits.step.unique()),STEPS),f'{folder}: matrix fit grid differs from metrics')
    model = relative_alpha(fits)
    trajectory = check_stats(measures,'per_seed.csv').merge(model,on=KEY,validate='one_to_one')
    np.testing.assert_allclose(trajectory.alpha, trajectory.recomputed_alpha,rtol=3e-8,atol=1e-10,
                               err_msg=f'{folder}: relative-tail alpha check')
    trajectory['alpha'] = trajectory.pop('recomputed_alpha')
    parent = json.loads((folder/'parent_validation_best.json').read_text())
    parent = pd.DataFrame([parent])
    need(parent,[*KEY,'alpha','validation_loss','test_loss','test_accuracy_pct'],str(folder))
    validate_identity(parent,arm,seed,'parent_validation_best.json')
    st=parent.step.iat[0]
    require(st in range(0,20001,500),f'{folder}: parent best checkpoint lies outside 0–20k grid')
    for split in ['test','validation']:
        if split+'_ppl' not in parent:
            parent[split+'_ppl']=np.exp(parent[split+'_loss'])
    if 'sampled_train_loss' not in parent:
        parent['sampled_train_loss']=np.nan
    parent=check_stats(parent,'parent_validation_best.json',allow_missing_train=True)
    require(parent.validation_loss.iat[0] <= trajectory.validation_loss.iat[0]+1e-7,
            f'{folder}: parent best validation loss exceeds measured 20k validation loss')
    if st==20000:
        cols=[m for m in METRICS if m!='sampled_train_loss']
        np.testing.assert_allclose(parent[cols],trajectory.loc[[0],cols],atol=2e-6,rtol=1e-7,
                                   err_msg=f'{folder}: same checkpoint measured inconsistently')
        parent=trajectory.iloc[[0]].copy()
    return trajectory, parent

def load_sgdm(path):
    df=pd.read_csv(path)
    if 'optimizer' in df:
        df=df[df.optimizer.eq('SGDM')].assign(arm='sgdm')
    need(df,[*KEY,*METRICS],str(path))
    require(set(df.seed)==set(SEEDS),'SGDM comparison requires the same five seeds')
    require(df.arm.eq('sgdm').all(),'SGDM reference contains a second arm')
    early=[]
    for seed in SEEDS:
        q=df[df.seed==seed].sort_values('step')
        require(np.array_equal(q.step,np.arange(0,100001,500)),'Incomplete archived SGDM history')
        pre=q[q.step<=20000]
        early.append(pre.loc[[pre.validation_loss.idxmin()]])
    late=check_stats(df[df.step>=20000].copy(),'archived SGDM')
    # Earlier SGDM test observations can be sparse. The within-seed validation
    # minimum only needs full metrics if it wins across the entire trajectory.
    return late,pd.concat(early)[[*KEY,*METRICS]]

def group_stats(df, keys, metrics):
    records=[]
    for group_id, q in df.groupby(keys,sort=True):
        values = group_id if isinstance(group_id,tuple) else (group_id,)
        row = dict(zip(keys,values))
        require(len(q)==len(SEEDS) and set(q.seed)==set(SEEDS),f'{row}: missing or duplicate seed')
        for metric in metrics:
            obs=q[metric].dropna()
            n=len(obs)
            mean=obs.mean()
            sem=obs.std(ddof=1)/np.sqrt(n) if n>=2 else np.nan
            width=t.ppf(.975,n-1)*sem if n>=2 else np.nan
            row.update({metric:mean,metric+'_n':n,metric+'_sem':sem,
                        metric+'_lo95':mean-width,metric+'_hi95':mean+width})
        records.append(row)
    return pd.DataFrame(records)

def choose_checkpoints(trajectory,parents):
    out=[]
    for (arm,seed), q in trajectory.groupby(['arm','seed']):
        q=q.sort_values('step')
        prior=parents[(parents.arm==arm)&(parents.seed==seed)]
        require(len(prior)==1,f'{arm} {seed}: missing parent validation choice')
        combined=pd.concat([prior,q],ignore_index=True).sort_values('step',kind='stable')
        # Tied minima take the earliest measured update.
        for policy,metric in SELECTORS.items():
            if policy=='fixed_endpoint':
                selected=q.iloc[-1]
            elif policy=='best_validation':
                selected=combined.loc[combined[metric].idxmin()]
            else:
                selected=q.loc[q[metric].idxmin()]
            require(np.isfinite(selected.test_ppl),f'{arm} {seed}: missing held-out score at {policy}')
            out.append({**selected.to_dict(),'selection':policy})
    return pd.DataFrame(out)

def paired_contrasts(selected):
    cols=['seed','selection']
    native=selected[selected.arm=='native'].set_index(cols).sort_index()
    mod=selected[selected.arm=='modified'].set_index(cols).sort_index()
    require(native.index.equals(mod.index),'Incomplete matched seeds or selections')
    delta=mod[METRICS] - native[METRICS]
    delta['native_step']=native.step
    delta['modified_step']=mod.step
    delta=delta.reset_index()
    summary=group_stats(delta,['selection'],METRICS)
    return delta,summary

def curve_optima(summary):
    out=[]
    for arm,q in summary.groupby('arm'):
        for metric in ['test_loss','test_ppl','validation_loss','validation_ppl']:
            idx=q[metric].idxmin()
            out.append({**q.loc[idx].to_dict(),'criterion':metric})
    return pd.DataFrame(out)

def make_figures(summary,output):
    """One held-out perplexity panel per arm, with matched scales for the paired AdamWs."""
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,
                         'axes.linewidth':.7,'pdf.fonttype':42})
    cmap=plt.get_cmap('viridis')
    norm=Normalize(STEPS[0],STEPS[-1])
    for arm,q in summary.groupby('arm'):
        q=q.sort_values('step')
        best=q.loc[q.test_ppl.idxmin()]
        shown=q[(q.step%10000==0)|(q.step==best.step)]
        fig,ax=plt.subplots(figsize=(6.2,3.62))
        fig.subplots_adjust(left=.13,right=.975,bottom=.28,top=.815)
        fig.text(.13,.966,f'Shakespeare GPT with {NAMES[arm]}',va='top',fontsize=12,
                 color='#192f40',weight='bold')
        label=(f'Minimum at {best.step/1000:g}k updates  ·  PPL {best.test_ppl:.3f} ± {best.test_ppl_sem:.3f}'
               f'  ·  ' + r'$\bar{\alpha}$' + f' {best.alpha:.3f} ± {best.alpha_sem:.3f}')
        fig.text(.13,.890,label,va='top',fontsize=8.4,color='#344e60')
        ax.set_axisbelow(True)
        ax.grid(color='#e0e6e9',lw=.55)
        ax.axvline(2,color='#546c7d',ls='--',lw=.85)
        ax.plot(q.alpha,q.test_ppl,lw=.75,color='#a7b5be',zorder=1)
        for row in shown.itertuples():
            color='#765034' if row.step==best.step else cmap(norm(row.step))
            ax.errorbar(row.alpha,row.test_ppl,xerr=row.alpha_sem,yerr=row.test_ppl_sem,
                        fmt='none',ecolor=color,elinewidth=.85,capsize=2.25,capthick=.85,zorder=2)
        dots=ax.scatter(q.alpha,q.test_ppl,c=q.step,cmap=cmap,norm=norm,s=14,
                        lw=.25,edgecolors='white',zorder=3)
        ax.scatter(best.alpha,best.test_ppl,marker='*',s=100,lw=.8,edgecolors='#694120',
                   facecolor='#f0a24d',zorder=4)
        ax.set_xlabel(r'Relative-tail mean layer exponent $\bar{\alpha}$',labelpad=3)
        ax.set_ylabel('Test perplexity per character',labelpad=3)
        # Include the displayed bars, all measurements and the alpha=2 reference.
        peers=q if arm=='sgdm' else summary[summary.arm.isin(['native','modified'])]
        best_indices=peers.groupby('arm').test_ppl.idxmin()
        bars=peers[(peers.step%10000==0)|peers.index.isin(best_indices)]
        for metric,set_limits in [('alpha',ax.set_xlim),('test_ppl',ax.set_ylim)]:
            lower=min(peers[metric].min(),(bars[metric]-bars[metric+'_sem']).min())
            upper=max(peers[metric].max(),(bars[metric]+bars[metric+'_sem']).max())
            if metric=='alpha':
                lower,upper=min(lower,2),max(upper,2)
            pad=.055*(upper-lower)
            set_limits(lower-pad,upper+pad)
        ax.xaxis.set_major_locator(MaxNLocator(7))
        ax.yaxis.set_major_locator(MaxNLocator(6))
        bar=fig.colorbar(dots,cax=fig.add_axes([.305,.105,.43,.024]),orientation='horizontal',
                         ticks=[20000,40000,60000,80000,100000])
        bar.ax.set_xticklabels(['20k','40k','60k','80k','100k'])
        bar.set_label('Training updates',labelpad=0)
        bar.outline.set_visible(False)
        stem=output/f'{arm}_test_vs_relative_alpha'
        fig.savefig(stem.with_suffix('.pdf'),metadata={'CreationDate':None,'ModDate':None})
        fig.savefig(stem.with_suffix('.png'),dpi=200)
        plt.close(fig)

def write_analysis(trajectory, parents, out, paired):
    summary=group_stats(trajectory,['arm','step'],METRICS)
    selected=choose_checkpoints(trajectory,parents)
    tables={'seed_trajectories':trajectory,'pointwise_summary':summary,
            'selected_per_seed':selected,'selection_summary':group_stats(selected,['arm','selection'],METRICS),
            'common_window_mean_curve_minima':curve_optima(summary)}
    if paired:
        per_seed,delta=paired_contrasts(selected)
        tables.update(paired_modified_minus_native_per_seed=per_seed,
                      paired_modified_minus_native_summary=delta)
    out.mkdir(parents=True,exist_ok=True)
    for name,df in tables.items():
        df.to_csv(out/f'{name}.csv',index=False,float_format='%.12g')
    make_figures(summary,out)
    return summary

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--sgdm-seeds',type=Path)
    args=parser.parse_args()
    trajectories,parents=[],[]
    inputs={}
    for arm in ['native','modified']:
        for seed in SEEDS:
            tr,pre=read_run(args.runs,arm,seed)
            trajectories.append(tr)
            parents.append(pre)
            for filename in ['per_seed.csv','per_matrix.csv','parent_validation_best.json']:
                key=Path(arm)/f'seed_{seed}'/filename
                inputs[str(key)]=hashlib.sha256((args.runs/key).read_bytes()).hexdigest()
    if args.sgdm_seeds:
        tr,pre=load_sgdm(args.sgdm_seeds)
        inputs['sgdm_reference_seed_table']=hashlib.sha256(args.sgdm_seeds.read_bytes()).hexdigest()
        trajectories.append(tr)
        parents.append(pre)
    summary=write_analysis(pd.concat(trajectories,ignore_index=True),pd.concat(parents,ignore_index=True),
                           args.output,paired=True)
    manifest={'status':'complete','source_sha256':inputs,'seeds':list(SEEDS),'steps':[20000,100000],
              'interval':500,'checkpoints_per_arm':161,'figure_uncertainty':'one SEM across five seeds',
              'perplexity':'exp(nats per character) per seed, then arithmetic mean',
              'relative_alpha':'sum(alpha*(k/N)/(D+.02)) / sum((k/N)/(D+.02)) within each seed',
              'contrast':'modified minus native, within matched seed, pointwise 95% Student-t interval',
              'selection':'per-seed validation minimum over 0–100k; per-seed test minimum over 20k–100k, descriptive; earliest ties'}
    (args.output/'analysis_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(f'Wrote {len(summary)} pointwise five-seed means to {args.output}')

if __name__=='__main__':
    main()
