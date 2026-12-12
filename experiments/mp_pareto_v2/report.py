"""Generate transparent paired tables, coverage and comparative bar plots."""
import sys,json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from estimators import METHODS,NEW
inp,out=map(Path,sys.argv[1:3]);out.mkdir(parents=True,exist_ok=True)
metrics=['alpha_esd','alpha_abs_error','alpha_signed_error','alpha_squared_error','tail_aux_ci_covers_truth',
 'rank_abs_error','selected_rank','tail_fraction','tail_precision','tail_recall','tail_f1','tail_false_positive_rate',
 'svd_retained_energy_fraction','svd_relative_frobenius_error','svd_relative_operator_error',
 'spectral_entropy_full','spectral_entropy_retained','spectral_entropy_discarded',
 'left_entropy_all_high_pct','left_entropy_retained_high_pct','left_entropy_discarded_high_pct',
 'right_entropy_all_high_pct','right_entropy_retained_high_pct','right_entropy_discarded_high_pct',
 'left_entropy_retained_mean','right_entropy_retained_mean','tail_iid_fixed_cutoff_p','tail_iid_bootstrap_mc_se',
 'tail_iid_reject_05','tail_candidate_pareto_ks','bulk_hard_ks','mixture_cdf_ks','mp_edge_upper',
 'Q_effective','bulk_mean','overlap','erg_abs_gap_fixed','trace_log_per_retained_fixed',
 'alpha_delta_mle','selected_rank_delta_mle','cutoff_aux_alpha_sd','shuffle_tail_rank_p',
 'train_accuracy_delta','validation_accuracy_delta','test_accuracy_delta',
 'train_nll_delta','validation_nll_delta','test_nll_delta',
 'train_ppl_delta','validation_ppl_delta','test_ppl_delta',
 'train_prediction_agreement','validation_prediction_agreement','test_prediction_agreement',
 'same_rank_top_validation_ppl_delta','same_rank_top_validation_accuracy_delta',
 'matched_mle_rank_validation_ppl_delta','matched_mle_rank_validation_accuracy_delta',
 'ungated_alpha','ungated_rank','mle_reference_rank','marginal_nll_per_mode']
keys=['method','matrix_id','matrix_sha256','control','cohort','case','split','checkpoint','matrix',
 'omit_top','shuffle','status','functional_status','truth_alpha','truth_population_alpha','gap_gate',
 'gap_reason','ungated_status','matched_mle_rank_convention']+metrics
rows=[];errors=[]
for path in sorted(inp.rglob('fits.jsonl')):
    with path.open() as f:
        for i,line in enumerate(f,1):
            try:
                r=json.loads(line)
                rows.append({k:r.get(k) for k in keys})
            except (ValueError,TypeError) as exc:
                errors.append(dict(file=str(path),line=i,error=str(exc)))
pd.DataFrame(errors,columns=['file','line','error']).to_csv(out/'parse_errors.csv',index=False)
if not rows:raise RuntimeError('No fit rows available')
d=pd.DataFrame(rows)
idcols=['matrix_id','control','shuffle','omit_top','method']
# Duplicate executions are never silently counted as independent replicates.
dup=d.duplicated(idcols,keep=False)
d[dup].to_csv(out/'duplicate_rows.csv',index=False)
d=d.drop_duplicates(idcols,keep='last')
for k in metrics+['truth_alpha']:
    d[k]=pd.to_numeric(d[k],errors='coerce').astype(float).replace([np.inf,-np.inf],np.nan)
d.to_csv(out/'metrics.csv.gz',index=False)
d.groupby(['cohort','control','method','omit_top','status'],dropna=False).size().rename('rows').to_csv(out/'coverage.csv')
orig=d[d.control.eq('original')].copy()
panel=orig[orig.omit_top.eq(0)].copy()
counts=panel.groupby('cohort').matrix_id.nunique()
counts.to_csv(out/'matrix_coverage.csv',header=['unique_original_matrices'])
syn=panel[panel.cohort.eq('synthetic')]
real=panel[~panel.cohort.eq('synthetic')]
# No alpha truth assigned to trained weights, or to population/signal models.
null_cases=['pure_mp','lognormal','spike_only','nonpareto_covariance']
null=d[(d.control.eq('entry_shuffle'))|(d.cohort.eq('synthetic')&d.case.isin(null_cases))]
null=null.assign(detected=(null.selected_rank>0)&null.status.eq('ok'))
null.groupby(['cohort','case','control','method','omit_top'],dropna=False).agg(
    attempted=('method','size'),resolved=('status',lambda x:x.eq('ok').sum()),
    detected=('detected','sum')).to_csv(out/'null_detection.csv')
syn=syn.assign(alpha_band=np.where(syn.truth_alpha.notna(),np.where(abs(syn.truth_alpha-2)<=.10000001,'near_two','away_from_two'),'no_esd_truth'))
syn.groupby(['split','case','alpha_band','method'],dropna=False)[metrics].agg(['count','mean','median','std','max']).to_csv(out/'synthetic_stratified.csv')
real.groupby(['cohort','method'],dropna=False)[metrics].agg(['count','mean','median','std','max']).to_csv(out/'real_stratified.csv')
orig.groupby(['cohort','method','omit_top'],dropna=False)[metrics].agg(['count','mean','median','std','max']).to_csv(out/'omission_sensitivity.csv')
gap=panel[panel.gap_gate.eq(True)&panel.method.isin(NEW)].copy()
gap['exact_mle_agreement']=gap.alpha_delta_mle.abs().le(1e-10)&gap.selected_rank_delta_mle.eq(0)
gap.groupby('method').agg(n=('method','size'),exact=('exact_mle_agreement','sum'),
    ungated_alpha_median=('ungated_alpha','median'),ungated_rank_median=('ungated_rank','median')).to_csv(out/'clean_gap_agreement.csv')
# Valid fits and held-out data only for comparison; failures remain in coverage.
panels={'synthetic_holdout':syn[syn.split.eq('holdout')],
 'overlap_holdout':syn[syn.split.eq('holdout')&syn.case.isin(['overlap','deep_overlap','smooth'])],
 'separated_holdout':syn[syn.split.eq('holdout')&syn.case.eq('separated')],
 'near_two_holdout':syn[syn.split.eq('holdout')&syn.alpha_band.eq('near_two')],
 'away_two_holdout':syn[syn.split.eq('holdout')&syn.alpha_band.eq('away_from_two')],
 'trained':real}
def ci(values,clusters,seed):
    t=pd.DataFrame({'v':values,'g':clusters}).dropna()
    if len(t)==0:return (np.nan,np.nan,np.nan,0)
    v=float(t.v.mean());a=t.groupby('g').v.agg(['sum','count']).to_numpy()
    if len(a)<2:return (v,np.nan,np.nan,len(a))
    rng=np.random.default_rng(seed);s=[]
    for start in range(0,1000,50):
        j=rng.integers(len(a),size=(50,len(a)));z=a[j].sum(axis=1)
        s.extend(z[:,0]/z[:,1])
    return v,float(np.quantile(s,.025)),float(np.quantile(s,.975)),len(a)
paired=[];absolute=[]
for name,subset in panels.items():
    good=subset[subset.status.eq('ok')]
    ref=good[good.method.eq('MLE')].set_index('matrix_id')
    for method,g in good.groupby('method'):
        g=g.set_index('matrix_id')
        for metric in metrics:
            v=g[metric].dropna()
            if v.empty:continue
            cluster=g.loc[v.index,'cohort'] if name=='trained' else v.index
            seed=int.from_bytes(hashlib.sha256((name+method+metric).encode()).digest()[:4],'little')
            mean,lo,hi,nc=ci(v.to_numpy(),np.asarray(cluster),seed)
            absolute.append(dict(panel=name,method=method,metric=metric,n=len(v),clusters=nc,mean=mean,
                                 ci_low=lo,ci_high=hi,median=v.median(),maximum=v.max(),
                                 rmse=np.sqrt(mean) if metric=='alpha_squared_error' else np.nan))
            j=pd.concat([v.rename('candidate'),ref[metric].rename('baseline')],axis=1,join='inner').dropna()
            if j.empty:continue
            delta=j.candidate-j.baseline
            cluster=g.loc[j.index,'cohort'] if name=='trained' else j.index
            mean,lo,hi,nc=ci(delta.to_numpy(),np.asarray(cluster),seed)
            paired.append(dict(panel=name,method=method,metric=metric,n=len(j),clusters=nc,
                               mean_delta=mean,ci_low=lo,ci_high=hi,median_delta=delta.median(),
                               max_delta=delta.max(),candidate_mean=j.candidate.mean(),baseline_mean=j.baseline.mean()))
a=pd.DataFrame(absolute);p=pd.DataFrame(paired)
a.to_csv(out/'absolute_metrics.csv',index=False);p.to_csv(out/'paired_mle_metrics.csv',index=False)
plot_dir=out/'plots';plot_dir.mkdir(exist_ok=True)
chosen={'synthetic_holdout':['alpha_abs_error','rank_abs_error','tail_f1','bulk_hard_ks','mixture_cdf_ks','tail_iid_fixed_cutoff_p'],
        'overlap_holdout':['alpha_abs_error','rank_abs_error','tail_f1'],
        'separated_holdout':['alpha_abs_error','rank_abs_error','alpha_delta_mle'],
        'near_two_holdout':['alpha_abs_error','rank_abs_error'],
        'away_two_holdout':['alpha_abs_error','rank_abs_error'],
        'trained':['svd_relative_frobenius_error','svd_retained_energy_fraction','left_entropy_retained_high_pct',
        'right_entropy_retained_high_pct','tail_iid_fixed_cutoff_p','bulk_hard_ks','erg_abs_gap_fixed',
        'validation_ppl_delta','validation_accuracy_delta','validation_prediction_agreement',
        'matched_mle_rank_validation_ppl_delta','same_rank_top_validation_ppl_delta']}
for panel_name,ms in chosen.items():
    for metric in ms:
        if a.empty:continue
        z=a[(a.panel==panel_name)&(a.metric==metric)].set_index('method').reindex(METHODS).dropna(subset=['mean'])
        if z.empty:continue
        fig,ax=plt.subplots(figsize=(11,max(3.5,.34*len(z)+1.4)))
        y=np.arange(len(z));means=z['mean'].to_numpy();lo=z.ci_low.to_numpy();hi=z.ci_high.to_numpy()
        err=np.vstack([np.where(np.isfinite(lo),np.maximum(means-lo,0),0),np.where(np.isfinite(hi),np.maximum(hi-means,0),0)])
        ax.barh(y,means,xerr=err,capsize=2)
        ax.set_yticks(y,[f'{m} (n={int(n)})' for m,n in zip(z.index,z.n)])
        ax.invert_yaxis();ax.set_title(panel_name.replace('_',' ')+' | '+metric)
        ax.set_xlabel('Mean; 95% cluster-bootstrap interval where estimable')
        fig.tight_layout();fig.savefig(plot_dir/f'{panel_name}_{metric}.png',dpi=155);plt.close(fig)
report=['# MP–Pareto estimator v2: paired benchmark','',
 f'- Planned original matrices: 3,192 synthetic and 960 trained.',
 f'- Available original matrices: {syn.matrix_id.nunique()} synthetic; {real.matrix_id.nunique()} trained.',
 f'- Parsed rows after deduplication: {len(d):,}; duplicate rows: {int(dup.sum()):,}; parse errors: {len(errors)}.',
 '- Three fixed baselines, ten candidates and three legacy comparison methods.',
 '- Clean-gap switch is evaluated separately; ungated alpha/rank remain recorded.',
 '- Synthetic inputs use a v2 RNG stream independent of diagnostic draws. Their recipe matches the prior campaign, but the exact historical random samples are not asserted identical.',
 '- Trained comparison uses paired checkpoint matrices. CIs resample matrices for synthetic cases and cohorts for trained cases; few cohorts imply weak uncertainty resolution.',
 '- Fixed-cutoff iid tail-bootstrap p-values and MC errors are not calibrated post-selection/dependent-eigenvalue p-values.',
 '- Nonconverged fits are excluded from performance summaries and counted in coverage; no universal winner is inferred.',
 '- For matched-rank inference see both top-k and MLE-rank diagnostics. Some legacy methods have only selected-mode order, not posterior probabilities.',
 '- Alpha near 2 and ERG are diagnostics, never optimization targets.','',
 '## Main results (available successful fits; inspect coverage first)']
if not a.empty:
    for pn,metric in [('overlap_holdout','alpha_abs_error'),('separated_holdout','alpha_abs_error'),('trained','validation_ppl_delta'),('trained','validation_accuracy_delta')]:
        z=a[(a.panel==pn)&(a.metric==metric)]
        if z.empty:continue
        report.extend(['',f'### {pn}: {metric}','| Method | n | Mean | Median | Maximum |','|---|---:|---:|---:|---:|'])
        for _,r in z.iterrows():
            report.append(f"| {r['method']} | {r['n']} | {r['mean']:.6g} | {r['median']:.6g} | {r['maximum']:.6g} |")
report.extend(['','See paired_mle_metrics.csv for paired differences, null_detection.csv for false-positive counts, and plots/ for bar plots.'])
(out/'REPORT.md').write_text('\n'.join(report)+'\n')
print('\n'.join(report[:16]),flush=True)
