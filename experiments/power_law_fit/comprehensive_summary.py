"""Post-experiment feature audit, paired and grouped. No single-score winner."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline

inp,out=map(Path,sys.argv[1:3]);out.mkdir(parents=True,exist_ok=True)
frames=[pd.read_json(p,lines=True) for p in inp.rglob('fits.jsonl') if p.stat().st_size]
if not frames:raise RuntimeError('no completed results')
d=pd.concat(frames,ignore_index=True);d.to_csv(out/'all_fits.csv',index=False)
real=d[d.cohort!='synthetic'].copy();syn=d[d.cohort=='synthetic'].copy()
orig=d[d.control=='original'].copy()
# Matrix-level grouping for synthetic; checkpoint/seed grouping for real. Distinct
# checkpoint roles within a cohort grouped together conservatively by cohort.
orig['group']=np.where(orig.cohort=='synthetic',orig.matrix_id,orig.cohort)
metrics=[c for c in orig.select_dtypes(include='number').columns if not c.startswith(('truth_','alpha_abs_error','paired_mle','population_alpha_abs_error','rank_abs_error','tail_f1','top_truth','functional_','retain_top_','rank_minus_','rank_plus_','train_','validation_','test_')) and c not in ('seed','trial','shuffle','omit_top')]
metrics=[c for c in metrics if orig[c].notna().sum()>=10]
orig[metrics].corr(method='spearman',min_periods=10).to_csv(out/'metric_spearman.csv')
diag=[]
for c in metrics:
    v=orig[c].replace([np.inf,-np.inf],np.nan)
    diag.append(dict(metric=c,coverage=v.notna().mean(),unique=v.nunique(),sd=v.std(),iqr=v.quantile(.75)-v.quantile(.25),within_matrix_sd_median=orig.groupby('matrix_id')[c].std().median()))
pd.DataFrame(diag).to_csv(out/'metric_information.csv',index=False)
targets=['alpha_abs_error','population_alpha_abs_error','rank_abs_error','tail_f1','validation_accuracy_delta','validation_ppl_delta','test_accuracy_delta','test_ppl_delta']
assoc=[];imp=[]
for target in targets:
    if target not in orig:continue
    z=orig[orig[target].notna()].copy()
    if target in ('alpha_abs_error','population_alpha_abs_error','rank_abs_error','tail_f1'):z=z[z.cohort=='synthetic']
    else:z=z[z.cohort!='synthetic']
    for c in metrics:
        xy=z[[c,target,'group','method']].dropna()
        for method,g in [('ALL',xy),*list(xy.groupby('method'))]:
            if len(g)<10 or g[c].nunique()<2 or g[target].nunique()<2:continue
            rho=spearmanr(g[c],g[target]).statistic
            assoc.append(dict(target=target,metric=c,method=method,rho=rho,rows=len(g),groups=g.group.nunique()))
    # Exclude direct components/derived target leakage; separate calibration/holdout.
    if target.startswith(('alpha','population')):
        features=[c for c in metrics if not c.startswith(('alpha','energy_alpha','tail_aux_alpha'))]
    else:features=metrics.copy()
    features=[c for c in features if z[c].notna().sum()>=10 and z[c].nunique()>1]
    if len(z)<40 or z.group.nunique()<3 or not features:continue
    X=z[features].replace([np.inf,-np.inf],np.nan);y=z[target]
    for fold,(tr,te) in enumerate(GroupKFold(min(5,z.group.nunique())).split(X,y,z.group)):
        if len(te)<5:continue
        mod=make_pipeline(SimpleImputer(strategy='median',keep_empty_features=True),RandomForestRegressor(n_estimators=80,min_samples_leaf=8,random_state=14,n_jobs=1))
        mod.fit(X.iloc[tr],y.iloc[tr]);p=permutation_importance(mod,X.iloc[te],y.iloc[te],scoring='neg_mean_absolute_error',n_repeats=3,random_state=14)
        for c,v in zip(features,p.importances_mean):imp.append(dict(target=target,metric=c,fold=fold,mae_increase=v,heldout_groups=z.group.iloc[te].nunique()))
pd.DataFrame(assoc).to_csv(out/'metric_target_associations.csv',index=False)
pd.DataFrame(imp).to_csv(out/'heldout_permutation_importance.csv',index=False)
if not syn.empty:
    use=[c for c in ['alpha_abs_error','paired_mle_error_delta','population_alpha_abs_error','tail_f1','rank_abs_error','tail_iid_fixed_cutoff_p','bulk_hard_ks','erg_abs_gap_fixed'] if c in syn]
    syn.groupby(['split','case','method','omit_top'],dropna=False)[use].agg(['count','mean','median']).to_csv(out/'synthetic_method_summary.csv')
if not real.empty:
    use=[c for c in ['alpha_esd','tail_fraction','bulk_hard_ks','erg_abs_gap_fixed','trace_log_per_retained_fixed','energy_rg_slope_residual','validation_accuracy_delta','validation_ppl_delta','test_accuracy_delta','test_ppl_delta','shuffle_tail_rank_p'] if c in real]
    real.groupby(['cohort','control','method','omit_top'],dropna=False)[use].agg(['count','mean','median']).to_csv(out/'real_method_summary.csv')
    for id,g in real[real.control=='original'].groupby('matrix_id'):
        import hashlib
        p=out/'per_matrix';p.mkdir(exist_ok=True);g.to_csv(p/(hashlib.sha256(id.encode()).hexdigest()[:20]+'.csv'),index=False)
    real.groupby(['matrix_id','method','omit_top','status'],dropna=False).size().to_csv(out/'coverage.csv')
print('rows',len(d),'metrics',len(metrics),'matrix_ids',d.matrix_id.nunique())
