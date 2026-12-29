"""Compare availability and fidelity without losing matrix labels for refused fits."""
from pathlib import Path
import pandas as pd
import numpy as np
HERE=Path(__file__).resolve().parent
def summarize(plan,replay):
    assert len(plan)==240*13 and not plan.duplicated(['label','method']).any()
    assert len(replay)==len(plan[plan.status=='ok'][['label','rank']].drop_duplicates())
    assert not replay.duplicated(['label','rank']).any()
    assert replay.spectrum_relative_l2.max()<1e-9
    for split in ['validation_panel','test_panel']:
        assert (replay[split+'_targets']==2048).all()
        assert np.allclose(replay[split+'_ppl_pct'],100*np.expm1(replay[split+'_nll_delta']),atol=2e-8)
    a=plan.merge(replay,how='left',on=['label','rank'],validate='many_to_one')
    a['ok']=a.status=='ok'
    assert (a.ok==a.test_panel_nll.notna()).all()
    a['family']=a.group.str.replace('Muon-.*','Muon',regex=True)
    a['schedule']=a.group+'_'+a.seed.astype(str)
    a['full_pair']=a.groupby('label').ok.transform('all')
    a['val_pass']=a.validation_panel_ppl_pct.abs()<=5.
    a['test_pass']=a.test_panel_ppl_pct.abs()<=5.
    a['both_pass']=a.val_pass & a.test_pass
    a['both_half']=a.both_pass & (a['rank']<=64)
    a['abs_change']=a.test_panel_nll_delta.abs()
    a['rank_fraction']=a['rank']/128
    a['alpha2']=np.where(a.alpha.notna(),a.alpha.between(1.9,2.1).astype(float),np.nan)
    stats=[]
    for cohort,q in [('all',a),('complete',a[a.full_pair])]:
        for name,d in [('all',q),*q.groupby('family'),*q.groupby('role'),*q.groupby('stage'),*q.groupby('schedule')]:
            for m,w in d.groupby('method'):
                stats.append(dict(cohort=cohort,group=name,method=m,n=len(w),returned=w.ok.sum(),
                    val5=w.val_pass.sum(),test5=w.test_pass.sum(),both5=w.both_pass.sum(),
                    half5=w.both_half.sum(),rank_mean=w['rank'].mean(),rank_median=w['rank'].median(),
                    rank_fraction=w.rank_fraction.mean(),energy_mean=w.retained_energy.mean(),
                    median_ppl_pct=w.test_panel_ppl_pct.median(),mean_abs_nll=w.abs_change.mean(),
                    alpha_near2=w.alpha2.sum() if w.alpha2.notna().any() else np.nan))
    summary=pd.DataFrame(stats)
    summary.to_csv(HERE/'refined_summary.csv',index=False,float_format='%.10g')
    print(summary[(summary.group=='all')].round(4).to_string(index=False))
    diffs=[]
    for name,q in [('all',a),*a.groupby('family')]:
        for ref in ['refine_default','grid_AD','Slope_native','MLE_native']:
            b=q[q.method==ref].set_index('label')
            for m,g in q.groupby('method'):
                if m==ref:continue
                d=g.set_index('label').loc[b.index]
                valid=d.ok&b.ok
                delta=d.abs_change-b.abs_change
                diffs.append(dict(group=name,method=m,reference=ref,n=len(d),both_valid=valid.sum(),
                    only_method=(d.ok&~b.ok).sum(),only_ref=(~d.ok&b.ok).sum(),
                    same_rank=(d['rank']==b['rank']).sum(),less_error=(delta< -1.e-10).sum(),more_error=(delta>1.e-10).sum(),
                    delta_rank=(d['rank']-b['rank']).mean(),delta_abs_nll=delta.mean(),
                    gain5=(d.both_pass&~b.both_pass).sum(),loss5=(~d.both_pass&b.both_pass).sum(),
                    gain_half=(d.both_half&~b.both_half).sum(),loss_half=(~d.both_half&b.both_half).sum()))
    pd.DataFrame(diffs).to_csv(HERE/'refined_pairs.csv',index=False,float_format='%.10g')
    return a
if __name__=='__main__':
    summarize(pd.read_csv(HERE/'refined_plan.csv.gz'),pd.read_csv(HERE/'refined_replay.csv.gz'))
