"""Summaries count cases or projections explicitly. Means use a seed's own baseline."""
from pathlib import Path
import pandas as pd
import numpy as np
HERE=Path(__file__).resolve().parent
def load(fname):
    paths=sorted(HERE.glob('seed_*/'+fname+'.csv'))
    if not paths:raise FileNotFoundError('Run multiseed.py first')
    return pd.concat([pd.read_csv(f) for f in paths],ignore_index=True)
def main():
    checks=load('check')
    d=load('metrics')
    r=load('ranks')
    assert len(r)==24*len(checks)
    assert np.all(checks.error.abs()<1e-6)
    for seed in checks.seed:
        with np.load(HERE/f'seed_{seed}'/'predictions.npz') as pred:
            for row in d[(d.seed==seed)&(d.status=='ok')].itertuples():
                y=pred[row.case]
                assert (pred['truth']==y).sum()==row.correct
                assert (pred['baseline_full']!=y).sum()==row.different_top1
                assert row.correct-row.gained+row.lost==(pred['truth']==pred['baseline_full']).sum()
    for name,z in [('checks',checks),('metrics',d),('ranks',r)]:z.to_csv(HERE/(name+'.csv'),index=False)
    for suffix in ['WW','fixed']:
        z=d[(d.rule==suffix)&d.group.isin(r.name)&(d.status=='ok')]
        keep=['delta_pp','different_top1','delta_ce','ppl','correct']
        z=z.set_index(['seed','group'])[keep].add_prefix(suffix+'_')
        r=r.merge(z,how='left',left_on=['seed','name'],right_index=True)
    r.to_csv(HERE/'layer_results.csv',index=False)
    gap=[];summary=[]
    for part,s in [('pilot',[1340]),('replications',[1341,1342,1343,1344]),('all',list(checks.seed))]:
        z=d[d.seed.isin(s)&d.group.isin(['near','both','nearQK','bothQK','pair2'])]
        if not len(z):continue
        for (group,scheme),sub in z.groupby(['group','rule'],sort=False):
            sub=sub[sub.status=='ok']
            if not len(sub):continue
            summary.append(dict(sample=part,group=group,rule=scheme,seeds=len(sub),
                 projections=int(sub.projections.sum()),kept_fraction=sub.total_kept.sum()/(128*sub.projections.sum()),
                 mean_delta_pp=sub.delta_pp.mean(),mean_abs_delta_pp=sub.delta_pp.abs().mean(),median_abs_delta_pp=sub.delta_pp.abs().median(),
                 max_abs_delta_pp=sub.delta_pp.abs().max(),mean_delta_ce=sub.delta_ce.mean(),mean_rel_ppl_pct=sub.rel_ppl_pct.mean(),
                 mean_changed=sub.different_top1.mean(),total_changed=int(sub.different_top1.sum()),total_targets=int(sub.targets.sum()),
                 exact_top1=int(sub.exact_top1.sum()),exact_accuracy=int(sub.exact_accuracy.sum()),exact_logits=int(sub.exact_logits.sum())))
        srows=r[r.seed.isin(s)]
        masks={'near':srows.near,'far':~srows.near,'both':srows.both,'nearQK':srows.near&srows.qk,
          'bothQK':srows.both&srows.qk,'pair2':srows.name.isin(['K2','Q2']),'near_not_both':srows.near&~srows.both}
        for group,mask in masks.items():
            u=srows[mask]
            if not len(u):continue
            for label,col in [('WW','gap'),('fixed','gap_fixed'),('MSD5','gap_k5')]:
                v=u[col].dropna().abs()
                gap.append(dict(sample=part,group=group,rule=label,n=len(v),n_missing=len(u)-len(v),
                    median_abs_gap=v.median(),mean_abs_gap=v.mean(),max_abs_gap=v.max(),n_gap0=int((v==0).sum()),
                    n_gap_le1=int((v<=1).sum()),n_gap_le5=int((v<=5).sum()),n_gap_le10=int((v<=10).sum())))
    summary=pd.DataFrame(summary)
    gap=pd.DataFrame(gap)
    summary.to_csv(HERE/'summary.csv',index=False)
    gap.to_csv(HERE/'gaps.csv',index=False)
    sample='replications' if len(checks)>1 else 'pilot'
    print('Seeds',checks.seed.tolist())
    print(summary[summary['sample']==sample][['group','rule','seeds','projections','mean_delta_pp','max_abs_delta_pp','mean_delta_ce','mean_changed','exact_accuracy']].round(6).to_string(index=False))
    print(gap[(gap['sample']==sample)&(gap.group.isin(['near','both','nearQK','far']))].round(4).to_string(index=False))
if __name__=='__main__':main()

