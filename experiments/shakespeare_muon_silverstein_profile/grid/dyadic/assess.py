"""Compare objectives using paired simulations. The original h=13/26/39 results are a separate baseline."""
import numpy as np, pandas as pd
from pathlib import Path
R=Path('dyadic/out')
df=pd.read_csv(R/'controls.csv')
idx=['suite','kind','rep']
assert len(df)==128*6
legacy=[]
for suite,f in [('mid','controls'),('rnd','random_tail')]:
    old=pd.read_csv('results/'+f+'.csv')
    old[['kind','rep']]=old.matrix.str.split(':',expand=True)
    old.rep=old.rep.astype(int)
    old['suite']=suite
    old['onset']=old.pop_onset
    m=df.merge(old,on=[*idx,'rule'],suffixes=('','_old'))
    for key in ['k','alpha','onset']:
        assert np.allclose(m[key],m[key+'_old']),key
    q=old.loc[old.rule=='jointAD'].copy()
    q['rule']='legacy'
    q['win']=q.pareto_wins.astype(int)
    q['test_full_KS']=q['test_KS']
    legacy.append(q[[*idx,'rule','alpha','k','onset','win','test_KS']])
truth=df[df.rule=='AD'][[*idx,'true_alpha','true_k','true_onset']]
df=pd.concat([df,pd.concat(legacy).merge(truth,on=idx)],ignore_index=True)
df['hit']=((df.alpha-df.true_alpha).abs()<=.25).astype(float)
df['mae']=(df.alpha-df.true_alpha).abs()
df['onset_err']=100*(df.onset/df.true_onset-1).abs()
df['k_err']=(df.k-df.true_k).abs()
df['joint_hit']=((df.hit==1)&(df.k_err<=4)&(df.onset_err<=25)).astype(float)
df['cut_hit']=(df.onset_err<=25).astype(float)
rows=[];paired=[]
rng=np.random.default_rng(934215)
for suite in ['mid','rnd']:
    p=df[(df.suite==suite)&df.true_alpha.notna()]
    assert p.shape[0]==48*7
    for rule,d in p.groupby('rule'):
        rows.append(dict(suite=suite,rule=rule,pairs=len(d),alpha_MAE=d.mae.mean(),alpha_hit=int(d.hit.sum()),
              mean_pct=d.onset_err.mean(),median_pct=d.onset_err.median(),cut_hit=int(d.cut_hit.sum()),
              joint_hit=int(d.joint_hit.sum()),k_MAE=d.k_err.mean(),test_KS=d.test_KS.mean(),
              null_wins=df[df.true_alpha.isna()&(df.rule==rule)].win.sum() if suite=='mid' else None))
    ii=np.hstack([rng.integers(q,q+16,(10000,16)) for q in [0,16,32]])
    for metric in ['onset_err','mae','k_err','cut_hit','joint_hit','test_KS']:
        t=p.pivot(index=['kind','rep'],columns='rule',values=metric).sort_index()
        assert not t.isna().any().any()
        for ref in ['legacy','AD','dyadic']:
            for rule in t.columns:
                if rule==ref:continue
                delta=(t[rule]-t[ref]).values
                lo,hi=np.quantile(delta[ii].mean(axis=1),[.025,.975])
                paired.append(dict(suite=suite,metric=metric,rule=rule,baseline=ref,diff=delta.mean(),low=lo,high=hi))
pd.DataFrame(rows).to_csv(R/'recovery.csv',index=False)
pd.DataFrame(paired).to_csv(R/'paired.csv',index=False)
df[df.true_alpha.notna()].groupby(['suite','kind','rule'])[['mae','onset_err','k_err','cut_hit','joint_hit','test_KS']].mean().to_csv(R/'designs.csv')
print(pd.DataFrame(rows).round(4).to_string(index=False))
