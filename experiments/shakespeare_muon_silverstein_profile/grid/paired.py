"""Paired bootstrap over finite matrices, stratified by simulation design."""
import numpy as np
import pandas as pd
from pathlib import Path
out=Path('results')
fixed=pd.read_csv(out/'controls.csv').dropna(subset=['truth_alpha'])
fixed['alpha_AE']=(fixed.alpha-fixed.truth_alpha).abs()
fixed['k_AE']=(fixed.k-fixed.truth_k).abs()
fixed['onset_AE_pct']=(fixed.pop_onset/fixed.truth_ratio-1).abs()*100
random=pd.read_csv(out/'random_tail.csv')
assert set(fixed.matrix)==set(random.matrix)
rng=np.random.default_rng(19209)
rows=[]
for suite,df in [('midpoint',fixed),('random',random)]:
    df['hit']=(df.alpha_AE<=.25).astype(float)
    df['joint_hit']=((df.hit==1)&(df.k_AE<=4)&(df.onset_AE_pct<=25)).astype(float)
    df['design']=df.matrix.str.split(':').str[0]
    names=df.loc[df.rule=='KS'].sort_values('design').matrix
    ix=np.hstack([rng.integers(i,i+16,size=(10000,16)) for i in (0,16,32)])
    for key in ['hit','joint_hit','alpha_AE','onset_AE_pct','k_AE','test_KS','test_tailKS']:
        t=df.pivot(index='matrix',columns='rule',values=key).loc[names]
        assert t.shape==(48,5)
        for rule in t.columns:
            delta=(t[rule]-t.KS).to_numpy()
            lo,hi=np.quantile(delta[ix].mean(axis=1),[.025,.975])
            rows.append(dict(suite=suite,metric=key,rule=rule,mean=t[rule].mean(),median=t[rule].median(),
                             difference=delta.mean(),paired_low=lo,paired_high=hi))
pd.DataFrame(rows).to_csv(out/'paired.csv',index=False)
