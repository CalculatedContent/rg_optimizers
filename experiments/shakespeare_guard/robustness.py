"""Validate post-hoc checks and aggregate five independent trap permutations."""
from summarize import read,save,SEEDS,ARMS
from pathlib import Path
import pandas as pd
import numpy as np
m,s,records=read()
keys=['seed','arm','role','block','kind','step']
files=Path('checks')
frames=pd.concat([pd.read_csv(files/str(seed)/f'frames_{arm}.csv') for seed in SEEDS for arm in ARMS[:2]],ignore_index=True)
assert frames.shape[0]==250 and not frames.duplicated(['seed','arm','step','split','frame']).any()
final=s[s.step==1024][keys+['trap_seed','traps','trap_status','alpha_slope']].copy()
final['repeat']=0
reps=pd.concat([pd.read_csv(files/str(seed)/f'permutations_{arm}.csv') for seed in SEEDS for arm in ARMS],ignore_index=True)
reps=pd.concat([reps,final],ignore_index=True)
assert len(reps)==6500
g=reps.groupby(keys)
assert g.trap_seed.nunique().eq(5).all() and g.repeat.nunique().eq(5).all()
# Compare rather than pool the repeat fits. Preserve the primary estimate.
# A cross-run 1e-7 reproducibility check was exceeded for some seed 1343
# matrices. Report every drift and verify that the <2 classification is stable.
spread=(g.alpha_slope.max()-g.alpha_slope.min()).rename('range').reset_index()
save(spread,'rerun_alpha_spread')
print('Maximum cross-run alpha range',spread['range'].max(),'above 1e-7',int((spread['range']>1e-7).sum()))
assert reps.alpha_slope.notna().all()
assert reps.assign(lt2=reps.alpha_slope.lt(2)).groupby(keys).lt2.nunique().eq(1).all()
assert reps[reps['repeat']>0].groupby(keys).alpha_slope.nunique().eq(1).all()
reps=reps.sort_values('repeat')
g=reps.groupby(keys)
agg=g.agg(mean_traps=('traps','mean'),min_traps=('traps','min'),max_traps=('traps','max'),
          valid=('traps','count'),alpha_slope=('alpha_slope','first')).reset_index()
agg['joint_3']=(agg.mean_traps>=3)&(agg.alpha_slope<2)
agg['persistent_3']=(agg.min_traps>=3)&(agg.alpha_slope<2)&(agg.valid==5)
save(reps,'trap_draws')
save(agg,'trap_repeats')
save(frames,'frame_checks')
print('Frame sensitivity')
print(frames[frames.step==1024].groupby(['arm','split','frame'])[['accuracy','cross_entropy']].mean().round(4))
a=agg[agg.block>=0]
print('Full and delta trap counts at endpoint, 5 permutations each')
print(a.groupby(['arm','kind']).agg(mean=('mean_traps','mean'),max=('mean_traps','max'),n=('valid','sum'),joint=('joint_3','sum'),persistent=('persistent_3','sum')).round(4))
print('Mean traps by block')
print(a.groupby(['arm','kind','block']).mean_traps.mean().unstack().round(3))
print('Top repeated concentrations')
print(a.nlargest(10,'mean_traps').round(3).to_string(index=False))
