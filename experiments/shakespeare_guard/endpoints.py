"""Descriptive comparisons. Uncertainty is across paired training seeds."""
from summarize import read,save,SEEDS,ARMS
import numpy as np
import pandas as pd
m,s,r=read()
s['lt2']=s.alpha_slope.lt(2).where(s.alpha_slope.notna()).astype(float)
s['mle_lt2']=s.alpha_mle.lt(2).where(s.alpha_mle.notna()).astype(float)
s['interior20']=s.lt2.where(s.k_slope.ge(20)&~s.slope_bound)
f=s[(s.block>=0)&(s.kind=='dW')].copy()
def agg(df,by):
    return df.groupby(by).agg(total=('role','size'),valid=('alpha_slope','count'),low=('lt2','sum'),alpha=('alpha_slope','mean'),
        median=('alpha_slope','median'),low_mle=('mle_lt2','sum'),mle=('alpha_mle','mean'),traps=('traps','sum'),sr=('stable_rank','mean'),
        k_min=('k_slope','min'),interior_n=('interior20','count'),interior_low=('interior20','sum')).reset_index()
t=agg(f,['arm','step'])
save(t,'updates')
print(t[t.step.isin([1,4,16,128,1024])].round(4).to_string(index=False))
print('Mean initial and final W')
print(agg(s.query('kind=="W" and block>=0 and step in [0,1024]'),['arm','step']).round(4).to_string(index=False))
print('Failures')
print(s[s.alpha_slope.isna()][['seed','arm','step','role','block','kind','slope_error']].to_string(index=False))
print('Embeddings')
print(s.query('block==-1 and step in [0,1024]').groupby(['arm','kind','role'])[['traps','alpha_slope']].mean().to_string())
print('Paired seed contrasts, output minus input, Slope-MP')
q=pd.read_csv('tables/contrast_last_minus_first.csv').query('step==1024 and kind=="dW" and metric=="alpha_slope"')
print(q.round(4).to_string(index=False))
print(q.mean(numeric_only=True))
print(m[(m.arm.isin(ARMS[:3]))&(m.step==1024)].groupby('arm')[['train_acc','val_acc','test_acc','test_acc65','test_loss','test_fpr','test_fnr','test_lm_ppl']].mean().to_string())
print('Generalization at step 1024')
p=m[(m.arm.isin(ARMS[:3]))&(m.step==1024)].pivot(index='seed',columns='arm',values='test_acc')
print(p.round(4))
print('Test accuracy paired difference mean, minimum and maximum')
print((p.guard-p.neutral).agg(['mean','min','max']))
print('Check whether low alpha at step 16 preceded learning')
print(m.query('step==16').groupby('arm')[['train_acc','test_acc']].mean())
print('All diagnostics: successes, non-convergence, boundary, k<20')
print(s[['alpha_slope','alpha_mle','traps','stable_rank']].count(),(~s.slope_converged).sum(),s.slope_bound.sum(),(s.k_slope<20).sum())
