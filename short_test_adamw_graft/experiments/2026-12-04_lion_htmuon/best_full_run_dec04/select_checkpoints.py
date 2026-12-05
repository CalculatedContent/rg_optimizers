from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t

import argparse

OUT=Path(__file__).resolve().parent
parser=argparse.ArgumentParser(description='Compare split minima and proximity to alpha = 2 across all published checkpoints.')
parser.add_argument('--base-data',type=Path,default=OUT.parent/'all_horizons_dec04'/'Shakespeare-per-seed.csv')
args=parser.parse_args()
base=pd.read_csv(args.base_data)
key=['optimizer','seed','step']
base=base.set_index(key)
todo=[pd.read_csv(OUT/'Shakespeare-additional-measurements.csv')]
for new in todo:
 new=new.set_index(key)
 assert new.index.is_unique and new.index.isin(base.index).all()
 for col in ['alpha','test','validation','train']:
    if col not in new.columns: continue
    check=pd.concat([base[col],new[col]],axis=1,join='inner').dropna()
    assert np.allclose(check.iloc[:,0],check.iloc[:,1],rtol=1e-6,atol=1e-7), (col,check)
    base[col]=base[col].combine_first(new[col])
base=base.reset_index().sort_values(key)
print(base.count().to_string())
base['distance']=(base.alpha-2).abs()
sels=[]
for (arm,seed),run in base.groupby(['optimizer','seed']):
    assert set(run.seed)=={seed} and run.alpha.notna().all()
    near=run.sort_values(['distance','step']).iloc[0]
    for split in ['train','validation','test']:
        avail=run.dropna(subset=[split])
        rules=[('minimum',avail.sort_values([split,'step']).iloc[0]),('closest_alpha_to_2',near)]
        if run.step.max()>20000:
            late=run[run.step>=20000].sort_values(['distance','step']).iloc[0]
            rules.append(('closest_alpha_to_2_from_20000',late))
        for rule,row in rules:
            sels.append(dict(optimizer=arm,seed=seed,split=split,selection=rule,
                         step=row.step,alpha=row.alpha,perplexity=row[split],full_split_checkpoints=len(avail),
                         last_training_step=int(run.step.max()),closest_distance=abs(2-row.alpha)))
selected=pd.DataFrame(sels)
assert len(selected)==315 and selected[selected.selection=='minimum'].perplexity.notna().all()
selected.to_csv(OUT/'Shakespeare-selected-checkpoints.csv',index=False)
def ci(x):
    x=x.dropna()
    return x.sem()*t.ppf(.975,len(x)-1) if len(x)>1 else np.nan
rows=[]
for (rule,split,arm),g in selected.groupby(['selection','split','optimizer']):
    rows.append(dict(selection=rule,split=split,optimizer=arm,mean_alpha=g.alpha.mean(),
                     alpha_ci95=ci(g.alpha),mean_perplexity=g.perplexity.mean(),perplexity_ci95=ci(g.perplexity),
                     seeds_with_perplexity=g.perplexity.count(),selected_seeds=len(g),
                     min_step=g.step.min(),max_step=g.step.max(),evaluated_checkpoints=g.full_split_checkpoints.sum(),
                     best_individual=g.perplexity.min(),best_individual_seed=g.loc[g.perplexity.idxmin(),'seed'] if g.perplexity.notna().any() else None,
                     best_individual_step=g.loc[g.perplexity.idxmin(),'step'] if g.perplexity.notna().any() else None))
summary=pd.DataFrame(rows)
summary.to_csv(OUT/'Shakespeare-best-and-near-two.csv',index=False)
for rule in ['minimum','closest_alpha_to_2']:
 print(rule)
 for split in ['train','validation','test']:
    out=summary[(summary.selection==rule)&(summary.split==split)]
    print(split,out[['optimizer','mean_alpha','alpha_ci95','mean_perplexity','perplexity_ci95','min_step','max_step','evaluated_checkpoints']].round(4).sort_values('mean_perplexity').to_string(index=False))
common=[]
for arm,g in base.groupby('optimizer'):
    for split in ['train','validation','test']:
        paired=g.dropna(subset=[split]).copy()
        agg=paired.groupby('step').agg(alpha=('alpha','mean'),perplexity=(split,'mean'),
                                        n=('seed','nunique'))
        surv=agg[agg.n==5]
        for rule,key in [('minimum_common_step',surv.perplexity),('nearest_common_step_with_split',(surv.alpha-2).abs())]:
            idx=key.idxmin()
            at=paired[paired.step==idx]
            common.append(dict(optimizer=arm,split=split,selection=rule,step=idx,
                           mean_alpha=at.alpha.mean(),alpha_ci95=ci(at.alpha),
                           mean_perplexity=at[split].mean(),perplexity_ci95=ci(at[split]),n=5))
pd.DataFrame(common).to_csv(OUT/'Shakespeare-common-step-sensitivity.csv',index=False)
