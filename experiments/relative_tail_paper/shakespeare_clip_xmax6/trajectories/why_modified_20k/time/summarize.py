"""Aggregate the 18 layers in each run, then compare the same five seed IDs."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as student

HERE=Path(__file__).resolve().parent
KEY=['arm','seed','step']
BEST_CASE='validation_selected_0_to_20k'
MODES=['off','strict_six','only_raw_alpha_over_6']


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=HERE)
    p.add_argument('--out',type=Path,default=HERE)
    args=p.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    q=pd.read_csv(args.input/'nearby_layer_fits.csv.gz')
    obs=pd.read_csv(args.input/'nearby_evaluations.csv')
    best=pd.read_csv(args.input/'validation_selected.csv').set_index('seed').step.to_dict()
    baselines=pd.read_csv(args.input/'archived_comparison.csv')
    rows=[]
    for (arm,seed,step), g in q.groupby(KEY):
        origin=g.origin.iloc[0]
        off=g[g['mode']=='off'];strict=g[g['mode']=='strict_six']
        assert len(off)==len(strict)==off.layer.nunique()==18
        assert (off.k_retained==off.archived_k).all() and (off.N==off.archived_N).all()
        assert np.max(abs(off.alpha-off.archived_alpha))<.001 and np.max(abs(off.D-off.archived_D))<.0001
        gated=pd.concat([off[off.archived_alpha<=6],strict[strict.archived_alpha>6]])
        o=obs[(obs.seed==seed)&(obs.step==step)].iloc[0]
        assert abs(o.test_loss-o.archived_test_loss)<2e-6 and abs(o.validation_loss-o.archived_validation_loss)<2e-6
        for mode,fits in zip(MODES,[off,strict,gated]):
            assert len(fits)==fits.layer.nunique()==18
            w=(fits.k_retained/fits.N)/(fits.D+.02)
            rows.append(dict(arm=arm,seed=seed,step=step,mode=mode,
                     alpha=np.average(fits.alpha,weights=w),test_ppl=np.exp(o.archived_test_loss),
                     validation_ppl=np.exp(o.archived_validation_loss),origin=origin))
    recent=pd.DataFrame(rows)
    archive=baselines.rename(columns={'observation':'origin'})
    archive=archive.loc[~archive.set_index(KEY).index.isin(recent.set_index(KEY).index)]
    observations=pd.concat([archive,recent],ignore_index=True).sort_values(KEY+['mode'])
    observations.to_csv(args.out/'observed_seeds.csv',index=False,float_format='%.12g')
    fixed=observations.copy();fixed['case']='fixed_'+fixed.step.astype(str)
    selected=recent.loc[(recent.step==recent.seed.map(best))].copy();selected['case']=BEST_CASE
    cases=pd.concat([fixed,selected])
    stats=[]
    for (arm,case,mode),g in cases.groupby(['arm','case','mode']):
        if len(g)!=5:continue # Source snapshots selected for an individual seed never imply a cohort checkpoint.
        assert g.seed.nunique()==5
        stats.append(dict(arm=arm,case=case,mode=mode,n_seeds=5,steps='|'.join(map(str,g.sort_values('seed').step)),
              alpha=g.alpha.mean(),alpha_sem=g.alpha.sem(),test_ppl=g.test_ppl.mean(),test_ppl_sem=g.test_ppl.sem()))
    pd.DataFrame(stats).to_csv(args.out/'cohort_summary.csv',index=False,float_format='%.12g')
    modified=cases[(cases.arm=='modified')&(cases['mode']=='strict_six')]
    fixed20=modified[modified.case=='fixed_20000'].set_index('seed')
    contrasts=[]
    for case,g in modified.groupby('case'):
        if len(g)!=5 or case=='fixed_20000':continue
        pair=g.set_index('seed')
        for measurement in ['alpha','test_ppl']:
            diff=pair[measurement]-fixed20[measurement];half=student.ppf(.975,4)*diff.sem()
            contrasts.append(dict(comparison=case,reference='fixed_20000',measure=measurement,
                      mean_difference=diff.mean(),sem=diff.sem(),ci95_low=diff.mean()-half,ci95_high=diff.mean()+half,
                      n_positive=(diff>1e-9).sum(),n_negative=(diff< -1e-9).sum(),n_equal=(diff.abs()<=1e-9).sum()))
    pd.DataFrame(contrasts).to_csv(args.out/'paired_comparisons.csv',index=False,float_format='%.12g')


if __name__=='__main__':main()
