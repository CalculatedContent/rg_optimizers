"""Summarize signed stress tests over the same matrix observations and model cohorts."""
from pathlib import Path
import argparse
import pandas as pd

HERE=Path(__file__).resolve().parent
GROUP=['arm','step']
META=['seed','layer']


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input',type=Path,default=HERE)
    args=ap.parse_args()
    d=pd.read_csv(args.input/'perturbed_fits.csv.gz')
    z=d.loc[d.region.isin(['top_six','bottom_six'])].copy()
    z['abs_amplitude']=z.amplitude.abs()
    events=[]
    for (arm,step,magnitude),g in z.groupby(GROUP+['abs_amplitude']):
        rec=dict(arm=arm,step=step,abs_amplitude=magnitude,n_unique=g.groupby(META).ngroups)
        for flag in ['raw_rank_changed','strict_rank_changed','removal_changed','clipping_flipped']:
            rec[flag]=g.loc[g[flag]].groupby(META).ngroups
        rec['crossed_two']=g.loc[(g.strict_alpha<2)!=(g.base_strict_alpha<2)].groupby(META).ngroups
        rec['max_abs_raw_shift']=g.delta_raw.abs().max()
        rec['max_abs_strict_shift']=g.delta_strict.abs().max()
        events.append(rec)
    pd.DataFrame(events).to_csv(args.input/'events_by_amplitude.csv',index=False,float_format='%.12g')
    m=pd.read_csv(args.input/'model_means_by_seed.csv')
    summaries=[]
    for (arm,step),grp in m.groupby(GROUP):
        group=grp.groupby(['region','amplitude'])
        for mode in ['raw','strict']:
            means=group[mode+'_weighted_alpha'].mean()
            raw=d.loc[(d.arm==arm)&(d.step==step)&(d.region=='baseline')].copy()
            raw['w']=raw[mode+'_k']/raw.N/(raw[mode+'_D']+.02);raw['w']/=raw.groupby('seed').w.transform('sum')
            below=raw.loc[raw[mode+'_alpha']<2]
            summaries.append(dict(arm=arm,step=step,mode=mode,unperturbed=means.loc['baseline',0],
                minimum_five_seed_mean=means.min(),maximum_five_seed_mean=means.max(),n_unperturbed_below_two=len(below),
                unperturbed_normalized_weight_below_two=below.w.sum()/5))
    pd.DataFrame(summaries).to_csv(args.input/'model_robustness.csv',index=False,float_format='%.12g')


if __name__=='__main__':
    main()
