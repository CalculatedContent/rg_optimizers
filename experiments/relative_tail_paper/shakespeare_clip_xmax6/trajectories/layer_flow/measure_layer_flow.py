"""Measure within-run exponent changes and same-step between-seed variation."""
import argparse
from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ARMS=('sgdm','modified')
SEEDS=range(1340,1345)
WINDOWS={'late_20k_100k':(20000,100000),'early_0_20k':(0,20000),
         'early_2k_20k':(2000,20000),'full_0_100k':(0,100000)}
THRESHOLDS={'ge0_5':.5,'ge1':1.,'ge2':2.}


def ustat(arr):
    return np.array([np.abs(arr[:,i]-arr[:,j]) for i,j in combinations(range(arr.shape[1]),2)]).mean(axis=0)


def temporal(delta,d2,kratio,logdelta):
    absdelta=np.abs(delta)
    summary=dict(n_transitions=delta.size, mean_abs_delta=absdelta.mean(),
                 median_abs_delta=np.median(absdelta), median_abs_second_diff=np.median(np.abs(d2)),
                 mean_abs_second_diff=np.abs(d2).mean())
    abslog=np.abs(logdelta)
    summary['mean_abs_delta_log_alpha']=abslog.mean()
    summary['median_abs_delta_log_alpha']=np.median(abslog)
    for label,value in [('1_25',1.25),('1_5',1.5),('2',2.)]:
        summary['jump_alpha_ratio_ge'+label]=int((abslog>=np.log(value)).sum())
    for label,value in THRESHOLDS.items():
        summary['jump_'+label]=int((absdelta>=value).sum())
    summary['jump_ge2_tail_at_least_2x']=int(((absdelta>=2) & (kratio>=2)).sum())
    return summary


def between(arr):
    median=np.median(arr,axis=1,keepdims=True)
    return dict(mean_across_seed_SD=np.std(arr,axis=1,ddof=1).mean(),
                mean_across_seed_MAD=np.median(np.abs(arr-median),axis=1).mean(),
                mean_across_seed_pairwise_abs=ustat(arr).mean(),
                mean_across_seed_pairwise_abs_log=ustat(np.log(arr)).mean())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',required=True,type=Path,help='Original raw 500-update matrix history CSV or CSV.GZ')
    p.add_argument('--output',type=Path,default=HERE)
    a=p.parse_args()
    data=pd.read_csv(a.source)
    data=data.loc[data.arm.isin(ARMS)].sort_values(['arm','layer','step','seed'])
    assert not data.duplicated(['arm','layer','step','seed']).any()
    assert len(data)==2*18*201*5 and set(data.seed)==set(SEEDS)
    layers=[];byseed=[];totals=[];seedtotals=[]
    for arm,grp in data.groupby('arm',sort=True):
        for window,(start,end) in WINDOWS.items():
            t=grp.loc[grp.step.between(start,end)]
            layer_rows=[];all_delta=[];all_d2=[];all_kratio=[];all_logdelta=[]
            for layer,g in t.groupby('layer',sort=True):
                grid=g.pivot(index='step',columns='seed',values='alpha')
                k=g.pivot(index='step',columns='seed',values='k').to_numpy()
                assert grid.columns.tolist()==list(SEEDS) and grid.index.tolist()==list(range(start,end+1,500))
                arr=grid.to_numpy()
                assert np.isfinite(arr).all() and (arr>0).all() and (k>0).all()
                delta=np.diff(arr,axis=0);d2=np.diff(delta,axis=0)
                kratio=np.maximum(k[1:]/k[:-1],k[:-1]/k[1:])
                logdelta=np.diff(np.log(arr),axis=0);all_logdelta.append(logdelta)
                all_delta.append(delta);all_d2.append(d2);all_kratio.append(kratio)
                key=dict(arm=arm,window=window,layer=layer)
                row=dict(**key,n_checkpoints=len(grid),**temporal(delta,d2,kratio,logdelta),**between(arr))
                row['within_to_between_abs_ratio']=row['mean_abs_delta']/row['mean_across_seed_pairwise_abs']
                layers.append(row);layer_rows.append(row)
                for i,seed in enumerate(SEEDS):
                    byseed.append(dict(**key,seed=seed,**temporal(delta[:,i],d2[:,i],kratio[:,i],logdelta[:,i])))
            assert len(layer_rows)==18
            dd=np.stack(all_delta);d2=np.stack(all_d2);rk=np.stack(all_kratio);ld=np.stack(all_logdelta)
            base=dict(arm=arm,window=window,n_layers=18,n_seeds=5,n_checkpoints=(end-start)//500+1)
            r=dict(**base,**temporal(dd,d2,rk,ld))
            for metric in ('mean_across_seed_SD','mean_across_seed_MAD','mean_across_seed_pairwise_abs','mean_across_seed_pairwise_abs_log'):
                r[metric]=np.mean([z[metric] for z in layer_rows])
            r['within_to_between_abs_ratio']=r['mean_abs_delta']/r['mean_across_seed_pairwise_abs']
            totals.append(r)
            for i,seed in enumerate(SEEDS):
                seedtotals.append(dict(**base,seed=seed,**temporal(dd[:,:,i],d2[:,:,i],rk[:,:,i],ld[:,:,i])))
    a.output.mkdir(exist_ok=True,parents=True)
    for name,rows in [('layer_flow_summary',totals),('per_layer_flow',layers),
                      ('seed_flow_summary',seedtotals),('per_layer_seed_flow',byseed)]:
        pd.DataFrame(rows).to_csv(a.output/(name+'.csv'),index=False,float_format='%.12g')


if __name__=='__main__':
    main()
