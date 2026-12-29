"""Require complete paired Shakespeare interventions. Aggregate without treating layers as independent trials."""
from pathlib import Path
import argparse
import pandas as pd
import numpy as np
from proposals import proposals
from plan import groups
from weights import HERE

def gather(out,kind):
    files=sorted(out.glob(kind+'_*.csv'))
    if len(files)!=15:raise ValueError((kind,len(files)))
    return pd.concat([pd.read_csv(p) for p in files],ignore_index=True)

def aggregate(out,inputs):
    ranks=proposals(inputs)
    required={(k,m,v) for k,methods in ranks.items() for m,v in methods.items()}
    bases,interventions,targets=[gather(out,k) for k in ['base','rank','target']]
    assert len(bases)==len(groups())==45 and not bases.duplicated(['group','seed','step']).any()
    assert not interventions.duplicated(['label','rank']).any()
    assert set(zip(targets.label,targets.method,targets['rank']))==required and len(targets)==len(required)
    keys=['label','rank']
    assert set(zip(interventions.label,interventions['rank']))=={(k,v) for k,m,v in required}
    data=targets.merge(interventions,on=keys,how='left',validate='many_to_one')
    assert data.label.nunique()==790 and data.spectrum_relative_l2.max()<1e-9
    data['alpha_group']=data.role.isin(['K','Q']).map({True:'KQ',False:'other'})
    data['family']=data.group.str.replace('Muon-.*','Muon',regex=True)
    data['rank_fraction']=data['rank']/data.n
    data['schedule']=data.group+'_'+data.seed.astype(str)
    split='test_panel' if 'test_panel_nll_delta' in data else 'test'
    metric=split+'_nll_delta'
    assert np.isfinite(data[metric]).all()
    data['abs_nll_change']=data[metric].abs()
    data['over_5pct']=data[split+'_ppl_pct']>5.
    data['within_5pct']=data[split+'_ppl_pct'].abs()<=5.
    # Report coverage on every method. Pair with native MLE on precisely the same labels.
    ref=data[data.method=='MLE_native'][['label',metric,'rank_fraction','abs_nll_change']]
    if len(ref)!=790:raise ValueError('Expected 790 MLE_native rows')
    data=data.merge(ref,on='label',suffixes=('','_ref'),validate='many_to_one')
    data['beats_MLE_abs']=data.abs_nll_change<data.abs_nll_change_ref-1.e-12
    data['ties_MLE_abs']=(data.abs_nll_change-data.abs_nll_change_ref).abs()<=1.e-12
    data['delta_rank_fraction']=data.rank_fraction-data.rank_fraction_ref
    data['delta_abs_change']=data.abs_nll_change-data.abs_nll_change_ref
    def summarize(group):
        return group.agg(matrices=('label','size'),schedules=('schedule','nunique'),
            rank_fraction=('rank_fraction','mean'),energy=('retained_energy','mean'),
            median_test_pct=(split+'_ppl_pct','median'),mean_test_delta_nll=(metric,'mean'),
            mean_abs_test_delta_nll=('abs_nll_change','mean'),over_5pct=('over_5pct','mean'),
            within_5pct=('within_5pct','mean'),beats_MLE_abs=('beats_MLE_abs','mean'),
            ties_MLE_abs=('ties_MLE_abs','mean'),delta_rank_fraction=('delta_rank_fraction','mean'),
            delta_abs_nll_change=('delta_abs_change','mean')).reset_index()
    for key,cols in [('overall',['method']),('family',['family','alpha_group','method']),('schedule',['schedule','alpha_group','method'])]:
        summarize(data.groupby(cols)).to_csv(out/(key+'.csv'),index=False)
    bases.to_csv(out/'baselines.csv',index=False)
    data.to_csv(out/'interventions.csv.gz',index=False,float_format='%.12g')
    print('verified',len(bases),'checkpoints',len(interventions),'distinct label/ranks',len(data),'fits')
    print(pd.read_csv(out/'overall.csv').round(4).to_string(index=False))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=HERE/'out')
    p.add_argument('--input',type=Path,nargs='+',default=[HERE/'ranks.csv.gz'])
    args=p.parse_args();aggregate(args.output,args.input)
