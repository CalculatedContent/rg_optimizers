"""Pair new and frozen fits. Report differences without overwriting the archived values."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd

PANELS={
 'stages':('stage_results.csv',['matrix','variant']),
 'modern':('fits.csv',['source','step','matrix','method']),
 'sim':('fits.csv.gz',['matrix_id','method']),
 'cases':('results.csv',['matrix','method']),
 'boot':('observed.csv',['id','method']),
 'real':('fits.csv',['cohort','checkpoint','layer','method']),
 'motion':('muon_queries_keys.csv',['arm','step','kind','depth','method']),
 'interventions':('paired_interventions.csv',['cohort','checkpoint','layer','method']),
 'ranks':('heldout.csv',['cohort','seed','layer','method']),
 'vgg':('vgg_sensitivity.csv',['id','method','statistic'])
}
def load(base,name):
    hits=list(base.rglob(name))
    assert len(hits)==1,(base,name,hits)
    return pd.read_csv(hits[0],low_memory=False,float_precision='round_trip')
def compare(name,old,new,out):
    filename,keys=PANELS[name]
    a,b=load(old,filename),load(new,filename)
    z=a.merge(b,on=keys,how='outer',validate='one_to_one',indicator=True,suffixes=('_old','_new'))
    out.mkdir(exist_ok=True,parents=True)
    assert len(z)>0
    z[keys+['_merge']].loc[z._merge!='both'].to_csv(out/(name+'_unmatched.csv'),index=False)
    x=z[z._merge=='both'].copy()
    print(name,'old/new/paired',len(a),len(b),len(x))
    report=[]; changes=x[keys].copy()
    for c in ['spectrum_sha256','input_sha256','holdout_sha256','status','fit_status','test_status',
              'alpha','init_raw','alpha_init','k','k_keep','k_test','rank','stable','passes','test_loss',
              'test_acc','test_ppl','stage1_alpha','stage1_onset','population_onset','onset','cutoff',
              'empirical_cutoff','native_ks','cdf_ks','ks','tail_ks','erg_new_gap','erg_old_gap']:
        if c not in a or c not in b or c in keys:continue
        u=x[c+'_old'];v=x[c+'_new']
        raw=c.endswith(('status','sha256')) or c=='passes'
        mask=(u.fillna('missing')!=v.fillna('missing')) if raw else ~np.isclose(u,v,rtol=1e-7,atol=1e-9,equal_nan=True)
        changed=int(mask.sum())
        if changed:changes[c+'_old']=u;changes[c+'_new']=v
        report.append(dict(table=name,metric=c,old=len(a),new=len(b),paired=len(x),
            observed_in_both=int((u.notna()&v.notna()).sum()),changed=changed,
            max_absolute_difference=None if raw else (u-v).abs().max()))
    assert report
    pd.DataFrame(report).to_csv(out/(name+'_comparison.csv'),index=False)
    print(pd.DataFrame(report).to_string(index=False))
    if len(changes.columns)>len(keys):changes.to_csv(out/(name+'_values.csv.gz'),index=False)
    if name not in ['interventions','ranks']:assert len(x)==len(a)==len(b)
    if name=='boot':assert not any(r['changed'] for r in report if r['metric']=='input_sha256')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('panel',choices=PANELS)
    p.add_argument('old',type=Path)
    p.add_argument('new',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    compare(a.panel,a.old,a.new,a.out)
    if a.panel=='real':
        for key in ['motion','interventions','ranks']:compare(key,a.old,a.new,a.out)
