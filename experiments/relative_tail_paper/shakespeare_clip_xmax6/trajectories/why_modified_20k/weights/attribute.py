"""Decompose normalized Shakespeare model averages, pairing identical layers and seeds."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
TARGET=2.
COHORTS={'sgdm_33k':('sgdm',33000),'sgdm_20k':('sgdm',20000),
         'native_20k':('native',20000),'modified_20k':('modified',20000)}
FAMILIES={'attn.c_attn':'QKV','attn.c_proj':'Attention output',
          'mlp.c_fc':'MLP expansion','mlp.c_proj':'MLP output'}


def identity(layer):
    if layer=='transformer.wte.weight':
        return 'Token embedding','Token embedding'
    if layer=='transformer.wpe.weight':
        return 'Position embedding','Position embedding'
    _,_,block,module,name,_=layer.split('.')
    family=FAMILIES[module+'.'+name]
    return family,f'B{int(block)+1} {family}'


def get_state(fits,arm,step,mode):
    x=fits[(fits.arm==arm)&(fits.step==step)&(fits['mode']==mode)].copy()
    assert len(x)==90 and x.groupby('seed').layer.nunique().eq(18).all()
    w=x.k_retained/x.N/(x.D+.02)
    x['share']=w/w.groupby(x.seed).transform('sum')
    x['term']=x.share*(x.alpha-TARGET)
    x[['family','label']]=x.layer.map(identity).tolist()
    return x.set_index(['seed','layer']).sort_index()


def compare(left,right,kind,source,destination):
    assert left.index.equals(right.index)
    row=left[['family','label']].copy()
    row['comparison']=kind;row['source']=source;row['destination']=destination
    for lab,v in [('initial',left),('final',right)]:
        for col in ['alpha','share','term','k_retained','D']:
            row[f'{lab}_{col}']=v[col]
    d_alpha=right.alpha-left.alpha; d_share=right.share-left.share
    row['fixed_initial_weights_exponent']=left.share*d_alpha
    row['reweight_final_exponents']=d_share*(right.alpha-TARGET)
    row['fixed_final_weights_exponent']=right.share*d_alpha
    row['reweight_initial_exponents']=d_share*(left.alpha-TARGET)
    row['symmetric_exponent']=(left.share+right.share)*d_alpha/2
    row['symmetric_weight']=d_share*((left.alpha+right.alpha)/2-TARGET)
    row['net']=right.term-left.term
    for a,w in [('fixed_initial_weights_exponent','reweight_final_exponents'),
                ('fixed_final_weights_exponent','reweight_initial_exponents'),
                ('symmetric_exponent','symmetric_weight')]:
        np.testing.assert_allclose(row[a]+row[w],row.net,rtol=1e-12,atol=1e-15)
    return row.reset_index()


def exclusions(frame,cohort,mode):
    rows=[]
    for seed,group in frame.reset_index().groupby('seed'):
        base=TARGET+group.term.sum()
        for by in ['layer','family']:
            for name,omitted in group.groupby(by):
                removed_share=omitted.share.sum()
                keep=group.loc[~group.layer.isin(omitted.layer)]
                after=np.average(keep.alpha,weights=keep.share)
                analytic=(base-(omitted.share*omitted.alpha).sum())/(1-removed_share)
                np.testing.assert_allclose(analytic,after,rtol=2e-14)
                rows.append(dict(cohort=cohort,mode=mode,seed=seed,group=by,name=name,
                                 n_omitted=len(omitted),removed_share=removed_share,full=base,
                                 without=after,change=after-base))
    return rows


def summarize(df,keys,columns):
    s=df.groupby(keys,sort=False)[columns].agg(['mean','sem'])
    s.columns=[f'{col}_{stat}' for col,stat in s.columns]
    return s.reset_index()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fits',type=Path,default=HERE/'source_fits.csv.gz')
    parser.add_argument('--output',type=Path,default=HERE)
    a=parser.parse_args();a.output.mkdir(exist_ok=True,parents=True)
    fits=pd.read_csv(a.fits)
    states={};changes=[];leave=[];split=[]
    for cohort,(arm,step) in COHORTS.items():
        for mode in ['off','strict_six']:
            state=get_state(fits,arm,step,mode)
            states[cohort,mode]=state
            leave+=exclusions(state,cohort,mode)
            for seed,x in state.groupby(level='seed'):
                hi=x.alpha.gt(TARGET);lo=x.alpha.lt(TARGET)
                row=dict(cohort=cohort,mode=mode,seed=seed,n_above=hi.sum(),n_below=lo.sum(),
                         share_above=x.loc[hi,'share'].sum(),share_below=x.loc[lo,'share'].sum(),
                         contribution_above=x.loc[hi,'term'].sum(),contribution_below=x.loc[lo,'term'].sum(),
                         model_alpha=np.average(x.alpha,weights=x.share))
                np.testing.assert_allclose(TARGET+row['contribution_above']+row['contribution_below'],row['model_alpha'])
                split.append(row)
        changes.append(compare(states[cohort,'off'],states[cohort,'strict_six'],'raw_to_strict',cohort,cohort))
    for other in ['sgdm_33k','sgdm_20k','native_20k']:
        changes.append(compare(states[other,'strict_six'],states['modified_20k','strict_six'],
                               'strict_between_optimizers',other,'modified_20k'))
    changes=pd.concat(changes,ignore_index=True)
    split=pd.DataFrame(split);leave=pd.DataFrame(leave)
    index=['comparison','source','destination']
    terms=['initial_term','final_term','fixed_initial_weights_exponent','reweight_final_exponents',
           'fixed_final_weights_exponent','reweight_initial_exponents','symmetric_exponent','symmetric_weight','net']
    seed_totals=changes.groupby(index+['seed'],as_index=False)[terms].sum()
    seed_totals['initial_mean']=TARGET+seed_totals.initial_term
    seed_totals['intermediate_initial_weights']=seed_totals.initial_mean+seed_totals.fixed_initial_weights_exponent
    seed_totals['final_mean']=TARGET+seed_totals.final_term
    outputs={'layer_attribution_by_seed':changes,'model_attribution_by_seed':seed_totals,
             'model_attribution':summarize(seed_totals,index,terms+['initial_mean','intermediate_initial_weights','final_mean']),
             'layer_attribution':summarize(changes,index+['layer','family','label'],terms+['initial_share','final_share']),
             'family_attribution':summarize(changes.groupby(index+['seed','family'],as_index=False)[terms].sum(),index+['family'],terms),
             'above_below_by_seed':split,'above_below':summarize(split,['cohort','mode'],['n_above','n_below','share_above','share_below','contribution_above','contribution_below','model_alpha']),
             'leave_one_out_by_seed':leave,'leave_one_out':summarize(leave,['cohort','mode','group','name'],['full','without','change','removed_share'])}
    for name,table in outputs.items():
        table.to_csv(a.output/(name+'.csv'),index=False,float_format='%.12g')


if __name__=='__main__':
    main()
