"""Aggregate the unmodified public WeightWatcher API results on the paired screen."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from diagnostics import common

ROOT=Path(__file__).resolve().parent
RAW=ROOT/'raw'
OUT=ROOT/'results'
OUT.mkdir(exist_ok=True)
PLAN=json.loads((ROOT/'plan.json').read_text())
WW='8a82ea0e8c9e46c3f347499b74e16080ef19e474'
LABEL={'glimmer':'Muse Glimmer 1.5','cascade':'Nemotron Cascade 3','intellect':'INTELLECT-4',
       'relic':'Relic-Y2K Chat','matilda':'Matilda Quokka 1'}
FAMILIES={'glimmer':'Glimmer','cascade':'Cascade','intellect':'INTELLECT','relic':'Relic','matilda':'Quokka'}
GROUPS=[('glimmer','standard',('K','Q')),('cascade','standard',('K','Q')),('relic','standard',('K','Q')),
        ('matilda','full',('K','Q')),('matilda','linear',('K','Q')),('intellect','factorized',('KV','QA','QB'))]

def one(p):
    f=pd.read_csv(p,float_precision='round_trip')
    assert len(f)==1
    return f.iloc[0]

def extract(model,i):
    p=RAW/model/f'{i:02d}'
    meta=json.loads((p/'meta.json').read_text())
    plan=PLAN[model]
    block=plan['blocks'][str(i)]
    assert meta['block']==i and meta['ww_commit']==WW and meta['revision']==plan['rev']
    assert meta['repo']==plan['repo'] and meta['kind']==block['type']
    assert meta['sources'].keys()==block['weights'].keys()
    for tag,d in meta['sources'].items():
        orig=block['weights'][tag]
        assert (d['tensor'],d['file'],d['shape'])==(orig['name'],orig['file'],orig['shape'])
        assert d['byte_stop']-d['byte_start']==2*np.prod(d['shape'])
    kind=block['type']
    group=('linear' if kind=='linear' else 'full') if model=='matilda' else ('factorized' if model=='intellect' else 'standard')
    roles=next(roles for mod,b,roles in GROUPS if mod==model and b==group)
    assert set(meta['projections'])==set(roles)
    desc=pd.read_csv(p/'describe.csv').set_index('layer_id')
    assert len(desc)==len(roles)
    with np.load(p/'spectra.npz',allow_pickle=False) as esds:
        assert set(esds.files)==set(roles)
        for role in roles:
            source=meta['projections'][role]
            idx=source['id']
            assert desc.loc[idx,'name']==source['name']
            src=meta['sources'][source['source']]
            shape=source['shape']
            if model=='matilda' and role=='Q' and group=='full':
                assert shape==[6144,5120]
            elif group=='linear':
                assert shape==[2048,5120]
            else:
                assert shape==src['shape'] and source['sha256']==src['sha256']
            m,n=sorted(shape)
            w=one(p/f'{role}_ww.csv')
            s=one(p/f'{role}_sharp_mp.csv')
            x=esds[role]
            assert x.shape==(m,) and np.all(np.isfinite(x)) and np.all(x>=0) and np.all(np.diff(x)>=0)
            for r in (w,s):
                assert r['name']==source['name'] and r.layer_id==idx
                assert (r.M,r.N,r.num_evals)==(m,n,m)
                assert np.isclose(x[-1],r.lambda_max,rtol=1e-12,atol=0)
                assert np.isclose(x.sum(),r.norm,rtol=1e-11,atol=0)
                if r.status=='success': assert r.alpha>1 and r.xmin>0 and r.num_pl_spikes>=0
            valid_w,valid_s=w.status=='success',s.status=='success'
            if valid_w: assert np.count_nonzero(x>=w.xmin)==w.num_pl_spikes
            k=h=u=edge=overlap=members=None
            if valid_s:
                assert s.sharp_mp_converged and s.xmin==s.sharp_mp_tail_onset
                assert s.sharp_mp_posterior_k==s.num_pl_spikes and s.pl_backend_used=='cpu'
                edge=s.sharp_mp_bulk_mean*(1+np.sqrt(s.sharp_mp_q))**2
                u=max(edge,s.xmin)
                k=int(s.num_pl_spikes)
                h=int(np.count_nonzero(x>=u))
                overlap=bool(s.xmin<edge)
                members=int(np.count_nonzero((x>=s.xmin)&(x<edge)))
            good=bool(valid_s and valid_w and k>=1 and h>=10)
            reason=('WWFit failed' if not valid_w else str(s.sharp_mp_error) if not valid_s
                    else 'k < 1' if k<1 else 'h < 10' if h<10 else 'eligible')
            row=dict(model=LABEL[model],key=model,group=group,block=i,attention=kind,role=role,rows=shape[0],columns=shape[1],
                     ww_alpha=w.alpha if valid_w else None,slope_alpha=s.alpha if valid_s else None,
                     paired=good,selection=reason,ww_status='ok' if valid_w else 'failed',
                     slope_status='ok' if valid_s else 'failed',ww_k=int(w.num_pl_spikes) if valid_w else None,
                     slope_k=k,slope_h=h,ww_cutoff=w.xmin if valid_w else None,
                     slope_onset=s.xmin if valid_s else None,slope_edge=edge,slope_cutoff=u,
                     slope_overlap=overlap,overlap_count=members,slope_q=s.sharp_mp_q if valid_s else None,
                     slope_at_bound=s.sharp_mp_alpha_at_bound if valid_s else None,
                     slope_tail_weight=s.sharp_mp_tail_weight if valid_s else None,
                     ww_ks=w.D if valid_w else None,slope_ks=s.D if valid_s else None,
                     slope_bulk_ks=s.sharp_mp_bulk_ks if valid_s else None,
                     lambda_max=x[-1],trace=x.sum(),source_file=src['file'],source_weight=src['tensor'],
                     slice_sha256=source['sha256'],module=source['name'],repo=plan['repo'],revision=plan['rev'])
            row.update(common(x,row))
            yield row

def summarize(df):
    for key,group,roles in GROUPS:
        for role in roles:
            d=df[(df.key==key)&(df.group==group)&(df.role==role)]
            if not len(d): continue
            b=d[d.paired]
            c=b[b.common_n.ge(10)]
            assert d.rows.nunique()==1 and d['columns'].nunique()==1
            r=dict(model=LABEL[key],key=key,group=group,role=role,rows=d.rows.iloc[0],columns=d['columns'].iloc[0],
                   paired=len(b),total=len(d),ww_success=d.ww_status.eq('ok').sum(),slope_success=d.slope_status.eq('ok').sum())
            for method in ['ww','slope']:
                v=b[method+'_alpha']
                r[method+'_mean']=v.mean()
                r[method+'_sd']=v.std(ddof=1)
                r[method+'_median']=v.median()
                r[method+'_within_0p2']=v.between(1.8,2.2).sum()
                r[method+'_median_k']=b[method+'_k'].median()
            r.update(slope_median_h=b.slope_h.median(),slope_overlap=b.slope_overlap.eq(True).sum(),
                slope_at_bound=b.slope_at_bound.eq(True).sum(),
                slope_closer_to_2=(abs(b.slope_alpha-2)<abs(b.ww_alpha-2)).sum(),
                common_scored=len(c),common_cutoff_from_ww=(c.ww_cutoff>=c.slope_cutoff).sum())
            for metric in ('log_rmse','ks','ad'):
                a=c['ww_common_'+metric]
                z=c['slope_common_'+metric]
                r['slope_lower_'+metric]=(z<a).sum()
                r['ww_median_'+metric]=a.median()
                r['slope_median_'+metric]=z.median()
            yield r

def gather(complete=True):
    d=pd.DataFrame([row for model,v in PLAN.items() for block in v['blocks']
                    if complete or (RAW/model/f'{int(block):02d}'/'spectra.npz').is_file()
                    for row in extract(model,int(block))])
    if complete:
        assert len(d)==537 and d.groupby('key').size().to_dict()=={'glimmer':104,'relic':100,'matilda':192,'cascade':12,'intellect':129}
        assert not d.duplicated(['key','block','role']).any()
    for name in ['ww_k','slope_k','slope_h','overlap_count','common_n']:
        d[name]=d[name].astype('Int64')
    return d,pd.DataFrame(summarize(d))

if __name__=='__main__':
    df,summary=gather()
    df.to_csv(OUT/'fits.csv',index=False)
    summary.to_csv(OUT/'summary.csv',index=False)
    print(summary[['key','group','role','paired','total','ww_mean','slope_mean','ww_sd','slope_sd','slope_overlap','slope_at_bound','slope_closer_to_2','slope_lower_log_rmse','common_scored']].round(4).to_string(index=False))
    print(df.selection.value_counts())
