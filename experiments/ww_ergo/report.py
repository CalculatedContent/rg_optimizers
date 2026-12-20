"""Check all 128 public-API results and compare on common observations."""
import csv, json
from pathlib import Path
import numpy as np
import pandas as pd
from diagnostics import common

HERE=Path(__file__).resolve().parent
RAW=HERE/'raw'
OUT=HERE/'results'
OUT.mkdir(exist_ok=True)
WW='8a82ea0e8c9e46c3f347499b74e16080ef19e474'
ERGO='173c7520f36aca27fd694aeb5835c42b1a182827'

def frame(path):
    return pd.read_csv(path,float_precision='round_trip')

def extract(i):
    p=RAW/f'block_{i:02d}'
    meta=json.loads((p/'provenance.json').read_text())
    assert meta['block']==i and meta['ww_sha']==WW and meta['revision']==ERGO
    assert meta['tensor']==f'layers.{i}.attention.wqkv.weight'
    assert meta['source']==json.loads((RAW/'index.json').read_text())[meta['tensor']]
    assert meta['byte_stop']-meta['byte_start']==10240*8192*2
    assert meta['attention']==('global' if i%4==3 else 'local')
    assert set(meta['ids'])=={'K','Q','V'}
    wdf,sdf=[frame(p/(name+'.csv')).set_index('layer_id') for name in ('ww','sharp_mp')]
    assert sorted(wdf.index)==sorted(sdf.index)==sorted([meta['ids']['K'],meta['ids']['Q']])
    with np.load(p/'spectra.npz',allow_pickle=False) as esds:
        for role,m in (('K',1024),('Q',8192)):
            idx=meta['ids'][role]
            w,s=wdf.loc[idx],sdf.loc[idx]
            x=esds[role]
            assert x.shape==(m,) and np.all(np.isfinite(x)) and np.all(x>=0) and np.all(np.diff(x)>=0)
            for r in (w,s):
                assert r['name']==f'layers.{i}.attention.{role.lower()}_proj'
                assert (r.M,r.N,r.num_evals)==(m,8192,m)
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
            row=dict(block=i,attention=meta['attention'],role=role,rows=m,columns=8192,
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
                     lambda_max=x[-1],trace=x.sum(),source_file=meta['source'],source_weight=meta['tensor'],
                     slice_sha256=meta[role.lower()+'_sha256'])
            row.update(common(x,row))
            yield row

def summarize(df):
    for role in ('K','Q'):
        for attn in ('all','local','global'):
            d=df.loc[df.role==role]
            if attn!='all': d=d.loc[d.attention==attn]
            b=d.loc[d.paired]
            c=b[b.common_n.ge(10)]
            r=dict(role=role,attention=attn,paired=len(b),total=len(d))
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
                common_scored=len(c))
            for metric in ('log_rmse','ks','ad'):
                a=c['ww_common_'+metric]
                z=c['slope_common_'+metric]
                r['slope_lower_'+metric]=(z<a).sum()
                r['ww_median_'+metric]=a.median()
                r['slope_median_'+metric]=z.median()
            yield r

if __name__=='__main__':
    df=pd.DataFrame([row for i in range(64) for row in extract(i)])
    assert len(df)==128 and df.slice_sha256.nunique()==128
    assert df.groupby(['block','role']).size().eq(1).all()
    for k in ['ww_k','slope_k','slope_h','overlap_count','common_n']:
        df[k]=df[k].astype('Int64')
    df.to_csv(OUT/'fits.csv',index=False)
    summary=pd.DataFrame(summarize(df))
    summary.to_csv(OUT/'summary.csv',index=False)
    print(summary.to_string(index=False))
    print('Excluded:',df[~df.paired][['block','role','selection','ww_alpha','slope_alpha','slope_h']].to_string(index=False))
