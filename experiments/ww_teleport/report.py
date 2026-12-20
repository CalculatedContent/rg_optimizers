"""Join the native WeightWatcher CSVs by checkpoint, block and role, keeping all failures."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from diagnostics import common
ROOT=Path(__file__).resolve().parent
RAW=ROOT/'raw'
OUT=ROOT/'results'
OUT.mkdir(exist_ok=True)
ASSETS=json.loads((ROOT/'assets.json').read_text())
WW='8a82ea0e8c9e46c3f347499b74e16080ef19e474'
STEPS=[50,500,1000,1800,2265]
ROLES=['K','Q','V','O','FC','Proj','embed','head']
def variants(step):
    return ('before_teleport','after_teleport') if step!=2265 else ('raw','eigen_swa')
def label(step,variant):
    return f'step{step:04d}_{variant}'
def rd(p):
    return pd.read_csv(p,float_precision='round_trip',keep_default_na=False,na_values=[''])
def hill(x,k):
    if k<2 or x[-k]<=0:return np.nan
    return 1+k/np.log(x[-k:]/x[-k]).sum()
def extract(step,variant):
    key=label(step,variant)
    p=RAW/key
    meta=json.loads((p/'meta.json').read_text())
    assert meta['filename']==key+'.pt' and meta['asset']==ASSETS[meta['filename']]
    assert meta['ww_commit']==WW
    for chunk in sorted({t['chunk'] for t in meta['weights'].values() if 'chunk' in t}):
        d=p/chunk
        raw={pkg:rd(d/(pkg+'.csv')).set_index('name') for pkg in ('ww','sharp_mp','describe')}
        assert all(a.index.is_unique and set(a.index)==set(raw['describe'].index) for a in raw.values())
        with np.load(d/'spectra.npz',allow_pickle=False) as a:
            assert len(a.files)==len(raw['describe'])
            for name in raw['describe'].index:
                tensor=name+'.weight'
                info=meta['weights'][tensor]
                block,role=info['block'],info['role']
                assert chunk==info['chunk']
                x=a[role]
                assert len(x)==768 and np.isfinite(x).all() and (np.diff(x)>=0).all()
                w,s=raw['ww'].loc[name],raw['sharp_mp'].loc[name]
                for z in (w,s):
                    assert z.layer_id==raw['describe'].loc[name].layer_id
                    assert (z.M,z.N,z.num_evals)==(*sorted(info['shape']),768)
                    tol=2e-5 if block<0 else 1e-11
                    assert np.isclose(z.lambda_max,x[-1],rtol=tol,atol=0) and np.isclose(z.norm,x.sum(),rtol=tol,atol=0)
                W=w.status=='success'
                S=s.status=='success'
                if W:
                    assert w.alpha>1 and w.xmin>0
                    if block>=0: assert w.num_pl_spikes==sum(x>=w.xmin)
                k=h=edge=u=nint=None
                if S:
                    assert s.sharp_mp_converged and s.alpha>1 and s.xmin==s.sharp_mp_tail_onset
                    assert s.num_pl_spikes==s.sharp_mp_posterior_k
                    k=int(s.num_pl_spikes)
                    edge=s.sharp_mp_bulk_mean*(1+np.sqrt(s.sharp_mp_q))**2
                    u=max(edge,s.xmin)
                    h=int(sum(x>=u))
                    nint=int(sum((x>=s.xmin)&(x<edge)))
                ok=bool(W and S and k>=1 and h>=10)
                status=('WWFit failed' if not W else str(s.sharp_mp_error) if not S else
                        'k < 1' if k<1 else 'h < 10' if h<10 else 'eligible')
                row=dict(step=step,variant=variant,block=block,role=role,tensor=tensor,
                        rows=info['shape'][0],columns=info['shape'][1],ww_alpha=w.alpha if W else None,
                        slope_alpha=s.alpha if S else None,paired=ok,selection=status,
                        ww_status='ok' if W else 'failed',slope_status='ok' if S else 'failed',
                        ww_k=int(w.num_pl_spikes) if W else None,slope_k=k,slope_h=h,
                        ww_cutoff=w.xmin if W else None,slope_onset=s.xmin if S else None,
                        slope_edge=edge,slope_cutoff=u,slope_overlap=s.xmin<edge if S else None,
                        overlap_count=nint,slope_at_bound=bool(s.sharp_mp_alpha_at_bound) if S else None,
                        slope_q=s.sharp_mp_q if S else None,slope_weight=s.sharp_mp_tail_weight if S else None,
                        ww_ks=w.D if W else None,slope_ks=s.D if S else None,lambda_max=x[-1],trace=x.sum(),
                        frobenius=np.sqrt(x.sum()),fixed_top20=hill(x,20),tensor_sha256=info['sha256'])
                row.update(common(x,row))
                yield row

def comparisons(df):
    for step in STEPS:
        a,b=variants(step)
        left,right=[df[(df.step==step)&(df.variant==v)].set_index('tensor') for v in (a,b)]
        assert len(left)==len(right)==74 and set(left.index)==set(right.index)
        for tensor,u in left.iterrows():
            v=right.loc[tensor]
            assert u.role==v.role and u.block==v.block
            same=u.tensor_sha256==v.tensor_sha256
            if step!=2265:
                assert same==(u.role not in ['Proj','FC'])
            r=dict(step=step,comparison='teleport' if step!=2265 else 'Eigen-SWA',block=u.block,role=u.role,
                   tensor=tensor,weights_identical=same,left=a,right=b,
                   paired_both=bool(u.paired and v.paired),left_selection=u.selection,right_selection=v.selection,
                   slope_bound_either=bool(u.slope_at_bound==True or v.slope_at_bound==True))
            for col in ['ww_alpha','slope_alpha','ww_k','slope_k','slope_h','ww_cutoff','slope_cutoff',
                        'fixed_top20','frobenius','stable_rank','spectral_entropy']:
                r[col+'_left']=u[col]
                r[col+'_right']=v[col]
                r['delta_'+col]=v[col]-u[col]
            yield r

def aggregates(df):
    for (step,variant,role),g in df.groupby(['step','variant','role'],sort=False):
        p=g[g.paired]
        row=dict(step=step,variant=variant,role=role,total=len(g),paired=len(p),bound=p.slope_at_bound.eq(True).sum(),
                 overlap=p.slope_overlap.eq(True).sum())
        for pkg in ['ww','slope']:
            vals=p[pkg+'_alpha']
            row.update({pkg+'_available':g[pkg+'_alpha'].count(),pkg+'_all_mean':g[pkg+'_alpha'].mean(),
                        pkg+'_mean':vals.mean(),pkg+'_sd':vals.std(),pkg+'_median':vals.median(),
                        pkg+'_near2':vals.between(1.8,2.2).sum()})
        yield row

if __name__=='__main__':
    d=pd.DataFrame(row for step in STEPS for v in variants(step) for row in extract(step,v))
    assert len(d)==740 and not d.duplicated(['step','variant','block','role']).any()
    p=pd.DataFrame(comparisons(d))
    agg=pd.DataFrame(aggregates(d))
    for frame in [d,p]:
        for col in frame.columns:
            if col in ('common_n','overlap_count','ww_k','slope_k','slope_h','delta_ww_k','delta_slope_k','delta_slope_h','ww_k_left','ww_k_right','slope_k_left','slope_k_right','slope_h_left','slope_h_right'):
                frame[col]=frame[col].astype('Int64')
    d.to_csv(OUT/'fits.csv',index=False)
    p.to_csv(OUT/'changes.csv',index=False)
    agg.to_csv(OUT/'summary.csv',index=False)
    print(d.selection.value_counts())
    print(d.groupby('role').agg(ww=('ww_alpha','count'),slope=('slope_alpha','count'),paired=('paired','sum'),at_bound=('slope_at_bound','sum')))
    print(agg[agg.variant.isin(['before_teleport','raw','eigen_swa'])&agg.role.isin(['FC','Proj','Q','K'])][['step','variant','role','paired','bound','ww_all_mean','ww_mean','slope_mean','slope_all_mean']].round(4).to_string(index=False))
