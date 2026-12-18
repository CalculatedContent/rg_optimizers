"""Numerical and coverage checks. Reject missing inputs, extra rows and incomplete runs."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
import bench as b

def smoke():
    assert b.weightwatcher.__version__=='0.9.3'
    for m,n in [(60,60),(60,600),(128,192)]:
        for family in ['gaussian','student','pareto','localized','mixture']:
            w,known = b.make_matrix(m,n,2.,family,3)
            ev = b.spectrum(w)
            ref = np.sort(np.linalg.svd(w,compute_uv=False)**2)
            np.testing.assert_allclose(ev,ref,atol=2e-12,rtol=1e-9)
            if known is not None:
                np.testing.assert_allclose(known,ref,atol=2e-12,rtol=1e-9)
            out = b.randomized(w,ev,4,987)
            rng = np.random.default_rng(987)
            other = rng.permutation(w.ravel()).reshape(w.shape)
            ref2 = np.sort(np.linalg.svd(other,compute_uv=False)**2)
            np.testing.assert_allclose(out['first'],jensenshannon(ref,ref2),atol=1e-9)
            np.testing.assert_allclose(b.spectrum(w.T),ref,atol=2e-12,rtol=1e-9)
            np.testing.assert_allclose(b.randomized(w*11,ev*121,4,987)['distance'],
                                       out['distance'],atol=1e-9)
    assert len(b.process((60,120,2.,'paired',1,3)))==2
    assert len(b.process((60,60,None,'gaussian',1,3)))==1
    assert len(b.process((64,256,2.5,'mixture',1,3)))==1
    rows = [c for group in b.slices('full',12) for task in group for c in b.cases(task)]
    assert len(rows)==len(set(b.case_id(*c) for c in rows))==16044
    assert sum(c[-1] for c in rows)==89496
    assert len(set(c[:2] for c in rows))==101
    print('Passed SVD, JS, spectrum, transpose, scale, fit and partition checks.')

def qkv(panel,out):
    split = {}
    with np.load(panel,allow_pickle=False) as a:
        for key in a.files:
            if key.endswith('.attn.c_attn.weight'):
                w = a[key]
                assert w.shape==(384,128)
                for role,mat in zip('QKV',np.split(w,3,axis=0)):
                    split[key.removesuffix('.weight')+'.'+role+'.weight'] = mat
    assert len(split)==168
    np.savez(out,**split)

def verify(d):
    assert d.id.is_unique
    assert d.m.between(60,6000).all() and (d.n<=6000).all() and (d.n>=d.m).all()
    np.testing.assert_allclose(d.q,d.n/d.m)
    for c in ['distance','baseline','first']:
        assert d[c].between(0,np.sqrt(np.log(2))+1e-12).all()
    for c in ['slope_status','mle_status']:
        assert not d[c].isna().any()
    assert (d.ok.eq(1)==d.slope_status.eq('ok')).all()
    assert d.loc[d.ok.eq(1),'alpha'].between(1,6.5).all()
    assert d.loc[d.ok.eq(1),'k'].ge(2).all()
    np.testing.assert_allclose(d.distance-d.baseline,d.excess,atol=2e-14)
    for row in d.itertuples(index=False):
        x,y = json.loads(row.distances),json.loads(row.null_distances)
        assert len(x)==row.shuffles and len(y)==len(x)*(len(x)-1)//2
        assert np.allclose([np.mean(x),np.std(x,ddof=1),np.mean(y),x[0]],
                           [row.distance,row.distance_sd,row.baseline,row.first],
                           atol=2e-14,rtol=1e-12)
    print(d.groupby(['source','family','slope_status']).size().to_string())

def combine(src,out,profile):
    out.mkdir(exist_ok=True,parents=True)
    expected = {b.case_id(*c):c[-1] for t in b.design(profile) for c in b.cases(t)}
    s = pd.concat([pd.read_csv(p,dtype={'shuffle_seed':str}) for p in sorted(src.glob('synthetic*.csv'))],
                  ignore_index=True)
    assert s.source.eq('synthetic').all() and dict(zip(s.id,s.shuffles))==expected
    assert s.id.is_unique
    pairs = s[s.family.isin(['localized','pareto'])]
    idx = ['m','n','target','seed']
    p = pairs.pivot(index=idx,columns='family',values='alpha')
    assert len(p)*2==len(pairs)
    np.testing.assert_allclose(p.localized,p.pareto,equal_nan=True)
    r = pd.read_csv(src/'trained.csv',dtype={'shuffle_seed':str})
    z = pd.read_csv(src/'qkv.csv',dtype={'shuffle_seed':str})
    meta = json.loads((src/'real.json').read_text())
    assert len(meta['checkpoints'])==68 and len(r)==360
    assert set(r.id)=={'real/'+k for k in meta['matrices']}
    assert set(z.id)=={k.removesuffix('.weight')+'.'+role+'.weight'
                       for k in r.id if k.endswith('.attn.c_attn.weight') for role in 'QKV'}
    assert len(z)==168 and z.id.is_unique
    assert r.shuffles.eq(12).all() and z.shuffles.eq(12).all()
    d = pd.concat([s.sort_values('id'),r],ignore_index=True)
    verify(d)
    verify(z)
    d.to_csv(out/'combined.csv',index=False)
    z.to_csv(out/'qkv.csv',index=False)
    (out/'real.json').write_text(json.dumps(meta,indent=2)+'\n')
    summary = dict(profile=profile,synthetic=len(s),shapes=len(s[['m','n']].drop_duplicates()),
                   trained=len(r),qkv_sensitivity=len(z),primary_shuffles=int(d.shuffles.sum()),
                   qkv_shuffles=int(z.shuffles.sum()),valid_slope=int(d.ok.sum()))
    (out/'counts.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(summary)

if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode',choices=['smoke','qkv','combine'])
    p.add_argument('--input',type=Path)
    p.add_argument('--out',type=Path)
    p.add_argument('--profile',default='full',choices=['full','pilot'])
    a = p.parse_args()
    if a.mode=='smoke':
        smoke()
    elif a.mode=='qkv':
        qkv(a.input,a.out)
    else:
        combine(a.input,a.out,a.profile)
