"""Independent integrity checks. Run after report.py from this folder."""
import pandas as pd, numpy as np, fitz, json,hashlib
from pathlib import Path
p=Path('results/report')
d=pd.read_csv(p/'measurements.csv',dtype={'seed':str},float_precision='round_trip')
ix=pd.read_csv(p/'index.csv',dtype={'seed':str})
key=['group','seed','stage','block','role']
assert len(ix)==392 and not ix.duplicated(key).any()
assert len(d)==1176 and not d.duplicated(key+['method']).any()
assert d.digest.nunique()==392 and (d.groupby(key).digest.nunique()==1).all()
assert d.groupby('method').alpha.count().to_dict()=={'MLE':392,'Slope-MP':374,'Silverstein':286}
assert (d.status.eq('ok')==d.alpha.notna()).all()
pairs=d.pivot(index='digest',columns='method',values='alpha')
s=d[d.method=='Silverstein'].set_index('digest').dropna(subset=['alpha'])
np.testing.assert_allclose(s.init,pairs.loc[s.index,'Slope-MP'],rtol=1e-10)
e=d.dropna(subset=['gap'])
np.testing.assert_allclose(e.gap,e.erg-e.k)
assert d.p.dropna().between(.001,1).all() and d.hill_refit_p.dropna().between(.001,1).all()
assert (d.common_h.dropna()>=13).all()
for path in p.parent.glob('*.jsonl'):
    for l in open(path):
        a=json.loads(l)
        x=np.asarray(a['x'],dtype='<f8')
        assert len(x)==a['m'] and np.all(np.diff(x)>=0)
        g=d[d.digest==hashlib.sha256(x.tobytes()).hexdigest()]
        assert len(g)==3
        for r in g.dropna(subset=['alpha']).itertuples():
            if r.method=='MLE':
                tail=x[x>=r.cut]
                assert abs(1+1/np.log(tail/r.cut).mean()-r.alpha)<1e-8
            t=r.common_cut
            v=x[x>t]
            err=(1-r.alpha)*np.log10(v/t)-np.log10((np.arange(len(v),0,-1)-.5)/len(v))
            assert np.isclose(np.sqrt(np.mean(err**2)),r.common_rmse)
for name,g in ix.groupby('file'):
    with fitz.open(p/name) as doc:
        assert len(doc)==len(g)+(16 if name.startswith('01') else 0)
        assert g.page.nunique()==len(g)
        for r in g.itertuples():
            text=doc[r.page-1].get_text()
            assert 'Reading this matrix' in text and f'L{r.block} {r.role}' in text
            assert (p/'plots'/r.plot).is_file()
assert len(list((p/'plots').glob('*.png')))==400
# Recompute both full CDF distances from the archived fitted curves.
curves={}
for f in (p.parent/'fits').glob('part-*.npz'):
    with np.load(f,allow_pickle=False) as z:curves.update(dict(z))
assert len(curves)==d.full_ks.count()==660
for r in d[d.full_ks.notna()].itertuples():
    F=curves[r.digest+'_'+r.method]
    assert len(F)==r.m and np.all(np.diff(F)>=-1e-10)
    i=np.arange(r.m)/r.m
    assert np.isclose(r.full_ks,max(np.max(F-i),np.max(i+1/r.m-F)))
    assert np.isclose(r.full_rmse,np.sqrt(np.mean((F-i-.5/r.m)**2)))
assert (d.loc[d.method=='MLE','gap']==1).all()
ctl=pd.read_csv(p/'matched_controls.csv')
assert ctl.seed.nunique()==24 and ctl.digest.nunique()==144
assert (ctl.groupby(['seed','target','method']).n.nunique()==2).all()
assert set(ctl.n)=={128,384} and set(ctl.target)=={0,2,3}
delta=pd.read_csv(p.parent/'release_comparison.csv')
assert len(delta)==len(d) and set(delta.digest)==set(d.digest)
assert d.full_pair.sum()==858
print('Verified 392 spectra, 1,176 attempts, 286 paired initializations, 408 pages and 400 plots.')
