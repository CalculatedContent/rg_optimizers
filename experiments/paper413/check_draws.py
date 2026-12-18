"""Check every per-draw digest, eligible method, result and threshold count from the raw archive."""
from pathlib import Path
import sys
from zipfile import ZipFile
import numpy as np
import pandas as pd

root = Path(sys.argv[1])
parts = root/'refits'
partial = '--partial' in sys.argv
read_csv = lambda path, **kw: pd.read_csv(path, float_precision='round_trip', low_memory=False, **kw)
audits = []
totals = []


def verify(i, historical):
    title='historical' if historical else 'refits'
    p = parts/f'boot413-{title}-{i}.zip'
    if not p.exists() and partial:
        return
    with ZipFile(p) as z:
        files = [n for n in z.namelist() if n.endswith('.csv.gz')]
        assert len(files)==(1 if historical else 3)
        sims=pd.concat([read_csv(z.open(f),compression='gzip') for f in files],ignore_index=True)
        s=read_csv(z.open(f'sensitivity-{i:02d}.csv' if historical else f'summary-{i:03d}.csv'))
    count=2520 if historical else 360
    assert not sims.duplicated(['id','seed','rep','method']).any()
    draws=sims.groupby(['id','seed','rep']).sample_sha256.nunique()
    assert draws.eq(1).all() and len(draws)==s.id.nunique()*count
    assert sims.sample_sha256.str.fullmatch('[0-9a-f]{64}').all()
    assert sims.rep.between(0,359).all()
    if historical:
        assert sims.seed.between(1,7).all()
    else:
        assert sims.seed.eq(sims.id.map(s.groupby('id').seed.first())).all()
        sil=sims[sims.method.eq('Silverstein') & sims.status.eq('ok')]
        if len(sil):
            assert sil.init_source.eq('full_ad').all() and sil.n_starts.eq(1).all()
            assert sil.grid_candidates.eq(13300).all()
    active=s[s.status.eq('ok')]
    groups=sims.groupby(['id','method'])
    assert set(groups.groups)==set(zip(active.id,active.method))
    for r in active.to_dict('records'):
        f=groups.get_group((r['id'],r['method']))
        assert len(f)==count==r['requested']
        metric=r['statistic']
        values=f.loc[f.status.eq('ok'),metric].dropna()
        assert len(values)==r['valid'] and (values>=r[metric]).sum()==r['exceed']
        assert count-len(values)==r['failed']
    audits.append(dict(study=title,shard=i,matrices=s.id.nunique(),draws=len(draws),refits=len(sims),
                       silverstein_refits=sims.method.eq('Silverstein').sum()))
    totals.append(s.assign(study=title))


for i in range(192):
    verify(i,False)
for i in range(24):
    verify(i,True)
a=pd.DataFrame(audits)
print(a.groupby('study')[['matrices','draws','refits','silverstein_refits']].sum())
if not partial:
    assert len(a)==216
    assert a.loc[a.study.eq('refits'),'draws'].sum()==318240
    assert a.loc[a.study.eq('historical'),'draws'].sum()==60480
    d=pd.concat(totals,ignore_index=True)
    for label, path in [('refits','boot/summary.csv'),('historical','sensitivity/vgg_sensitivity.csv')]:
        expected=read_csv(root/path)
        keys=['id','method']+(['statistic'] if label=='historical' else [])
        cols=keys+['status','requested','valid','failed','exceed','decision']
        actual=d[d.study.eq(label)]
        pd.testing.assert_frame_equal(expected[cols].sort_values(keys).reset_index(drop=True),
                                      actual[cols].sort_values(keys).reset_index(drop=True),check_dtype=False)
    (root/'audit').mkdir(exist_ok=True)
    a.to_csv(root/'audit'/'raw_shards.csv',index=False)
