"""Conduct a deterministic bootstrap prefix audit, without reporting low-B p-values."""
from pathlib import Path
import sys
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
import numpy as np
sys.path.insert(0,str(Path.cwd()))
import runner as b

N=8
PARTS=16
rows,arrays=b.load()
obs=b.csvread(Path('inputs/observed.csv'))
out=Path('results');out.mkdir(exist_ok=True)
assert obs.id.nunique()==884 and obs.revision.eq(b.prepare.REF).all()
def check(df,ids):
    subset=obs[obs.id.isin(ids)]
    assert set(df.id)==set(ids)
    assert df.rep.between(0,N-1).all()
    assert df.seed.eq(df.id.map(subset.groupby('id').seed.first())).all()
    assert not df.duplicated(['id','method','seed','rep']).any()
    assert df.groupby(['id','rep']).sample_sha256.nunique().eq(1).all()
    counts=df.groupby(['id','method']).size()
    assert counts.eq(N).all() and set(counts.index)==set(zip(subset[subset.status=='ok'].id,subset[subset.status=='ok'].method))
if sys.argv[1]=='collect':
    paths=sorted(Path('inputs').glob('prefix-*.csv.gz'))
    assert len(paths)==PARTS
    df=pd.concat([b.csvread(f) for f in paths])
    check(df,sorted(rows))
    t=df.groupby(['method','status']).size().reset_index(name='rows')
    t.to_csv(out/'prefix_coverage.csv',index=False)
    print('Verified paired draws',df.groupby(['id','rep']).ngroups,flush=True)
    print(t.to_string(index=False))
else:
    i=int(sys.argv[1]); assert 0<=i<PARTS
    labels=sorted(rows,key=lambda k:(-rows[k]['m'],k))[i::PARTS]
    def jobs():
        for key in labels:
            o=obs[obs.id==key]
            assert set(o.method)==set(b.methods(rows[key]))
            assert o.input_sha256.eq(rows[key]['sha256']).all()
            yield from b.batches(rows[key],arrays[key],o.to_dict('records'),0,N)
    path=out/('prefix-%02d.csv.gz'%i)
    with ProcessPoolExecutor(4) as pool:b.run_blocks(pool,list(jobs()),path)
    check(b.csvread(path),labels)
