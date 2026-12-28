"""Extract the original Open-Sci measurement artifacts. Supply the archived zip directory and results path."""
from pathlib import Path
from io import BytesIO
import numpy as np
import pandas as pd
import hashlib,json,math,sys,zipfile
D=Path(sys.argv[1]);root=Path(sys.argv[2]);out=Path('data');out.mkdir(exist_ok=True)
manifest={k:v for v,k in (l.split(maxsplit=1) for l in (root/'SHA256SUMS').read_text().splitlines())}
h=lambda b:hashlib.sha256(b).hexdigest()
def get(name):
    b=(root/name).read_bytes()
    assert h(b)==manifest[name]
    return b
p=json.loads(get('provenance.json'))
s=pd.read_csv(BytesIO(get('scores.csv'))).set_index('revision')
sumry=pd.read_csv(BytesIO(get('summary.csv'))).set_index('dataset')
cols='run_sha ww_block ww_role ww_estimator M N num_evals num_pl_spikes alpha status D sigma gram_effective_rank sharp_mp_posterior_k sharp_mp_count_above_onset stable_rank lambda_max log_spectral_norm num_traps'.split()
pieces=[]
for a in p['artifacts']+[dict(id=p['previous_artifact'],shard='c4',sha256=p['previous_digest'])]:
    path=D/('shard%s.zip'%a['shard'])
    if not path.exists():path=D/('github-actions-artifact-%s.zip'%a['id'])
    assert h(path.read_bytes())==a['sha256'],path
    with zipfile.ZipFile(path) as z:
        val=z.read('SHA256SUMS' if a['shard']=='c4' else 'manifest-%s.sha256'%a['shard']).decode()
        files={str(Path(k)):v for v,k in (l.split(maxsplit=1) for l in val.splitlines())}
        for k,v in files.items():
            assert h(z.read(k))==v,k
        for name in files:
            if not name.endswith('/metrics.parquet'):continue
            meta=json.loads(z.read(name.replace('metrics.parquet','record.json')))
            pin=meta['checkpoint'];n=pin['sha'];sc=s.loc[n]
            assert pin['weights_sha256']==sc.source_sha256 and pin['tensor_sha256']==sc.tensor_sha256
            test=meta['scores']['test']
            assert len(test['nll'])==64 and test['targets']==16384
            assert test['target_sha']=='6ef96c9bc5a648c4c05128d58cbc20fe565aa0cda605ea6667df47d9da05a8d5'
            assert test['labels_sha']=='939842e7f4d1d5289aa134a89817f1548d740510248645647fb2928d74743612'
            loss=math.fsum(test['nll'])/test['targets']
            assert math.isclose(loss,sc.test_loss,rel_tol=1e-12) and math.isclose(math.exp(loss),sc.test_ppl,rel_tol=1e-12)
            raw=pd.read_parquet(BytesIO(z.read(name)),columns=cols)
            assert set(raw.run_sha)=={n} and len(raw)==310
            pieces.append(raw.assign(dataset=sc.dataset,t=sc.publisher_step,ppl=sc.test_ppl,tag=sc.tag,shown=sc.plotted))
assert len(pieces)==284
df=pd.concat(pieces,ignore_index=True)
ids=['tag','ww_role','ww_block','ww_estimator']
for d,row in sumry.iterrows():
    ref=pd.read_csv(BytesIO(get(row.slug+'/matrices.csv.gz')),compression='gzip').set_index(ids).sort_index()
    f=df[df.dataset==d].set_index(ids).sort_index()
    assert ref.index.equals(f.index) and f.index.is_unique
    for col in ['alpha','D','gram_effective_rank','num_traps']:assert np.allclose(f[col],ref[col],equal_nan=True,rtol=1e-12,atol=1e-12)
    assert (ref.status==f.status).all()
df.rename(columns={'ww_block':'block','ww_role':'role','ww_estimator':'estimator','num_pl_spikes':'k','gram_effective_rank':'er'},inplace=True)
df['valid']=np.isfinite(df.alpha)&df.alpha.gt(1)&df.status.eq('success')
assert df.M.eq(512).all() and df.num_evals.eq(512).all()
assert df.N.eq(df.role.map({'K':512,'Q':512,'O':512,'V':512,'gate':2256,'up':2256,'down':2256,'token_embedding':50304})).all()
good=df[df.valid]; sm=good[good.estimator=='Slope-MP'];ml=good[good.estimator=='MLE']
assert sm.sigma.isna().all() and sm.k.eq(sm.sharp_mp_posterior_k).all()
assert good.k.gt(0).all() and good.k.le(512).all()
print(good.groupby('estimator').agg({'alpha':['min','max','count'],'k':['min','max'],'log_spectral_norm':['min','max'],'stable_rank':['min','max'],'sigma':['min','max']}).round(4).to_string())
print('sigma formula error max',np.max(abs(ml.sigma-(ml.alpha-1)/np.sqrt(ml.k))))
df=df.sort_values(['dataset','t','estimator','block','role']).reset_index(drop=True)
df.to_parquet(out/'matrices.parquet',compression='zstd',index=False)
print(len(df),'matrix rows on',df.run_sha.nunique(),'pins');print('All release and Archive checks passed')
