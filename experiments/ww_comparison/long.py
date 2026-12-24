"""Run in the same directory as long_plan.csv and downloaded ww_long collected-*.zip files.
small 51520992588, medium 51521499853, bos 51522254924, midlarge 51523953006, apple 51525528500, large 51527237639.
One model run per model ID. Plain and BOS scores use identical labels; use documented BOS for Ettin and OpenELM where available.
"""
import zipfile,gzip,json,hashlib,pandas as pd,numpy as np
from pathlib import Path
from scipy.stats import rankdata

def atomic(df,name):
    tmp=Path('.'+name)
    df.to_csv(tmp,index=False,compression={'method':'gzip','mtime':0} if name.endswith('.gz') else None)
    tmp.replace(name)

def family(m):
    return {'Gemstone':'Gemstones','ettin':'Ettin','OpenELM':'OpenELM','SmolLM2':'SmolLM2','hubble':'Hubble','OLMo':'OLMo'}[m.split('-')[0]]

# If supplied, the provenance table pins collected archive checksums and run IDs.
archives=Path('long_archives.csv')
if archives.exists():
    for row in pd.read_csv(archives).itertuples():
        assert hashlib.sha256(Path(row.file).read_bytes()).hexdigest()==row.sha256,row.file
a,b={},{}
for f in ['small','medium','bos','midlarge','apple','large']:
    file=Path(f+'.zip')
    if not file.exists():continue
    with zipfile.ZipFile(file) as z:
        for n in sorted(z.namelist()):
            if n.endswith('.error.txt'):print('UNAVAILABLE',f,n,z.read(n)[-180:])
            if not n.endswith(('.json.gz','.bos.gz')):continue
            x=json.loads(gzip.decompress(z.read(n)))
            db=b if n.endswith('.bos.gz') else a
            key=(x['model'],x['step'])
            assert key not in db,(f,key)
            db[key]=x
assert set(b).issubset(a)
for prefix in ['ettin-','OpenELM-']:
    expected={k for k in a if k[0].startswith(prefix)}
    observed={k for k in b if k[0].startswith(prefix)}
    if observed or prefix=='ettin-':
        assert observed==expected,expected^observed
    elif expected:
        print('Awaiting BOS',prefix,len(expected))
plan=pd.read_csv('long_plan.csv').set_index(['model','step'])
items=[]
meta=[]
for k,x in sorted(a.items()):
    m,step=k
    assert x['revision']==plan.loc[k,'revision'],k
    y=b.get(k,x)
    for field in ['target_sha','weights_sha256','revision','step','targets']:assert y[field]==x[field]
    if 'labels_sha' in x and 'labels_sha' in y:assert x['labels_sha']==y['labels_sha']
    assert len(y['nll'])==16 and y['targets']==16384
    np.testing.assert_allclose(np.exp(sum(y['nll'])/y['targets']),y['ppl'])
    uid=m+'::'+x['revision']
    meta.append(dict(family=family(m),model=m,step=step,uid=uid,revision=x['revision'],tag=x['tag'],ppl=y['ppl'],ppl_plain=x['ppl'],bos=int(k in b),nll=y['nll'],nll_plain=x['nll'],target_sha=x['target_sha'],weights_sha256=x['weights_sha256'],ww=x['ww']))
    for r in x['fits']:
        if r['role'] not in ('K','Q'):continue
        valid=int(r['fit_ok'])
        items.append((family(m),m,'default',step,uid,y['ppl'],r['role'],r['block'],r['estimator'],r['alpha'] if valid else np.nan,r['k'],r['M'],r['N'],r['ks'],r['effective_rank'],valid))
d=pd.DataFrame(items,columns='family model seed step uid ppl role block estimator alpha k M N D er valid'.split())
c=pd.DataFrame(meta)
assert c.groupby('model').bos.nunique().eq(1).all()
assert c.uid.nunique()==len(c)==len(a)
assert c.groupby('model').target_sha.nunique().eq(1).all()
assert d.groupby(['uid','block','role']).estimator.nunique().eq(2).all()
assert d.groupby(['uid','block','role']).er.nunique().eq(1).all()
assert (d[d.valid==1][['alpha','k','N','D','er']]>0).all().all()
assert d.groupby(['uid','block']).size().eq(4).all()
print('Counts',len(c),len(d),d.valid.sum(),len(b),'BOS',len(plan)-len(a),'outstanding')
print(c.groupby('model').size())
atomic(c,'long_checkpoint.csv')
atomic(d,'long.csv.gz')
# Match ww_long paired validation-window bootstrap. Checkpoints never resampled.
w=np.random.default_rng(20261223).multinomial(16,np.ones(16)/16,size=2048)
s=[]
v=d[d.valid.eq(1)].copy()
v['wt']=v.k/v.N
v['num']=v.wt*v.alpha
for m,g in c.groupby('model'):
    g=g.sort_values('step')
    scores=w@np.stack(g.nll).T/16384
    for scope in ['K','Q','KQ']:
        for e in ['mle','slope_mp']:
            sub=v[(v.model==m)&(v.estimator==e)&v.role.isin(list(scope))]
            h=sub.groupby('uid')[['num','wt']].sum().reindex(g.uid)
            alpha=h.num/h.wt
            mask=alpha.notna().values
            if mask.sum()<3:continue
            b=rankdata(alpha[mask])
            x=rankdata(np.vstack([g.ppl_plain.values,g.ppl.values,scores])[:,mask],axis=1)
            b=b-b.mean();x=x-x.mean(axis=1,keepdims=True)
            rho=(x@b)/(np.linalg.norm(x,axis=1)*np.linalg.norm(b))
            lo,med,hi=np.quantile(rho[2:],[.025,.5,.975])
            s.append([m,e,scope,mask.sum(),rho[0],rho[1],lo,med,hi,np.mean(rho[2:]>0)])
summary=pd.DataFrame(s,columns='model estimator scope n rho_plain rho_used lo median hi positive_share'.split())
atomic(summary,'long_sensitivity.csv')
print(summary[(summary.scope=='KQ')&(summary.estimator=='slope_mp')].round(3).to_string(index=False))
