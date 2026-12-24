"""Validate source records, deduplicate retries and write lossless input packs for each batch."""
from pathlib import Path
import json,gzip,csv,hashlib,zipfile,io,sys,math
import numpy as np
import pandas as pd
base=Path('archive/expanded')
def csvsave(d,p):
    d.to_csv(p,index=False,compression={'method':'gzip','mtime':0,'compresslevel':5} if str(p).endswith('gz') else None)
def sha(file):return hashlib.sha256(Path(file).read_bytes()).hexdigest()
def verify(x,r):
    assert x['ww']=='8fcfe6d1b358b790921ea4e2d8050686bf1963d6'
    for c in r:
        if c=='ppl':assert x[c]==float(r[c])
        else:assert str(x[c])==r[c],(c,x[c],r[c])
    assert len(x['weights_sha256'])==64
    for z in ([] if x['family']=='Pico' else [x,x.get('bos_eval')]):
        if z is None:continue
        assert len(z['nll'])==16 and z['target_sha']==x['target_sha'] and z['labels_sha']==x['labels_sha']
        assert math.isclose(math.fsum(z['nll'])/z['targets'],z['loss'],rel_tol=1e-12)
        assert math.isclose(math.log(z['ppl']),z['loss'],rel_tol=1e-12)
    fits=x['fits'];pairs={}
    for a in fits:
        i=a['block'],a['role'];pairs.setdefault(i,[]).append(a)
        if a['fit_ok']:
            assert 1<a['alpha'] and a['ks']>=0 and 0<a['k']<=a['M'] and a['xmin']>0
        else:assert a['alpha'] is None
        assert 0<a['M']<=a['N']
    roles=set(r for b,r in pairs)
    assert roles in [{'K','Q','V','O','up','down'},{'K','Q','V','O','up','gate','down'}]
    depth=max(i for i,j in pairs)+1
    assert len(pairs)==depth*len(roles)
    for (i,j),g in pairs.items():
        assert [a['estimator'] for a in g]==['mle','slope_mp']
        a=g[0];v=np.asarray(a['eigenvalues'])
        assert len(v)==a['M'] and np.isfinite(v).all() and (v>=0).all()
        p=v[v>0]/v.sum()
        assert math.isclose(float(np.exp(-np.dot(p,np.log(p)))),a['effective_rank'],rel_tol=1e-10)
        assert v.max()==a['lambda_max'] and a['effective_rank']==g[1]['effective_rank']
    return depth,','.join(sorted(roles))
def process(name):
    info=json.load(open(name+'.source.json'))
    src=Path(name+'.zip')
    assert sha(src)==info['sha256']
    rows=list(csv.DictReader(open(name+'.csv')))
    plan={(r['model'],int(r['step'])):r for r in rows}
    assert len(plan)==len(rows)
    failed=[];done=set();meta=[];raw=[];packs=[];target=base/name
    target.mkdir(exist_ok=True,parents=True)
    for old in target.glob('raw-*.zip'):old.unlink()
    writer=None
    with zipfile.ZipFile(src) as z:
        for n in sorted(z.namelist()):
            if not n.endswith('.json.gz'):continue
            blob=z.read(n);x=json.loads(gzip.decompress(blob));key=x['model'],x['step']
            assert key not in done
            depth,roles=verify(x,plan[key]);done.add(key)
            if writer is None or writer.fp.tell()+len(blob)>5800000:
                if writer:writer.close()
                path=target/f'raw-{len(packs):02d}.zip'
                packs.append(path)
                writer=zipfile.ZipFile(path,'w')
            writer.writestr(zipfile.ZipInfo(n),blob)
            uid=x['model']+'::'+x['revision']+(('::'+x['subdir']) if x.get('subdir') else '')
            y=x['bos_eval'] if x['family']=='Ettin' else x
            alt=x.get('bos_eval') or {}
            m={c:x.get(c) for c in ['family','model','step','repo','revision','main','tag','weights_sha256','ww','axis','available','subdir','weights','tokenizer','tokenizer_sha256','config_sha256','merges_sha256']}
            if x['family']=='Pico':
                uid=x['uid']
                m.update(seed='default',uid=uid,depth=depth,roles=roles,scope='block',eval_corpus=x['eval_corpus'],source=name,run_id=info['run'],ppl=x['ppl'],raw_pack=path.name,raw_file=n,raw_sha256=hashlib.sha256(blob).hexdigest())
                assert depth==12 and x['ppl']>0
            else:
                m.update(seed='default',uid=uid,depth=depth,roles=roles,scope='block',eval_corpus='WikiText-2 validation',source=name,run_id=info['run'],bos=int(y is not x),ppl_plain=x['ppl'],ppl_bos=alt.get('ppl'),window_width=y['targets']//16,raw_pack=path.name,raw_file=n,raw_sha256=hashlib.sha256(blob).hexdigest(),nll_windows=y['nll'],nll_windows_plain=x['nll'],nll_windows_bos=alt.get('nll'))
                m.update({k:y[k] for k in ['ppl','targets','loss','target_sha','labels_sha','input_target_sha']})
            meta.append(m)
            for a in x['fits']:
                raw.append([x['family'],x['model'],'default',x['step'],uid,y['ppl'],a['role'],a['block'],a['estimator'],a['alpha'],a['k'],a['M'],a['N'],a['ks'],a['effective_rank'],int(a['fit_ok']),a['xmin'],a['lambda_max']])
        if writer:writer.close()
        for n in z.namelist():
            if n.endswith('.error.txt'):failed.append((n,z.read(n).decode()))
            if n.endswith('environment.txt'):(target/('environment-'+n.split('/')[0]+'.txt')).write_bytes(z.read(n))
    f=pd.DataFrame(raw,columns='family model seed step uid ppl role block estimator alpha k M N D er valid xmin lambda_max'.split())
    m=pd.DataFrame(meta)
    print(name,len(plan),len(done),len(f),len(packs),'failures',len(failed),flush=True)
    for n,err in failed:print(n,err[-210:])
    if len(m):
        assert m.uid.is_unique
        if 'target_sha' in m:assert m.groupby('model').target_sha.nunique().max()==1
        csvsave(m.sort_values(['model','step']),target/'checkpoints.csv.gz')
        csvsave(f,target/'projections.csv.gz')
    with open(target/'missing.csv','w') as out:
        w=csv.DictWriter(out,list(rows[0]));w.writeheader()
        for k in sorted(plan.keys()-done):w.writerow(plan[k])
    info['completed']=len(done);info['planned']=len(plan)
    info['raw_packs']={p.name:sha(p) for p in packs}
    (target/'source.json').write_text(json.dumps(info,indent=2))
    envs=sorted(target.glob('environment-*.txt'))
    seen=set()
    for v in envs:
        h=sha(v)
        if h in seen:v.unlink()
        else:seen.add(h)
if __name__=='__main__':
    for name in sys.argv[1:]:process(name)
