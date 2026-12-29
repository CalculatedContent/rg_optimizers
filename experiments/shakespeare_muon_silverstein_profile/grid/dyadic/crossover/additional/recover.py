"""Recover the two MLP cohorts from original checkpoints and de-duplicate them.

Use 'python -B recover.py --help' for CLI and 'load()' to read the packed arrays.
"""
import argparse, ast, csv, hashlib, io, json, lzma, re, struct, sys, zipfile, os, multiprocessing
from pathlib import Path
from collections import Counter, defaultdict

HERE=Path(__file__).resolve().parent
BASE=HERE.parents[1]
REFERENCE='607837e2b4dec8e2fac7644676d6b4fbccb415349e3c7b87b43c6752764bfb94'
CHUNK_SIZE=420000
def sha(b):
    return hashlib.sha256(b).hexdigest()
def read(p):
    with p.open(newline='') as f:return list(csv.DictReader(f))
def write(name,rows):
    with (HERE/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def index(reference):
    assert sha(reference.read_bytes())==REFERENCE
    with zipfile.ZipFile(reference) as z:
        fits=[r for r in csv.DictReader(io.TextIOWrapper(z.open('fits.csv')))
              if r['group'] in ('FashionMNIST','SETOL') and r['method']=='MLE']
    assert len(fits)==len(set(r['case'] for r in fits))==len(set(r['digest'] for r in fits))==810
    checkpoints={r['checkpoint_sha256']:r['checkpoint'] for r in read(BASE/'vectors'/'performance_sources.csv')
                 if r['checkpoint_sha256'] and r['checkpoint'].startswith(('setol_', 'fm_'))}
    existing={r['label']:r for r in read(BASE/'extra.csv')}
    result=[]
    for r in fits:
        if r['group']=='SETOL':
            lr,seed=re.fullmatch(r'inputs/LR_(\d+)/seed_(\d+)/final.npz',r['source']).groups()
            block=1+int(r['role'].split('.')[0])//2
            name=f'setol_lr{lr}_seed{seed}'
            newname=f'setol_lr{lr}_seed{seed}_final'
            suffix=f'_fc{block}'
        else:
            setting,arm,seed=re.fullmatch(r'runs/([^/]+)/([^/]+)/seed_(\d+)/final.pt',r['source']).groups()
            assert seed==r['seed'] and arm==r['optimizer']
            name='fm_'+setting.replace('.','p')+f'_{arm}_s{seed}_e{int(float(r["epoch"]))}'
            newname=name
            suffix='_'+r['role']
        old=checkpoints.get(r['checkpoint_sha256'])
        if old:
            assert name==old and old+suffix in existing
        label=(old or newname)+suffix
        assert (label in existing)==bool(old)
        result.append(dict(shard=r['shard'],case=r['case'],status='existing' if old else 'new',
                           label=label,checkpoint_sha256=r['checkpoint_sha256'],reference_digest=r['digest']))
    assert len(set(r['label'] for r in result))==810
    assert Counter(r['status'] for r in result)=={'existing':276,'new':534}
    return fits,result

# Two OpenBLAS instruction paths were needed to reproduce the original hashes.
HASWELL={'precision-fashion-20-31001-0','precision-fashion-20-31005-0',
         'precision-fashion-20-31003-0','precision-fashion-60-31003-0','precision-setol-setol-32-0'}

def init_worker(core):
    os.environ['OPENBLAS_NUM_THREADS']='1'
    os.environ['OPENBLAS_CORETYPE']=core

def extract_archive(options):
    from weights import load_pt
    import numpy as np
    folder,source,grouped=options
    aid,name,size,digest=source
    path=folder/(str(aid)+'.zip')
    assert path.stat().st_size==size
    with path.open('rb') as fp:assert hashlib.file_digest(fp,'sha256').hexdigest()==digest[7:]
    out={}
    fashion=name.startswith('Fashion')
    with zipfile.ZipFile(path) as z:
        if fashion:
            member,=[n for n in z.namelist() if n.endswith('.zip')]
            inner=zipfile.ZipFile(io.BytesIO(z.read(member)))
        for (f,e),rows in grouped.items():
            assert len(rows)==3
            r=rows[0]
            if fashion:
                filename='source_epoch_020.pt' if e==20 else 'final.pt'
                key=f.replace('final.pt',filename)
                done=json.loads(inner.read(f.replace('final.pt','done.json')))
                raw=inner.read(key)
                assert sha(raw)==done['checkpoint_hashes'][filename]==r['checkpoint_sha256']
                ck=load_pt(raw)
                seed=int(r['seed']);step=e
                assert ck['epoch']==e and ck['spec']==done['spec']==ast.literal_eval(r['setting'])
                assert ck['spec']['seed']==seed and ck['spec']['arm']==r['optimizer']
                h=hashlib.sha256()
                for k,v in ck['model'].items():h.update(k.encode());h.update(v.tobytes())
                assert h.hexdigest()==ck['model_hash']
                if e==20:assert done['parent_checkpoint_sha256']==sha(raw)
                model=ck['model']
            else:
                key=f.removeprefix('inputs/')
                raw=z.read(key)
                assert sha(raw)==r['checkpoint_sha256']
                with np.load(io.BytesIO(raw),allow_pickle=False) as npz:
                    model=dict(npz)
                seed=int(model['seed']);step=int(model['epoch'])
                assert f'/seed_{seed}/' in f
            for d in rows:
                assert r['checkpoint_sha256']==d['checkpoint_sha256']
                role=d['role']
                block=int(role[2:]) if fashion else int(role.split('.')[0])//2+1
                w=model[role.lower()+'.weight' if fashion else role]
                assert w.shape==(int(float(d['left_dim'])),int(float(d['right_dim'])))
                s=np.linalg.svd(np.asarray(w,dtype=float),full_matrices=False)[1]
                x=np.asarray(s[::-1]**2,dtype='<f8')
                assert np.isfinite(x).all() and x[0]>=0 and x[-1]>0 and np.all(np.diff(x)>=0)
                assert x.size==int(d['m'])
                assert abs(x.sum()/x[-1]-float(d['stable_rank']))<1e-8
                assert np.isclose(x[0]/x[-1],float(d['min_relative']),rtol=1e-7,atol=1e-14)
                out[d['case']]=(x,dict(group='Fashion' if fashion else 'SETOL',seed=seed,stage='final',
                        step=step,block=block,role=f'FC{block}',n=d['n'],m=d['m'],source=key,
                        digest=sha(x.tobytes()),shard=d['shard'],case=d['case'],archive=aid,
                        checkpoint_sha256=d['checkpoint_sha256'],reference_digest=d['digest']))
        if fashion:inner.close()
    print(name,'recovered',len(out),'bit-identical',sum(x[1]['digest']==x[1]['reference_digest'] for x in out.values()),flush=True)
    return out

def gather(folder,reference,jobs):
    from concurrent.futures import ProcessPoolExecutor
    fits,crosswalk=index(reference)
    sources=json.loads((HERE/'sources.json').read_text())
    by_source=defaultdict(lambda:defaultdict(list))
    for row in fits:
        if row['group']=='SETOL':
            tag='setol-LR-'+row['source'].split('/')[1].split('_')[1]
            epoch=0
        else:
            tag='Fashion-Retry01-Seed'+row['seed']
            epoch=int(float(row['epoch']))
            assert epoch in (20,60)
        by_source[tag][row['source'],epoch].append(row)
    assert set(by_source)=={a[1] for a in sources}

    sys.path.insert(0,str(BASE/'functional'))
    out={}
    for core in ('Haswell','SkylakeX'):
        params=[]
        for src in sorted(sources,key=lambda a:a[0]):
            subset={k:v for k,v in by_source[src[1]].items()
                    if (v[0]['shard'] in HASWELL)==(core=='Haswell')}
            if subset:params.append((folder,src,subset))
        with ProcessPoolExecutor(max_workers=jobs,mp_context=multiprocessing.get_context('spawn'),
                                 initializer=init_worker,initargs=(core,)) as pool:
            for extracted in pool.map(extract_archive,params):out.update(extracted)
    assert len(out)==810
    return out,crosswalk

def verify(out,crosswalk):
    import numpy as np
    canonical={}
    by_shape=defaultdict(dict)
    hashes={}
    for stem in ['atlas','extra']:
        spectra=json.loads((BASE/(stem+'.json')).read_text())
        rows=read(BASE/(stem+'.csv'))
        for r in rows:
            label=r['label']
            x=np.asarray(spectra[label],dtype='<f8')
            canonical[label]=x
            hashes[sha(x.tobytes())]=label
            by_shape[(int(r['m']),int(r['n']))][label]=x
    assert len(canonical)==1768
    known={k:(list(v),np.stack(list(v.values()))) for k,v in by_shape.items()}
    bank=defaultdict(dict)
    additions=[]
    for row in crosswalk:
        label=row['label']
        x,meta=out[row['case']]
        assert sha(x.tobytes())==meta['digest']
        shape=int(meta['m']),int(meta['n'])
        labels,matrix=known.get(shape,([],None))
        dist=np.linalg.norm(matrix-x,axis=1)/np.linalg.norm(x) if labels else np.array([])
        matches={labels[k] for k in np.flatnonzero(dist<=1e-8)}
        expected={label} if row['status']=='existing' else set()
        assert matches==expected,(label,matches,expected)
        if meta['digest'] in hashes:assert hashes[meta['digest']]==label
        if row['status']=='new':
            assert label not in canonical
            additions.append(dict(label=label,**meta))
        row.update(blas_core='Haswell' if meta['shard'] in HASWELL else 'SkylakeX',local_digest=meta['digest'],reference_equal=int(meta['digest']==meta['reference_digest']),
                   nearest_canonical=labels[dist.argmin()] if labels else '',
                   relative_l2=float(dist.min()) if labels else '')
        bank[shape][label]=x
    # Pairwise comparison within the replay set, independent of filenames.
    for group in bank.values():
        array=np.stack(list(group.values()))
        for i,x in enumerate(array):
            assert not np.any(np.linalg.norm(array[:i]-x,axis=1)<=1e-8*np.linalg.norm(x))
    assert len(additions)==534
    assert all(r['reference_equal'] for r in crosswalk), 'Use an equivalent LAPACK build for exact replay'
    write('crosswalk.csv',crosswalk)
    write('manifest.csv',additions)
    raw=b''.join(out[r['case']][0].tobytes() for r in additions)
    packed=lzma.compress(b''.join(raw[j::8] for j in range(8)),preset=4)
    prefix='additional.f64.xz.'
    for k in range(0,len(packed),CHUNK_SIZE):
        (HERE/(prefix+f'{k//CHUNK_SIZE:02d}')).write_bytes(packed[k:k+CHUNK_SIZE])
    print('Recovered',len(additions),'additional matrices,',len(packed),'bytes compressed')
    assert len(load())==len(additions)

def load():
    """Return new spectra in ascending order, verifying SHA-256 per spectrum."""
    rows=read(HERE/'manifest.csv')
    data=lzma.decompress(b''.join(p.read_bytes() for p in sorted(HERE.glob('additional.f64.xz.*'))))
    raw=bytearray(len(data))
    stride=len(data)//8
    for j in range(8):raw[j::8]=data[j*stride:(j+1)*stride]
    offset=0
    out={}
    for r in rows:
        m=int(r['m'])
        block=raw[offset:offset+8*m]
        if sha(block)!=r['digest'] or r['digest']!=r['reference_digest']:
            raise ValueError('Spectrum hash mismatch: '+r['label'])
        out[r['label']]=list(struct.unpack('<'+str(m)+'d',block))
        offset+=8*m
    if offset!=len(raw) or len(out)!=534:raise ValueError('Spectrum count mismatch')
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archives',type=Path,help='Original Actions ZIPs named by artifact ID')
    p.add_argument('--reference',type=Path,help='Crossover result ZIP')
    p.add_argument('--jobs',type=int,default=2)
    p.add_argument('--output',type=Path,help='Optional JSON destination')
    a=p.parse_args()
    if bool(a.archives)!=bool(a.reference):p.error('Supply reference and archives together')
    if a.archives:verify(*gather(a.archives,a.reference,a.jobs))
    result=load()
    print('Verified',len(result),'spectra')
    if a.output:a.output.write_text(json.dumps(result,separators=(',',':')))
