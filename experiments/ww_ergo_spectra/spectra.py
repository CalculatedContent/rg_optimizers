"""Full, unshuffled ERGO singular-value spectra and paired WW 0.9.3 fits."""
from pathlib import Path
import csv, hashlib, json, math, os, sys, time, traceback
import numpy as np
from scipy import linalg

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / 'ww_ergo_traps' / 'full'))
import check as ck
from aggregate import splitrows

def decode(data, dtype):
    if dtype == 'BF16':
        u = np.frombuffer(data, '<u2').astype('<u4')
        np.left_shift(u, 16, out=u)
        a = u.view('<f4')
    else:
        assert dtype == 'F32'
        a = np.frombuffer(data, '<f4')
    a = a.astype(np.float64)
    if not np.isfinite(a).all():
        raise ValueError('nonfinite weight')
    return a

def gram(parts, m):
    """Accumulate the smaller Gram matrix. parts yields tiles with m columns."""
    G = np.zeros((m,m), order='F', dtype=np.float64)
    trace = 0.
    for w in parts:
        assert w.shape[1] == m and w.dtype == np.float64
        trace += float(np.einsum('ij,ij->',w,w))
        G = linalg.blas.dsyrk(1.,np.asfortranarray(w.T),beta=1.,c=G,lower=1,overwrite_c=1)
    assert trace > 0 and math.isclose(np.trace(G),trace,rel_tol=1.e-10)
    x = linalg.eigvalsh(G, lower=True, overwrite_a=True, driver='evd',check_finite=False)
    assert len(x)==m and np.isfinite(x).all() and x[0]>=-1.e-11*x[-1]
    nclip = int(np.sum(x<0))
    x = np.maximum(x,0.)
    assert math.isclose(x.sum(), trace, rel_tol=1.e-10)
    return x,trace,nclip

def vectors():
    out=[]
    for s,h in enumerate(ck.INV,1):
        for k,v in h['tensors'].items():
            if len(v['shape'])!=1: continue
            a,b=v['data_offsets']
            out.append(dict(name=k,block=s-2 if s>1 else None,shard=s,role='vector',
                    kind='vector',shape=v['shape'],dtype=v['dtype'],
                    lo=h['header_bytes']+a,hi=h['header_bytes']+b))
    assert len(out)==len({v['name'] for v in out})==639
    return out

def planned():
    mats=ck.plan()
    for m in mats:
        m['kind']='scale' if m['role']=='norm' else 'weight'
    return mats

def group(m):
    # 126 groups of 256 routed projections, 16 non-expert groups and 2 vocabulary groups.
    if m['role'] in ('ed','eu'):
        return 2*(m['block']-1) + int(m['role']=='eu')
    if m['shard']==1:
        return 143 if m['role']=='head' else 142
    return 126+m['block']//4

def clean(v):
    if isinstance(v,np.generic): v=v.item()
    return None if isinstance(v,float) and not math.isfinite(v) else v

def metrics(ww,x,m):
    from weightwatcher.WW_sharp_mp import sharp_mp_erg,frobenius_erg
    from weightwatcher.RMT_Util import matrix_entropy,matrix_rank
    assert len(x)==m['M'] and np.all(np.diff(x)>=0) and x[0]>=0 and x[-1]>0
    sv=np.sqrt(x)
    rank=int(matrix_rank(sv,m['N']))
    r=dict(num_evals=len(x),norm=x.sum(),lambda_max=x[-1],sv_min=sv[0],sv_max=sv[-1],
           spectral_norm=x[-1],stable_rank=x.sum()/x[-1],matrix_rank=rank,
           rank_loss=len(x)-rank,weak_rank_loss=int(np.sum(x<1.e-6)),
           entropy=matrix_entropy(sv,m['N']),spectral_participation=x.sum()**2/(x@x))
    for p,pkg in [('mle','ww'),('slope','sharp_mp')]:
        d={}
        args={} if pkg=='ww' else dict(matrix_shape=(m['M'],m['N']),sharp_mp_details=d)
        try:
            a,_,lo,hi,D,sigma,k,_,_,status,warn=ww.fit_powerlaw(
                x.copy(),pl_package=pkg,plot=False,savefig=False,**args)
            ok=(status=='success' and np.isfinite(a) and a>1 and np.isfinite(D)
                and 0<=D<=1 and 0<k<=len(x) and lo>0)
            reason='' if ok else (d.get('sharp_mp_error') or str(warn) or str(status))
        except (ValueError,ArithmeticError,np.linalg.LinAlgError) as e:
            reason=repr(e)
            ok=False
            warn=''
        r.update(d)
        r[p+'_status']='success' if ok else 'failed'
        r[p+'_reason']=reason
        r[p+'_warning']=warn
        for name,val in zip(['alpha','xmin','xmax','D','sigma','k'],
                            [a,lo,hi,D,sigma,k] if ok else [None]*6):
            r[p+'_'+name]=val
        if ok:
            r[p+'_alpha_weighted']=a*np.log10(x[-1])
            r[p+'_log_alpha_norm']=a*np.log10(x[-1])+np.log10(np.sum((x/x[-1])**a))
            if pkg=='sharp_mp':
                g=sharp_mp_erg(x,a,lo,k)
                r.update(ERG_gap_new=g['ERG_gap'],num_ERG_spikes_new=g['num_ERG_spikes'],
                         ERG_log_scale=g['sharp_mp_erg_log_scale'],**frobenius_erg(x,k))
            else:
                r.update({'mle_'+key:v for key,v in frobenius_erg(x,k).items()})
    return {k:clean(v) for k,v in r.items()}

def simple(raw,m):
    w=decode(raw,m['dtype']).reshape(m['shape'])
    return gram([w if w.shape[0]>=w.shape[1] else w.T],m['M'])

def vocab(m):
    assert m['shape']==[262144,8192]
    sha=hashlib.sha256()
    def pieces():
        fn=ck.verify_header(m['shard'])
        nbyte=(4 if m['dtype']=='F32' else 2)*m['M']*2048
        for a in range(m['lo'],m['hi'],nbyte):
            raw=ck.read(fn,a,min(m['hi'],a+nbyte))
            sha.update(raw)
            yield decode(raw,m['dtype']).reshape(-1,m['M'])
    x,t,c=gram(pieces(),m['M'])
    return sha.hexdigest(),x,t,c

def compute(m,splits):
    if m['role'] in ('head','emb'):
        yield m,*vocab(m),'streamed_gram'
        return
    raw=ck.fetch(m)
    digest=hashlib.sha256(raw).hexdigest()
    if m['kind']=='vector':
        v=decode(raw,m['dtype'])
        assert list(v.shape)==m['shape']
        yield m,digest,v,None,None,'vector'
        return
    yield m,digest,*simple(raw,m),'gram'
    if m['role']!='QKV': return
    b=m['block']
    assert digest==ck.EXPECTED[str(b)]['qkv_sha256']
    folder=ROOT.parent/'ww_ergo'/'raw'/f'block_{b:02d}'
    with np.load(folder/'spectra.npz',allow_pickle=False) as spectra:
        for role in ['K','Q','V']:
            sp=splits[b,role]
            data=memoryview(raw)[sp['lo']-m['lo']:sp['hi']-m['lo']]
            assert hashlib.sha256(data).hexdigest()==sp['sha256']
            spec={k:sp[k] for k in ['block','shard','M','N','name','key','role','expert','lo','hi','kind']}
            spec.update(dtype=m['dtype'],shape=[sp['M'],sp['N']])
            if role in ['K','Q']:
                x=np.sort(spectra[role].astype(float))
                v=decode(data,m['dtype'])
                trace=float(v@v)
                assert math.isclose(x.sum(),trace,rel_tol=1.e-9)
                del v
                yield spec,sp['sha256'],x,trace,0,'archived_WW_SVD'
            else:
                yield spec,sp['sha256'],*simple(data,spec),'gram'

def run(tasks,tag,dest):
    import weightwatcher
    assert weightwatcher.__version__=='0.9.3' and ck.WW_SHA==os.environ['WW_SHA']
    ww=weightwatcher.WeightWatcher()
    splits={(r['block'],r['role']):r for r in splitrows()}
    dest.mkdir(exist_ok=True,parents=True)
    journal=dest/(tag+'.jsonl')
    esds=dest/(tag+'.bin')
    completed=set()
    failures=[]
    with journal.open('w') as records, esds.open('wb') as buf:
        for i,m in enumerate(tasks):
            for retry in range(2):
                start=time.monotonic()
                try:
                    for a,digest,x,t,clip,method in compute(m,splits):
                        if a['name'] in completed: continue
                        rec={k:a[k] for k in ['name','role','kind','dtype','lo','hi','shard','block']}
                        rec.update(sha256=digest,method=method,revision=ck.REV,ww_sha=ck.WW_SHA)
                        if method=='vector':
                            rec.update(length=len(x),mean=x.mean(),std=x.std(),minimum=x.min(),
                                       maximum=x.max(),zeros=int((x==0).sum()),L2=np.linalg.norm(x))
                        else:
                            rec.update(M=a['M'],N=a['N'],expert=a['expert'],key=a['key'],
                                trace_checked=t,gram_clipped=clip,**metrics(ww,x,a))
                            payload=np.asarray(x,dtype='<f8').tobytes()
                            rec.update(spectrum_offset=buf.tell(),spectrum_file=esds.name,
                                       spectrum_sha256=hashlib.sha256(payload).hexdigest())
                            buf.write(payload)
                            buf.flush()
                        rec['elapsed_seconds']=round(time.monotonic()-start,3)
                        records.write(json.dumps(rec,allow_nan=False,separators=(',',':'))+'\n')
                        records.flush()
                        completed.add(a['name'])
                        if i%8==0 or tag=='pilot':
                            print(tag,i,a['name'],rec.get('mle_alpha'),rec.get('slope_alpha'),rec['elapsed_seconds'],flush=True)
                    break
                except Exception:
                    traceback.print_exc()
                    if retry: failures.append(m['name'])
                    else: time.sleep(5)
    assert not failures, failures
    expected=len(tasks)+3*sum(m['role']=='QKV' for m in tasks)
    assert len(completed)==expected
    print(tag,'verified',len(completed),flush=True)

if __name__=='__main__':
    g,worker,nworkers=map(int,sys.argv[1:4])
    items=[m for m in planned()+vectors() if group(m)==g]
    assert 0<=g<144 and 0<=worker<nworkers and items
    run(items[worker::nworkers],f'g{g:03d}-w{worker}',Path('out'))
