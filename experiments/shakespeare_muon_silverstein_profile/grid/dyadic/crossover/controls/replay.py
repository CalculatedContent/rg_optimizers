"""Regenerate the independent Gaussian and rank-suppressed control pair for each shape and seed.
Run after audit.py --archive ... to populate the compact case metadata.
"""
from pathlib import Path
import hashlib, csv, lzma
import numpy as np
D=Path(__file__).resolve().parent

def source():
    return {r['case']:r for r in csv.DictReader((D.parent/'cases.csv').open()) if r['group'].endswith('-null')}

def digest(x):
    return hashlib.sha256(np.asarray(x,dtype='<f8').tobytes()).hexdigest()

def regenerate():
    meta=source()
    sizes=sorted({(int(r['m']),int(r['n'])) for r in meta.values()})
    assert len(sizes)==10
    stream=[]; rows=[]
    for i,(m,n) in enumerate(sizes):
        print('shape',m,n,flush=True)
        for seed in range(8):
            rng=np.random.default_rng(np.random.SeedSequence([813,m,n,seed]))
            w=rng.normal(size=(m,n))/np.sqrt(n)
            u,s,vt=np.linalg.svd(w,full_matrices=False)
            r=max(1,3*m//4)
            for g,a in [('Gaussian-null',w),('Rank-suppressed-null',(u[:,:r]*s[:r])@vt[:r])]:
                label=f'null-{i}-{seed}-{g}';rec=meta[label]
                _,sv,_=np.linalg.svd(a,full_matrices=False)
                x=np.asarray(sv[::-1]**2,dtype='<f8')
                assert int(rec['m'])==len(x) and int(rec['n'])==n
                resolved=int((x>x[-1]*1e-12).sum())
                assert resolved==int(rec['resolved'])==(m if g=='Gaussian-null' else r)
                assert (x>=0).all() and np.all(np.isfinite(x))
                assert np.isclose(np.exp(-np.sum((x[x>0]/x.sum())*np.log(x[x>0]/x.sum()))),
                                  float(rec['energy_effective_rank']),rtol=1e-10)
                assert np.isclose(x.sum()/x[-1],float(rec['stable_rank']),rtol=1e-10)
                rows.append(dict(label=label,group=g,m=m,n=n,seed=seed,resolved=resolved,digest=digest(x),
                                 archived_digest=rec['digest'],bitwise=int(digest(x)==rec['digest'])))
                stream.append(x)
    assert len(rows)==len(meta)==160 and len({r['digest'] for r in rows})==160
    with (D/'controls.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    raw=np.concatenate(stream).astype('<f8').tobytes()
    compressed=lzma.compress(raw)
    for i in range(0,len(compressed),420000):
        (D/f'controls.xz.{i//420000:03d}').write_bytes(compressed[i:i+420000])
    print('Exact matches',sum(r['bitwise'] for r in rows),'of',len(rows))

def load():
    data=lzma.decompress(b''.join(p.read_bytes() for p in sorted(D.glob('controls.xz.*'))))
    values=np.frombuffer(data,dtype='<f8');j=0;out={}
    for row in csv.DictReader((D/'controls.csv').open()):
        key=row['label'];m=int(row['m'])
        x=values[j:j+m];j+=m
        if digest(x)!=row['digest'] or key in out:raise ValueError(key)
        out[key]=x
    if len(out)!=160 or j!=len(values):raise ValueError('Invalid control archive')
    return out

if __name__=='__main__':
    regenerate();load()
