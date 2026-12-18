"""Load verified arrays for both singular-vector sides, descending mode order."""
from pathlib import Path
import csv, hashlib, lzma
import numpy as np

D=Path(__file__).resolve().parent
def _load(pack,manifest):
    """Map each covered label to metric arrays of shape (2,m), U then V.
    Use np.isfinite(a) to screen unavailable values before any scoring.
    """
    parts=sorted((D/'parts').glob(pack+'.xz.*'))
    raw=lzma.decompress(b''.join(p.read_bytes() for p in parts))
    a=np.frombuffer(raw,dtype='u1').reshape(8,-1).T.copy().view('<f8').reshape(-1,4)
    out={};j=0
    with (D/manifest).open() as f:
        for r in csv.DictReader(f):
            k=r['label'];m=int(r['m'])
            v=a[j:j+2*m].reshape(2,m,4)
            if hashlib.sha256(v.tobytes()).hexdigest()!=r['sha256'] or k in out:
                raise ValueError(f'Corrupt or repeated vector record: {k}')
            j+=2*m
            d=np.array([int(r['u_dim']),int(r['v_dim'])])[:,None]
            ipr=v[...,1]
            out[k]=dict(entropy=v[...,0],ipr=ipr,ww_localization=v[...,2],
                        max_mass=v[...,3],pr=1/ipr,pr_normalized=1/(d*ipr),
                        ww_participation=ipr**(-.25),dimension=d[:,0])
    if j!=len(a):raise ValueError('Unused vector data')
    return out

def load():
    """Map covered matrix labels to per-mode arrays, U then V, largest first.
    Each metric has shape (2,m) and dimension has shape (2,).
    """
    out=_load('modes','matches.csv')
    for pack in ('language','sg1344','mlp','jepa1k','jepa22k'):
        if (D/(pack+'.csv')).is_file():
            more=_load(pack,pack+'.csv')
            if out.keys() & more.keys():raise ValueError('Non-disjoint records')
            out.update(more)
    return out

if __name__=='__main__':
    data=load()
    print('Matrices:',len(data),'sides × modes:',sum(t['entropy'].size for t in data.values()))
