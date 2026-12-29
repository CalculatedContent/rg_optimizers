"""Apply the same controls to original torchvision ImageNet-V1 VGG classifier weights."""
from pathlib import Path
import argparse,csv,hashlib,subprocess,tempfile,sys,math
import numpy as np
from core import SEEDS,shuffle,mp,distance
from randomize import D
from plan import lookup

# torchvision v0.22.0 torchvision/models/vgg.py, non-BN IMAGENET1K_V1.
MODELS={'vgg11':'8a719046','vgg13':'19584684','vgg16':'397923af','vgg19':'dcbb9e9d'}

def gram_spectra(w):
    # Reuse the row Gram matrix to center the same shuffled realization.
    a=w if w.shape[0]<=w.shape[1] else w.T
    gram=a@a.T
    mu=a.mean();sums=a.sum(axis=1)
    raw=np.linalg.eigvalsh(gram)
    gram-=mu*sums[:,None];gram-=mu*sums[None,:];gram+=a.shape[1]*(mu*mu)
    centered=np.linalg.eigvalsh(gram)
    if any(x[0]<-1.e-12*x[-1] for x in (raw,centered)):raise ValueError('negative Gram eigenvalue')
    return raw.clip(0),centered.clip(0)

def evaluate(label,w,ref):
    m,n=sorted(w.shape)
    x,_=gram_spectra(w)
    err=float(np.linalg.norm(x-ref)/np.linalg.norm(ref))
    if err>1.e-9:raise ValueError((label,err))
    rows=[]
    for seed in SEEDS:
        perm=shuffle(w,np.random.RandomState(seed))
        raw,center=gram_spectra(perm)
        del perm
        r,s,e=mp(raw,m,n)
        c,cs,ce=mp(center,m,n)
        rows.append(dict(label=label,seed=seed,rand_distance=distance(x,raw),raw_traps=r,raw_sigma=s,
             raw_cutoff=e,raw_max=raw[-1],center_traps=c,center_sigma=cs,center_cutoff=ce,center_max=center[-1]))
        print(label,seed,rows[-1],flush=True)
    d=[r['rand_distance'] for r in rows]
    rh=sum(r['raw_traps']>0 for r in rows)
    ch=sum(r['center_traps']>0 for r in rows)
    first=rows[0]
    return dict(label=label,m=m,n=n,rand_distance=d[0],rand_mean=np.mean(d),rand_sd=np.std(d,ddof=1),
            ww_softrank=first['raw_max']/x[-1],ww_maxdist=x[-1]-first['raw_max'],num_traps=first['raw_traps'],
            raw_hits=rh,center_hits=ch,raw_repeat=int(rh>=3),center_repeat=int(ch>=3),
            mean=w.mean(),sd=w.std(),relative_l2=err),rows

def write(rows,p):
    with p.open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)

def fc3_vectors(label,w,ref,path):
    # The vector panel already covers FC1 and FC2. FC3 requires only a small SVD.
    from augment import format_modes
    u,s,vt=np.linalg.svd(w,full_matrices=False)
    if np.linalg.norm(s[::-1]**2-ref)>1.e-9*np.linalg.norm(ref):
        raise ValueError(label)
    a=format_modes(u,s,vt)
    records=[]
    for i,side in enumerate(['u','v']):
        for j in range(len(s)):
            h,ipr,loc,peak=a[i,j]
            records.append(dict(label=label,side=side,mode=j,dimension=w.shape[i],
                     eigenvalue=s[j]**2,entropy=h,ipr=ipr,ww_localization=loc,max_mass=peak))
    write(records,path/(label+'_vectors.csv'))

def main(name):
    import torch
    path=D/'out'
    path.mkdir(exist_ok=True)
    refs=lookup()
    url=f'https://download.pytorch.org/models/{name}-{MODELS[name]}.pth'
    with tempfile.TemporaryDirectory() as temp:
        p=Path(temp)/'vgg.pth'
        subprocess.run(['curl','--proto','=https','--retry','5','--retry-all-errors','--connect-timeout','30','-fsSL','-o',str(p),url],check=True)
        with p.open('rb') as f:sha=hashlib.file_digest(f,'sha256').hexdigest()
        if not sha.startswith(MODELS[name]):raise ValueError((name,sha))
        print(name,url,sha,flush=True)
        state=torch.load(p,map_location='cpu',weights_only=True)
    results=[];replicates=[]
    for fc,k in [(3,6),(2,3),(1,0)]:
        label=f'{name}_fc{fc}'
        w=state.pop(f'classifier.{k}.weight').numpy().astype(np.float64)
        a,b=evaluate(label,w,refs[label])
        if fc==3:fc3_vectors(label,w,refs[label],path)
        results.append(a);replicates.extend(b)
        write(results,path/(name+'.csv'));write(replicates,path/(name+'_perms.csv'))
        del w
    assert len(results)==3 and len(replicates)==15

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('variant',choices=MODELS)
    main(p.parse_args().variant)
