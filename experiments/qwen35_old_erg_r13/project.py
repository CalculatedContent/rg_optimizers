"""WeightWatcher old ERG and exact rank-k projection on Qwen3.5 logical matrices."""
from pathlib import Path
import json, os, sys, time, gc, ctypes, hashlib
import numpy as np
import torch
import weightwatcher as ww
from weightwatcher.WW_sharp_mp import frobenius_erg
from weightwatcher.RMT_Util import detX_constraint
from safetensors import safe_open
from safetensors.torch import save_file
store=Path(os.environ.get('SCRATCH','.'))/'projected'
out=Path('records')
out.mkdir(exist_ok=True)
store.mkdir(parents=True,exist_ok=True)
start=time.monotonic()
def log(*args): print(round(time.monotonic()-start,2),*args,flush=True)

def parts(key,w):
    if key=='linear_attn.in_proj_qkv.weight':
        assert tuple(w.shape)==(6144,2048)
        for tag,v in zip('QKV',w.split(2048,dim=0)):
            yield key+'.'+tag,v
    elif key=='self_attn.q_proj.weight':
        assert tuple(w.shape)==(4096,2048)
        z=w.view(8,2,256,2048)
        for i,tag in enumerate(['Q','gate']):
            yield key+'.'+tag,z[:,i]
    else:
        yield key,w

def packcheck(a,u,k):
    """Represent the thin-axis range as a graph with a pivot permutation.
    Verify the packed FP32 round trip separately from the exact SVD score."""
    m,n=a.shape
    assert m<=n
    if k==m:
        return 4*m*n,0.
    # Use either the span or its orthogonal complement, whichever is smaller.
    span=k<=m-k
    sub=u[:,-k:] if span else u[:,:m-k]
    p=sub.shape[1]
    lu,piv=torch.linalg.lu_factor(sub)
    idx=np.arange(m)
    for i,j in enumerate(piv.tolist()):
        idx[i],idx[j-1]=idx[j-1],idx[i]
    coeff=torch.linalg.solve_triangular(lu[:p],lu[p:],upper=False,left=False,unitriangular=True)
    if not span:
        idx=np.r_[idx[p:],idx[:p]]
        coeff=-coeff.T
    perm=idx.astype('uint8' if m<=256 else 'uint16')
    rows=a[idx[:k]].float()
    c=coeff.float()
    payload=4*(rows.numel()+c.numel())+perm.nbytes
    assert payload==4*k*(n+m-k)+perm.nbytes
    # Reconstruct the dependent rows in FP64 using the actual stored FP32 values.
    # Compare all rows with the FP32 SVD in pivot order.
    z=c.double()@rows.double()
    err=float(torch.linalg.vector_norm(z.float()-a[idx[k:]]) / torch.linalg.vector_norm(a))
    assert err<1.e-5,err
    return payload,err

@torch.no_grad()
def one(i,name,view):
    w=view.reshape(-1,view.shape[-1])
    r,c=w.shape
    y=(w if r<=c else w.T).double()
    m,n=y.shape
    d,u=torch.linalg.eigh(y@y.T)
    assert d[0]>=-1.e-12*d[-1]
    lam=d.clamp_min(0).flip(0).numpy()
    # The retained parameter offsets only the unused gap. Use M for the reference.
    k=int(frobenius_erg(lam,len(lam))['num_ERG_spikes_old'])
    # This is the legacy detX routine invoked by analyze(ERG=True, pl_package='ww').
    # Extended precision prevents overflow of the intermediate products.
    alt=int(detX_constraint(lam[::-1].astype(np.longdouble),rescale=True)[0])
    assert k==alt and 0<k<=m,(i,name,k,alt)
    with np.errstate(divide='ignore'):
        trace=np.cumsum(np.log(lam/lam.mean()))
    assert np.all(trace[:k-1]>=0) and (k==m or trace[k-1]<0)
    v=u[:,-k:]
    if k==m:
        a=y.float()
    elif k>m//2:
        rest=u[:,:m-k]
        a=y.addmm(rest,rest.T@y,alpha=-1).float()
    else:
        a=(v@(v.T@y)).float()
    del y
    e=lam[:k].sum()
    err=abs(float(torch.linalg.vector_norm(a,dtype=torch.double))**2/e-1)
    assert err<1e-6,(name,err)
    size,roundtrip=packcheck(a,u,k)
    view.copy_((a if r<=c else a.T).reshape(view.shape))
    assert torch.equal(view.reshape(r,c),a if r<=c else a.T)
    result=dict(block=i,matrix=name,rows=r,cols=c,M=m,k=k,detX_num=alt,rank_fraction=k/m,
          energy=float(e),original_energy=float(lam.sum()),energy_fraction=float(e/lam.sum()),
          energy_relative_error=err,logdet_previous=float(trace[k-2]) if k>1 else 0.,
          logdet_k=float(trace[k-1]),packed_bytes=size,roundtrip_error=roundtrip,
          dense_bytes=4*r*c,svd_bytes=4*k*(r+c))
    log(i,name,k,'/',m,'energy',round(e/lam.sum(),5),'pack_err',f'{roundtrip:.2g}')
    return result,lam

@torch.no_grad()
def prepare(i):
    path=store/f'{i:02d}.safetensors'
    info=out/f'{i:02d}.json'
    if path.exists() and info.exists():
        return
    prefix=f'model.language_model.layers.{i}.'
    filename=next(Path(os.environ['QDIR']).glob('*.safetensors'))
    records=[];spec={};arrays={}
    with safe_open(str(filename),framework='pt') as h:
        keys=[k for k in h.keys() if k.startswith(prefix) and len(h.get_slice(k).get_shape())==2]
        for key in keys:
            short=key[len(prefix):]
            w=h.get_tensor(key).float().contiguous()
            arrays[short]=w
            for name,view in parts(short,w):
                row,spectrum=one(i,name,view)
                records.append(row)
                spec[name]=spectrum
            del w
    assert (len(keys),len(records))==((7,8) if i%4==3 else (8,10))
    assert sum(r['rows']*r['cols'] for r in records)==sum(x.numel() for x in arrays.values())
    np.savez(out/f'{i:02d}.npz',**spec)
    info.write_text(json.dumps(records,indent=2)+'\n')
    save_file(arrays,path.with_suffix('.tmp'))
    path.with_suffix('.tmp').replace(path)
    log('saved',i)
def compress(layer,idx):
    if os.getenv('AWAIT_PROJECTIONS')=='1':
        while not (store/f'{idx:02d}.safetensors').exists():
            if any('Traceback' in path.read_text() for path in Path('.').glob('project*.log')):
                raise RuntimeError('Projection job stopped')
            time.sleep(2)
    else:
        prepare(idx)
    with safe_open(str(store/f'{idx:02d}.safetensors'),framework='pt') as f:
        state={k:v for k,v in layer.named_parameters() if v.ndim==2}
        assert set(f.keys())==set(state)
        for key,v in state.items():
            v.copy_(f.get_tensor(key))
if __name__=='__main__':
    log('WeightWatcher',ww.__version__, 'threads',torch.get_num_threads())
    for idx in range(int(sys.argv[1]),int(sys.argv[2])):
        prepare(idx)
        gc.collect()
        ctypes.CDLL(None).malloc_trim(0)
