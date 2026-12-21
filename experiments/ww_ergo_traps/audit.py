"""Check intact native Ergo matrices, and keep V audits separate from native tensor names."""
from pathlib import Path
import os, json, hashlib, struct, sys, time, math, re, tempfile
from scan import read, REPO, REV, WW_SHA
OUT=Path('out')
EXPECTED=json.loads((Path(__file__).parent/'expected.json').read_text())
def header(s):
    shard=f'model-{s:05d}-of-00065.safetensors'
    n=struct.unpack('<Q',read(shard,0,8))[0]
    assert n>0 and n<=2**24
    raw=read(shard,8,8+n)
    digest=hashlib.sha256(raw).hexdigest()
    if s>1:
        assert EXPECTED[str(s-2)]['header_sha256']==digest
    h=json.loads(raw)
    h.pop('__metadata__',None)
    return dict(repo=REPO,revision=REV,shard=shard,header_bytes=8+n,header_sha256=digest,tensors=h)
def inventory():
    from concurrent.futures import ThreadPoolExecutor
    OUT.mkdir(exist_ok=True)
    idx=json.loads(read('model.safetensors.index.json'))['weight_map']
    with ThreadPoolExecutor(5) as pool:
        allhdr=list(pool.map(header,range(1,66)))
    keys={k:h['shard'] for h in allhdr for k in h['tensors']}
    assert len(keys)==sum(len(h['tensors']) for h in allhdr) and keys==idx
    (OUT/'inventory.json').write_text(json.dumps(allhdr,indent=1))
    for h in allhdr[:3]:print(h['shard'],[(k,t['shape'],t['dtype']) for k,t in h['tensors'].items()],flush=True)
def run(i,role,rep):
    import torch, numpy as np, weightwatcher as ww
    from safetensors.torch import save_file
    from safetensors import safe_open
    torch.set_num_threads(int(os.getenv('TORCH_THREADS','1')))
    assert ww.__version__=='0.9.3' and os.environ['WW_SHA']==WW_SHA
    pre=f'layers.{i}.'
    suffix={'gate':'feed_forward.gate_kernel','wo':'attention.wo.weight','qkv':'attention.wqkv.weight','V':'attention.wqkv.weight','K':'attention.wqkv.weight','Q':'attention.wqkv.weight','shared_down':'feed_forward.shared_down_proj','shared_up':'feed_forward.shared_up_proj','down':'feed_forward.down.weight','up':'feed_forward.up.weight'}
    key=pre+suffix[role]
    h=header(i+2)
    t=h['tensors'][key]
    a,b=t['data_offsets']
    shape=t['shape']
    dtype={'F32':torch.float32,'BF16':torch.bfloat16,'F16':torch.float16}[t['dtype']]
    assert len(shape)==2 and b-a==math.prod(shape)*dtype.itemsize
    assert b-a<=1100*1024**2
    a+=h['header_bytes']
    b+=h['header_bytes']
    name=key
    if role in ('V','K','Q'):
        assert shape==[10240,8192] and t['dtype']=='BF16'
        x0,x1={'Q':(0,8192),'K':(8192,9216),'V':(9216,10240)}[role]
        b=a+x1*8192*2
        a+=x0*8192*2
        shape=[x1-x0,8192]
        name=pre+'attention.'+role.lower()+'_proj.weight'
    raw=read(h['shard'],a,b)
    digest=hashlib.sha256(raw).hexdigest()
    if role in ('qkv','Q','K'): assert digest==EXPECTED[str(i)][role.lower()+'_sha256']
    tensor=torch.frombuffer(bytearray(raw),dtype=dtype).reshape(*shape)
    del raw
    dest=OUT/f'{role}_{i:02d}_{rep}'
    dest.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'model.safetensors'
        save_file({name:tensor},str(path))
        del tensor
        with safe_open(str(path),framework='pt',device='cpu') as f:
            assert f.keys()==[name]
            assert hashlib.sha256(f.get_tensor(name).view(torch.uint8).numpy()).hexdigest()==digest
        watcher=ww.WeightWatcher(model=tmp)
        extra={'include_moe_experts':True} if not key.endswith('.weight') else {}
        if max(shape)>50000:extra['max_N']=max(shape)
        desc=watcher.describe(**extra)
        desc.to_csv(dest/'describe.csv',index=False)
        print('describe',role,i,desc.to_string(index=False),flush=True)
        assert len(desc)==1
        nr=int(desc.iloc[0].layer_id)
        seed=20261221+10000*rep+100*list(suffix).index(role)+i
        np.random.seed(seed)
        torch.manual_seed(seed)
        info=dict(repo=REPO,revision=REV,shard=h['shard'],header_sha256=h['header_sha256'],key=key,
              analyzed=name,shape=shape,dtype=t['dtype'],lo=a,hi=b,sha256=digest,block=i,role=role,
              ww=ww.__version__,ww_sha=WW_SHA,seed=seed,rep=rep,kwargs=dict(layers=[nr],traps=True,plot=False,**extra))
        (dest/'meta.json').write_text(json.dumps(info,indent=2))
        start=time.monotonic()
        df=watcher.analyze(**info['kwargs'])
        df.to_csv(dest/'native.csv',index=False)
        assert len(df)==1 and df.iloc[0]['name']==name.removesuffix('.weight')
        r=df.iloc[0]
        assert (r.M,r.N)==tuple(sorted(shape)) and r.num_traps==r.rand_num_spikes
        print('result',role,i,seed,r['name'],r.M,r.N,r.num_traps,r.rand_distance,r.max_rand_eval,r.rand_bulk_max,'seconds',time.monotonic()-start,flush=True)
if __name__=='__main__':
    if sys.argv[1]=='inventory':inventory()
    else:run(int(sys.argv[2]),sys.argv[1],int(sys.argv[3]) if len(sys.argv)>3 else 0)
