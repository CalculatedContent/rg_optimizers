"""Inventory-locked integration tests for every ERGO matrix supported by WW and all 2-D scales."""
from pathlib import Path
import csv, hashlib, json, math, sys, os, tempfile, zipfile, time, gc, random
from functools import lru_cache
from collections import Counter
ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent if (ROOT.parent/'scan.py').exists() else ROOT.parent/'traps'
sys.path.insert(0,str(BASE))
REV='173c7520f36aca27fd694aeb5835c42b1a182827'
REPO='Amazon-FMR/Ergo-bf16'
WW_SHA='8a82ea0e8c9e46c3f347499b74e16080ef19e474'
def read(*args):
    import scan
    assert (scan.REV,scan.REPO,scan.WW_SHA)==(REV,REPO,WW_SHA)
    return scan.read(*args)
ARC=BASE/'expert_audit/expert_audit.zip'
if not ARC.exists(): ARC=ROOT.parent/'native/expert_audit.zip'
with zipfile.ZipFile(ARC) as f:
    INV=json.loads(f.read('init/inventory/inventory.json'))
EXPECTED=json.loads((BASE/'expected.json').read_text())
ROLES={'tok_embeddings.weight':'emb','output.weight':'head','attention.wqkv.weight':'QKV',
       'attention.wo.weight':'O','feed_forward.down.weight':'dd','feed_forward.up.weight':'du',
       'feed_forward.down_proj':'ed','feed_forward.up_proj':'eu','feed_forward.shared_down_proj':'sd',
       'feed_forward.shared_up_proj':'su','feed_forward.gate_kernel':'gate','feed_forward.expert_output_norm.scale':'norm'}
def plan():
    items=[]
    assert len(INV)==65
    for s,h in enumerate(INV,1):
        assert h['revision']==REV and h['repo']==REPO and h['shard']==f'model-{s:05d}-of-00065.safetensors'
        b=s-2
        pre=f'layers.{b}.' if s>1 else ''
        if s>1: assert EXPECTED[str(b)]['header_sha256']==h['header_sha256']
        for key,t in sorted(h['tensors'].items()):
            assert key.startswith(pre)
            if len(t['shape'])==1:continue
            role=ROLES[key.removeprefix(pre)]
            dims=t['shape']
            a,z=t['data_offsets']
            assert z-a==math.prod(dims)*{'F32':4,'BF16':2}[t['dtype']]
            n=dims[0] if len(dims)==3 else 1
            assert n==(256 if role in ('ed','eu') else 1)
            size=(z-a)//n
            for i in range(n):
                e=i if n>1 else None
                name=key.removesuffix('.weight')+(f'.expert_{i:03d}' if e is not None else '')
                low=h['header_bytes']+a+i*size
                seed=24680000+len(items)
                m,N=sorted(dims[-2:])
                if role in ('ed','eu'):
                    chunk=i//128+2*(role=='eu')
                elif b>=1:
                    chunk={'QKV':0,'gate':0,'norm':1,'O':1,'sd':2,'su':3}[role]
                else:chunk=0
                items.append(dict(name=name,key=key,role=role,expert=e,shard=s,block=b if b>=0 else None,chunk=chunk,
                                  lo=low,hi=low+size,dtype=t['dtype'],shape=dims[-2:],M=m,N=N,seed=seed))
    assert len(items)==32640==len({r['name'] for r in items})==len({r['seed'] for r in items})
    assert sum(r['expert'] is not None for r in items)==32256
    assert sum(r['role']=='norm' for r in items)==63
    assert all(sum(r['block']==b for r in items)==518 for b in range(1,64))
    return items
def validate(w,m):
    k=int(w['num_traps'])
    assert k==float(w['num_traps'])==float(w['rand_num_spikes']) and k>=0
    assert (int(w['M']),int(w['N']))==(m['M'],m['N'])
    edge,scale,hi=[float(w[x]) for x in ('rand_bulk_max','rand_W_scale','max_rand_eval')]
    assert all(math.isfinite(x) and x>0 for x in (edge,scale,hi))
    threshold=edge+(m['M']/m['N'])**0.25*(edge/m['M'])**(1/3)/scale**(4/3)
    assert (hi>threshold)==(k>0)
    return threshold
@lru_cache(None)
def verify_header(s):
    h=INV[s-1]
    prefix=read(h['shard'],0,h['header_bytes'])
    assert int.from_bytes(prefix[:8],'little')==h['header_bytes']-8
    assert hashlib.sha256(prefix[8:]).hexdigest()==h['header_sha256']
    return h['shard']
def fetch(m):
    # Bound each request. The HTTP client validates the exact requested interval.
    shard=verify_header(m['shard'])
    lo,hi=m['lo'],m['hi']
    cap=2**27
    data=bytearray()
    for a in range(lo,hi,cap):
        data.extend(read(shard,a,min(hi,a+cap)))
    assert len(data)==hi-lo
    return data
def measure(m):
    import torch, numpy as np, weightwatcher as ww
    from safetensors import safe_open
    from safetensors.torch import save_file
    assert ww.__version__=='0.9.3' and WW_SHA==os.environ['WW_SHA']
    torch.set_num_threads(int(os.getenv('OMP_NUM_THREADS','2')))
    torch.set_grad_enabled(False)
    start=time.monotonic()
    data=fetch(m)
    sha=hashlib.sha256(data).hexdigest()
    if m['role']=='QKV': assert sha==EXPECTED[str(m['block'])]['qkv_sha256']
    if m['role']=='ed' and m['block']==1 and m['expert']==96:
        assert sha=='db2bc348c8bfe0ebe737f1dea3dd888ee9ea805e01e8c4455ce2441d52a45eac'
    dt={'F32':torch.float32,'BF16':torch.bfloat16}[m['dtype']]
    t=torch.frombuffer(data,dtype=dt).reshape(m['shape'])
    key=m['key']
    local=m['name']
    if m['role']=='norm':
        # A scale table is a 2-D tensor, but not a linear map. Report it separately.
        key+='.weight'
    if m['expert'] is not None:
        t=t.unsqueeze(0)
        local=key+'.expert_000'
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)/'model.safetensors'
        save_file({key:t},str(p))
        del t,data
        trace=0.
        with safe_open(str(p),framework='pt',device='cpu') as f:
            v=f.get_tensor(key)
            assert hashlib.sha256(v.view(torch.uint8).numpy()).hexdigest()==sha
            for tile in v.view(-1).split(2**21):
                trace+=float(tile.double().square().sum())
            del tile,v
        assert 0<trace<math.inf
        w=ww.WeightWatcher(model=tmp)
        options={'include_moe_experts':True} if not key.endswith('.weight') else {}
        desc=w.describe(**options)
        assert len(desc)==1 and desc.name.iloc[0]==local
        idx=int(desc.layer_id.iloc[0])
        np.random.seed(m['seed'])
        torch.manual_seed(m['seed'])
        df=w.analyze(layers=[idx],traps=True,plot=False,**options)
        assert len(df)==1
        row=json.loads(df.to_json(orient='records',double_precision=15))[0]
        for k in ['rand_distance','max_rand_eval','rand_bulk_max','rand_W_scale','lambda_max','norm','alpha']:
            val=float(df[k].iloc[0])
            row[k]=val if math.isfinite(val) else None
        assert row['name']==local and row['layer_id']==idx
        assert math.isclose(row['norm'],trace,rel_tol=1e-5)
        assert 0<=row['rand_distance']<=math.sqrt(math.log(2))
        threshold=validate(row,m)
        return {**m,'api':'WeightWatcher.analyze','sha256':sha,'trace_checked':trace,
                'num_traps':int(row['num_traps']),'rand_num_spikes':int(row['rand_num_spikes']),
                'max_rand_eval':row['max_rand_eval'],'rand_bulk_max':row['rand_bulk_max'],'rand_W_scale':row['rand_W_scale'],
                'rand_distance':row['rand_distance'],'trap_threshold':threshold,'ww_raw':row,'ww_sha':WW_SHA,
                'revision':REV,'seconds':round(time.monotonic()-start,3)}
def emit(part,tasks):
    dst=Path('out');dst.mkdir(exist_ok=True)
    log=dst/(part+'.jsonl')
    previous={json.loads(line)['name'] for line in log.read_text().splitlines()} if log.exists() else set()
    failures=[]
    for m in tasks:
        if m['name'] in previous: continue
        for attempt in range(2):
            try:
                value=measure(m)
                print(m['name'],'seed',m['seed'],'traps',value['num_traps'],'seconds',value['seconds'],flush=True)
                with log.open('a') as out:
                    out.write(json.dumps(value,allow_nan=False,separators=(',',':'))+'\n')
                break
            except Exception as exc:
                import traceback
                traceback.print_exc()
                if attempt==1:failures.append(m['name'])
                else:time.sleep(8)
            finally:gc.collect()
    if failures:
        (dst/(part+'.failed')).write_text('\n'.join(failures))
        raise RuntimeError(failures)
def main():
    items=plan()
    if sys.argv[1]=='plan':
        print(len(items),Counter(m['role'] for m in items))
        return
    if sys.argv[1]=='smoke':
        selected=[m for m in items if m['block']==1 and (m['role'] in ('norm','gate') or m['role']=='ed' and m['expert']==96)]
        assert len(selected)==3
        next(m for m in selected if m['role']=='ed')['seed']=20261317
        emit('test',selected)
        rows=[json.loads(v) for v in Path('out/test.jsonl').read_text().splitlines()]
        assert len(rows)==3 and next(r for r in rows if r['role']=='ed')['num_traps']>0
        return
    b,c,worker=map(int,sys.argv[1:4])
    assert 0<=b<=63 and 0<=c<4
    chunk=[m for m in items if m['block']==b and m['chunk']==c]
    if worker==-1:
        sub=[m for m in chunk if m['expert'] is None]
        sub.sort(key=lambda m:m['N']*m['M'])
        assert len(sub)>0
    else:
        assert worker in (0,1)
        sub=[m for m in chunk if m['expert'] is not None and m['expert']%2==worker]
        assert len(sub)==64
    emit(f'b{b:02d}-c{c}-w{worker}',sub)
if __name__=='__main__':main()
