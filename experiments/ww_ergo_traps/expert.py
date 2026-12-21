"""Check the requested full BF16 expert matrix via the public packed MoE reader.

A one-expert packed tensor avoids mapping an entire 35 GB shard on a small
CPU runner. Packed ID 0 in the temporary file is local. The original expert
index, name, tensor offsets, hash and the native WeightWatcher name are all
stored. Confirm the loaded bytes and trace before accepting a result.
"""
from safetensors.torch import save_file
from audit import *
import torch, numpy as np, weightwatcher as ww
from safetensors import safe_open

def main(i,kind,expert,rep):
    assert kind in ('down','up') and 0<=expert<256 and 1<=i<=63
    assert ww.__version__=='0.9.3' and WW_SHA==os.environ['WW_SHA']
    torch.set_num_threads(int(os.getenv('TORCH_THREADS','1')))
    h=header(i+2)
    shard=h['shard']
    n=h['header_bytes']
    key=f'layers.{i}.feed_forward.{kind}_proj'
    name=f'{key}.expert_{expert:03d}'
    t=h['tensors'][key]
    shape=t['shape']
    assert shape==([256,4096,8192] if kind=='down' else [256,8192,4096]) and t['dtype']=='BF16'
    start,stop=t['data_offsets']
    unit=2*4096*8192
    assert stop-start==256*unit
    a=n+start+unit*expert
    b=a+unit
    size=max(x['data_offsets'][1] for x in h['tensors'].values())+n
    dest=OUT/f'{kind}_{i:02d}_{expert:03d}_{rep}'
    dest.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/shard
        raw=read(shard,a,b)
        digest=hashlib.sha256(raw).hexdigest()
        assert read(shard,a+unit//2,a+unit//2+512)==raw[unit//2:unit//2+512]
        tensor=torch.frombuffer(bytearray(raw),dtype=torch.bfloat16).reshape(1,*shape[1:])
        save_file({key:tensor},str(path))
        del raw,tensor
        ranges=[(a,b)]
        local=key+'.expert_000'
        with safe_open(str(path),framework='pt',device='cpu') as handle:
            tt=handle.get_slice(key)[0]
            assert hashlib.sha256(tt.view(torch.uint8).numpy()).hexdigest()==digest
            trace=float(torch.sum(tt.double().square()))
            w=tt.float().numpy()
            stats=dict(mean=float(w.mean(dtype=np.float64)),std=float(w.std(dtype=np.float64)),max_abs=float(abs(w).max()),nonfinite=int((~np.isfinite(w)).sum()),zeros=int((w==0).sum()))
            assert stats['nonfinite']==0
            del w,tt
        watcher=ww.WeightWatcher(model=tmp)
        desc=watcher.describe(include_moe_experts=True)
        desc.to_csv(dest/'describe.csv',index=False)
        row=desc.loc[desc.name==local]
        assert len(row)==1
        idx=int(row.layer_id.item())
        seed=20261221+10000*rep+1000*(kind=='up')+expert
        np.random.seed(seed)
        torch.manual_seed(seed)
        kwargs=dict(layers=[idx],randomize=True,ERG=True,svd_method='fast',include_moe_experts=True,plot=False)
        info=dict(repo=REPO,revision=REV,ww_sha=WW_SHA,ww=ww.__version__,shard=shard,block=i,role=kind,expert=expert,
                  key=key,analyzed=name,local_name=local,seed=seed,rep=rep,lo=a,hi=b,sha256=digest,ranges=ranges,trace=trace,stats=stats,
                  header_sha256=h['header_sha256'],kwargs=kwargs)
        (dest/'meta.json').write_text(json.dumps(info,indent=2))
        print('analyzing',idx,name,seed,digest,stats,flush=True)
        before=time.monotonic()
        df=watcher.analyze(**kwargs)
        df.to_csv(dest/'native.csv',index=False)
        assert len(df)==1
        r=df.iloc[0]
        assert r['name']==local and r.layer_id==idx and (r.M,r.N)==(4096,8192)
        assert np.isclose(r.norm,trace,rtol=1e-6) and r.num_traps==r.rand_num_spikes
        print('measured',r['name'],r.layer_id,r.alpha,r.num_traps,r.rand_distance,r.rand_bulk_max,r.max_rand_eval,'seconds',time.monotonic()-before,flush=True)

if __name__=='__main__':main(int(sys.argv[1]),sys.argv[2],int(sys.argv[3]),int(sys.argv[4]))
