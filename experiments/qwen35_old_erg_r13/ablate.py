"""Full, paired 16,384-target evaluation for one balanced group of 12 matrices."""
import sys,math
import numpy as np
import torch
from pathlib import Path
from base import (rows,work,conf,folder,view,apply_into,log,clean)
import base
import project
import forward35 as fw

def group(shard):
    if shard==19:return [-1,-2]
    assert 0<=shard<19
    # Pair front and back of the stack to balance the cost of the remaining suffix.
    a=list(range(6*shard,6*shard+6))
    return a+[227-j for j in a[::-1]]

def weight(layer,j):
    name=rows[j]['matrix']
    key=name.split('.weight')[0]+'.weight'
    return view(layer.get_parameter(key),name)

def project_in_place(layer,j,i):
    name=rows[j]['matrix']
    w=weight(layer,j)
    assert int(rows[j]['block'])==i
    assert (w.numel()//w.shape[-1],w.shape[-1])==(int(rows[j]['rows']),int(rows[j]['cols']))
    rec,_=project.one(i,name,w)
    assert int(rows[j]['k'])==rec['k']==rec['detX_num']
    assert abs(float(rows[j]['energy_fraction'])-rec['energy_fraction'])<1.e-8
    return rec

@torch.inference_mode()
def run(shard,smoke=False):
    assert sorted(j for z in range(19) for j in group(z))==list(range(228))
    idx=group(shard)
    if smoke:idx=[6,222]
    base.rotary=fw.Qwen3_5TextRotaryEmbedding(conf,device='cpu')
    _,ids,starts,orig=fw.make_inputs(folder,Path('test.parquet'))
    if smoke:ids=ids[:1];orig=orig[:1];starts=starts[:1]
    log('start',shard,idx,len(ids),torch.get_num_threads())
    nctx=4
    controls=shard==19 and not smoke
    live={-1:orig}
    if controls:live[-2]=orig.clone()
    del orig
    last=24 if controls else max(int(rows[j]['block']) for j in idx)
    for i in range(24):
        block=fw.load_layer(folder,conf,i)
        new=[j for j,r in enumerate(rows) if int(r['block'])==i and (controls or j in idx)]
        extra={}
        if controls:
            apply_into(block,live[-1],live[-1],nctx)
            for j in new:project_in_place(block,j,i)
            apply_into(block,live[-2],live[-2],nctx)
        else:
            for j in new:
                w=weight(block,j)
                old=w.clone()
                try:
                    project_in_place(block,j,i)
                    assert not torch.equal(w,old)
                    extra[j]=torch.empty_like(live[-1])
                    apply_into(block,live[-1],extra[j],nctx)
                finally:
                    w.copy_(old)
                assert torch.equal(w,old)
                del w,old
            if new:
                with fw._open(folder) as f:
                    for key,val in block.named_parameters():
                        assert torch.equal(val,f.get_tensor(f'model.language_model.layers.{i}.'+key).float()),key
            if i==last:del live[-1]
            for x in live.values():apply_into(block,x,x,nctx)
            live.update(extra)
        del block,extra
        clean()
        log('finished block',i,'live',sorted(live))
    assert set(live)==set(idx)
    preds=[];losses=[]
    # Score four variants at a time to bound both activation and output storage.
    for p in range(0,len(idx),4):
        subset=idx[p:p+4]
        states=torch.cat([live.pop(j) for j in subset])
        pred,nll=fw.finish(folder,conf,states,ids.repeat((len(subset),1)))
        del states
        preds.append(pred.reshape(len(subset),len(ids),256))
        losses.append(nll.reshape(len(subset),len(ids),256))
        clean()
        for j,pr,ls in zip(subset,preds[-1],losses[-1]):
            log('score',j,int((pr==ids[:,1:].numpy()).sum()),ls.mean(dtype=float),math.exp(ls.mean(dtype=float)))
    Path('parts').mkdir(exist_ok=True)
    out=Path('parts',f'part_{shard:02d}.npz')
    np.savez_compressed(out,arm=idx,windows=np.arange(len(ids)),truth=ids[:,1:].numpy(),starts=starts,
                        nll=np.concatenate(losses),pred=np.concatenate(preds).astype(np.int32))
    log('saved',out)
if __name__=='__main__':run(int(sys.argv[1]),'--smoke' in sys.argv)
