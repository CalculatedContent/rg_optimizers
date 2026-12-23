"""R14. Run in FP32 on CPU. Include each unique matrix exactly once."""
import os, sys, hashlib, json, csv, math
from pathlib import Path
import numpy as np
import torch
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM
from weightwatcher.WW_sharp_mp import frobenius_erg

models = {
'gpt2': ('openai-community/gpt2','607a30d783dfa663caf39e06633721c8d4cfcd7e',72),
'smol': ('HuggingFaceTB/SmolLM2-135M-Instruct','12fd25f77366fa6b3b4b768ec3050bf629380bac',210),
'tiny': ('TinyLlama/TinyLlama-1.1B-Chat-v1.0','fe8a4ea1ffedaf415f4da2f062534de366a451e6',154),
'llama': ('meta-llama/Llama-3.2-1B-Instruct','9213176726f574b556790deb65791e0c5aa438b6',112),
'gemma': ('google/gemma-3-1b-it','dcc83ea841ab6100d6b47a070329e1ba4cf78752',182)}
def inputs(folder):
    import pyarrow.parquet as pq
    path=Path('test.parquet')
    assert hashlib.sha256(path.read_bytes()).hexdigest()=='5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91'
    tok=Tokenizer.from_file(str(folder/'tokenizer.json'))
    text='\n\n'.join(pq.read_table(path,columns=['text']).column('text').to_pylist())
    t=torch.tensor(tok.encode(text,add_special_tokens=False).ids)
    starts=np.linspace(0,(len(t)-1)//256-1,64,dtype=np.int64)*256
    assert min(np.diff(starts))>=256
    return t[torch.from_numpy(starts)[:,None]+torch.arange(257)]

def matrices(net):
    for name,w in net.named_parameters():
        if w.ndim!=2: continue
        if name.endswith('attn.c_attn.weight'):
            for tag,v in zip('QKV',w.chunk(3,1)):
                yield name+'.'+tag,v,False
        else:
            outer=name.endswith(('wte.weight','wpe.weight','embed_tokens.weight','lm_head.weight'))
            assert outer or '.layers.' in name or '.h.' in name,name
            yield name,w,outer

def project(w):
    a=w if w.shape[0]>=w.shape[1] else w.T
    m=a.shape[1]
    gram=torch.zeros(m,m,dtype=torch.float64)
    for piece in a.split(4096):
        b=piece.double()
        gram.addmm_(b.T,b)
    d,u=torch.linalg.eigh(gram)
    lam=d.flip(0).clamp_min(0).numpy()
    k=int(frobenius_erg(lam,m)['num_ERG_spikes_old'])
    hit=np.flatnonzero(np.cumsum(np.log(np.maximum(lam/lam.mean(),1e-300)))<0)
    assert k==(int(hit[0])+1 if len(hit) else m)
    if k<m:
        p=u[:,:m-k]
        for piece in a.split(4096):
            b=piece.double()
            piece.copy_(b-(b@p)@p.T)
    return k,m,float(lam[:k].sum()/lam.sum())

@torch.no_grad()
def run(key,folder):
    repo,revision,expected=models[key]
    ids=inputs(folder)
    net=AutoModelForCausalLM.from_pretrained(folder,dtype=torch.float32,attn_implementation='sdpa',use_safetensors=True).eval()
    items=list(matrices(net))
    assert sum(not ext for _,_,ext in items)==expected, [n for n,_,_ in items]
    assert sum(w.numel() for _,w,_ in items)==sum(p.numel() for p in net.parameters() if p.ndim==2)
    out=Path('out')/key
    out.mkdir(parents=True,exist_ok=True)
    np.save(out/'ids.npy',ids.numpy())
    rows=[]
    def score(name,kind,stats=('','','')):
        ll=[]; preds=[]
        for batch in ids.split(4):
            h=net.base_model(input_ids=batch[:,:-1],use_cache=False).last_hidden_state.flatten(0,1)
            for x,y in zip(h.split(128),batch[:,1:].reshape(-1).split(128)):
                z=net.get_output_embeddings()(x)
                cap=getattr(net.config,'final_logit_softcapping',None)
                if cap: z=cap*torch.tanh(z/cap)
                if not rows and not ll:
                    ref=net(batch[:1,:-1],use_cache=False).logits[0,:128]
                    torch.testing.assert_close(z,ref,atol=.01,rtol=.001)
                ll.append(torch.nn.functional.cross_entropy(z,y,reduction='none'))
                preds.append(z.argmax(1))
        l=torch.cat(ll).double().reshape(64,256)
        pred=torch.cat(preds).reshape(64,256)
        loss=l.mean().item()
        assert math.isfinite(loss)
        row=dict(name=name,kind=kind,k=stats[0],M=stats[1],energy=stats[2],loss=loss,ppl=math.exp(loss),
                 delta=loss-(rows[0]['loss'] if rows else loss),correct=int((pred==ids[:,1:]).sum()))
        np.savez_compressed(out/(name+'.npz'),loss=l.numpy(),prediction=pred.numpy())
        rows.append(row)
        with open(out/'scores.csv','w') as f:
            writer=csv.DictWriter(f,fieldnames=row)
            writer.writeheader(); writer.writerows(rows)
        print(key,len(rows),row,flush=True)
    score('dense','base')
    for n,w,ext in items:
        original=w.clone()
        stats=project(w)
        score(n,'external' if ext else 'block',stats)
        w.copy_(original)
        del original
    for external in (False,True):
        for n,w,ext in items:
            if external==ext: project(w)
        label='full' if external else 'blocks'
        score(label,'joint')
        singles=[r for r in rows if r['kind']=='block' or (external and r['kind']=='external')]
        s=math.fsum(r['delta'] for r in singles)
        j=rows[-1]['delta']
        print('RESULT',key,repo,revision,label,len(singles),'sum',s,'joint',j,'residual',j-s,'ratio',j/s if s else None,rows[0],rows[-1],flush=True)
if __name__=='__main__':
    key=sys.argv[1]
    if len(sys.argv)>2: folder=Path(sys.argv[2])
    else:
        from huggingface_hub import snapshot_download
        repo,rev,_=models[key]
        folder=Path(snapshot_download(repo,revision=rev,allow_patterns=['config.json','tokenizer.json','model.safetensors']))
    run(key,folder)
