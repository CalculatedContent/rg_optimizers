from score import *
import csv
def frobenius_erg(eigenvalues, retained):
    """Legacy Frobenius normalization, evaluated in log space.

    Preserve the legacy full-rank convention when no negative prefix is
    encountered. Unlike the new Pareto condition, this includes zero modes
    in the arithmetic mean. Retained includes explicitly omitted top modes.
    """
    out = dict(num_ERG_spikes_old=np.nan, ERG_gap_old=np.nan)
    x = np.asarray(eigenvalues, dtype=np.float64)
    if (x.ndim != 1 or len(x) < 2 or not np.isfinite(x).all() or np.any(x < 0)
            or x.max() <= 0 or x.min() == x.max()
            or not np.isfinite(retained) or int(retained) != retained
            or not 0 < retained <= len(x)):
        return out
    desc = np.sort(x)[::-1] / x.max()
    with np.errstate(divide="ignore"):
        trace = np.cumsum(np.log(desc) - np.log(desc.mean()))
    hits = np.flatnonzero(trace[:-1] < 0)
    rank = int(hits[0]) + 1 if hits.size else len(desc)
    return dict(num_ERG_spikes_old=rank, ERG_gap_old=rank - int(retained))
def parts(m,external=False):
    # Only count unique learned matrices. Tied embeddings are shared Parameters.
    for name,w in m.named_parameters():
        if w.ndim!=2:continue
        isext=any(x in name for x in ('embed_in.weight','embed_out.weight','embed_tokens.weight','wte.weight','wpe.weight','lm_head.weight'))
        if external!=isext:continue
        if name.endswith('query_key_value.weight'):
            heads=m.config.num_attention_heads
            for i,role in enumerate('QKV'):
                yield name+'.'+role,w,lambda a,i=i:a.view(heads,3,-1,a.shape[-1])[:,i]
        elif name.endswith('c_attn.weight'):
            for i,role in enumerate('QKV'):
                yield name+'.'+role,w,lambda a,i=i:a.chunk(3,dim=1)[i].T
        else:
            yield name,w,lambda a:a.T if 'transformer.h.' in name else a

import math
@torch.inference_mode()
def project(view):
    x=view if view.size(0)<=view.size(1) else view.T
    y=x.double()
    d,u=torch.linalg.eigh(y@y.T)
    lam=d.flip(0).clamp_min(0).numpy()
    k=int(frobenius_erg(lam,len(lam))['num_ERG_spikes_old'])
    v=u[:,-k:]
    x.copy_(v@(v.T@y))
    assert abs(float(x.double().square().sum())/lam[:k].sum()-1)<1e-5
    return [k,len(lam),float(lam[:k].sum()/lam.sum())]

@torch.inference_mode()
def run(name,shard,count,n=64):
    m,t=load(name)
    blocks=[[] for _ in range(m.config.num_hidden_layers)]
    for key,w,get in parts(m):
        i=int(key.split('.')[2])
        blocks[i].append((key,get(w)))
    width=6 if name=='gpt2' else 7
    assert all(len(b)==width for b in blocks)
    assert sum(v.numel() for b in blocks for _,v in b)==sum(w.numel() for key,w in m.named_parameters() if w.ndim==2 and key.startswith(('transformer.h.','model.layers.')))
    folder=Path('out')/name
    folder.mkdir(parents=True,exist_ok=True)
    def evaluate(tag,ranks):
        score(m,t,tag,folder,n)
        f=folder/(tag+'.json')
        row=json.loads(f.read_text())
        row.update(tag=tag,ranks=ranks)
        f.write_text(json.dumps(row))
    if shard<0:
        evaluate('baseline',{})
        evaluate('joint',{key:project(v) for b in blocks for key,v in b})
        return
    for i,b in enumerate(blocks):
        if i%count!=shard: continue
        original=[v.clone() for _,v in b]
        ranks={}
        for (key,v),old in zip(b,original):
            ranks[key]=project(v)
            evaluate(key,{key:ranks[key]})
            v.copy_(old)
        for key,v in b: assert project(v)[:2]==ranks[key][:2]
        evaluate('block_'+str(i),ranks)
        for (_,v),old in zip(b,original):v.copy_(old)
if __name__=='__main__':run(sys.argv[1],*map(int,sys.argv[2:]))
