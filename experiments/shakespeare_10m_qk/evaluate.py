"""Character nanoGPT validation and WeightWatcher analysis. Run from an empty working directory."""
from pathlib import Path
import csv, hashlib, itertools, json, math, os, subprocess, sys
import torch
from torch.nn import functional as F
import numpy as np
from scipy.stats import rankdata

MODELS = {
  "kenpusney": [
    "kenpusney/nanoGPT-shakespeare-char-2502",
    "ff8af9de6d66202bae9ea77b6018cd8515cb8c49",
    "068258998046d93dfaf5cd816d00d28c98e59e739bc072c071618889bf4a2e23"
  ],
  "schroneko": [
    "schroneko/nanoGPT-10M",
    "3cd5124eefcdd204d0212f609da308f1942bba1a",
    "72af0aef51fe61d081cbaa6c21926484584be7c6310133903548ea981a9e289a"
  ],
  "batra98": [
    "batra98/nanoGPT-shakespeare-vanilla",
    "689bd25d608a15ad7297580dd81bd3508bb3db82",
    "9ea26037988391ae6ce84fe4de8ad595bc17d1e6f2b171571db489417d667079"
  ],
  "sup-computer": [
    "sup-computer/shakespeare-nanogpt-1",
    "ae8034ba4eaf36dbdad1ab3f58269d6e9e842daf",
    "9e55a896a78e93b65e4e00af3fbcdc0e1c2b3e2522e6a9aed28d52a2a9269c20"
  ],
  "gavinsamuel": [
    "gavinsamuel/nanoGPT-Shakespearian",
    "fe1750713602f83c0df9fbb12cfb2f91854ef0e5",
    "336ef359746a4a76433f7275ffb82e5155933c7ca2f6cda23eba984d85dafad6"
  ]
}
out=Path("out")
out.mkdir(exist_ok=True)
torch.set_num_threads(int(os.environ.get('TORCH_THREADS','3')))
def fetch(path,url,digest):
    path=Path(path)
    if not path.exists():
        subprocess.run(['curl','-fLsS','--retry','4','--retry-all-errors','--max-time','300',url,'-o',str(path)],check=True)
    assert hashlib.sha256(path.read_bytes()).hexdigest()==digest, path
    return path

def save(name,rows):
    with (out/name).open('w',newline='') as h:
        w=csv.DictWriter(h,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def load(key):
    repo,ref,sha=MODELS[key]
    p=fetch(key+'.pt',f'https://huggingface.co/{repo}/resolve/{ref}/ckpt.pt',sha)
    ck=torch.load(p,map_location='cpu',weights_only=True)
    a=ck['model_args']
    assert [a[k] for k in ['n_layer','n_head','n_embd','block_size','vocab_size','bias']]==[6,6,384,256,65,False]
    assert ck['config']['dataset']=='shakespeare_char'
    state={n.removeprefix('_orig_mod.').removeprefix('transformer.'):v.detach().float().contiguous()
           for n,v in ck['model'].items() if not n.endswith('.attn.bias')}
    assert torch.equal(state.pop('lm_head.weight'),state['wte.weight'])
    assert sum(v.numel() for v in state.values())==10745088
    digest=hashlib.sha256()
    for n,v in sorted(state.items()):
        digest.update(n.encode())
        digest.update(v.numpy().tobytes())
    meta=dict(model=key,step=ck['iter_num'],recorded_val=float(ck['best_val_loss']),weight_sha=digest.hexdigest())
    print('MODEL',meta,flush=True)
    return state,meta

def logits(w,x,manual=False):
    b,t=x.shape
    h=F.embedding(x,w['wte.weight'])+w['wpe.weight'][:t]
    for i in range(6):
        p=f'h.{i}.'
        z=F.layer_norm(h,(384,),w[p+'ln_1.weight'])
        q,k,v=[a.reshape(b,t,6,64).transpose(1,2) for a in F.linear(z,w[p+'attn.c_attn.weight']).chunk(3,-1)]
        if manual:
            mask=torch.ones(t,t,dtype=torch.bool).triu(1)
            a=((q@k.transpose(-2,-1))/8).masked_fill(mask,-float('inf')).softmax(-1)@v
        else:
            a=F.scaled_dot_product_attention(q,k,v,is_causal=True)
        h=h+F.linear(a.transpose(1,2).reshape(b,t,384),w[p+'attn.c_proj.weight'])
        z=F.layer_norm(h,(384,),w[p+'ln_2.weight'])
        h=h+F.linear(F.gelu(F.linear(z,w[p+'mlp.c_fc.weight'])),w[p+'mlp.c_proj.weight'])
    return F.linear(F.layer_norm(h,(384,),w['ln_f.weight']),w['wte.weight'])

@torch.inference_mode()
def score(w,meta):
    text=fetch('corpus','https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt',
               '86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed').read_text()
    vocab={c:i for i,c in enumerate(sorted(set(text)))}
    assert len(vocab)==65 and len(text)==1115394
    ids=torch.tensor([vocab[c] for c in text[int(.9*len(text)):]])
    n=len(ids)-1
    starts=np.linspace(0,n//256-1,64,dtype=np.int64)*256
    sample=starts[:,None]+np.arange(256)
    assert np.unique(sample).size==16384
    z=logits(w,ids[:256][None])
    torch.testing.assert_close(z,logits(w,ids[:256][None],True),atol=2e-4,rtol=1e-4)
    losses=[]
    # Identical context resets every 256 characters. Score the final partial window, too.
    for start in range(0,n,16*256):
        count=min(n-start,16*256)
        chunk=ids[start:start+count+1]
        x=F.pad(chunk[:-1],(0,(-count)%256)).reshape(-1,256)
        pred=logits(w,x).reshape(-1,65)[:count]
        losses.append(F.cross_entropy(pred,chunk[1:],reduction='none').double().numpy())
    loss=np.concatenate(losses)
    assert len(loss)==n and np.isfinite(loss).all()
    np.savez_compressed(out/(meta['model']+'.npz'),nll=loss,targets=ids[1:].numpy(),starts=starts)
    for tag,v in [('sample',loss[sample]),('full',loss)]:
        meta[tag+'_n']=v.size
        meta[tag+'_nll']=float(v.mean())
        meta[tag+'_ppl']=math.exp(v.mean())
    print("SCORE",meta,flush=True)
    return meta

def matrices(w):
    for i in range(6):
        p=f'h.{i}.'
        for role,v in zip('QKV',w[p+'attn.c_attn.weight'].chunk(3,0)):
            yield i,role,v
        for role,n in [('O','attn.c_proj'),('FC','mlp.c_fc'),('PROJ','mlp.c_proj')]:
            yield i,role,w[p+n+'.weight']
    yield -1,'token',w['wte.weight']
    yield -1,'position',w['wpe.weight']

def fit(w,key):
    import weightwatcher as ww
    watch=ww.WeightWatcher()
    rows=[]
    spectra={}
    for block,role,W in matrices(w):
        W=W.double().numpy()
        x=np.sort(np.linalg.svd(W,compute_uv=False)**2)
        spectra[f'{block}_{role}']=x
        assert np.isclose(x.sum(),(W**2).sum())
        for method,pkg in [('MLE','ww'),('Slope-MP','sharp_mp')]:
            d={}
            opt={} if pkg=='ww' else dict(matrix_shape=W.shape,sharp_mp_details=d)
            a,_,lo,hi,D,sig,k,_,_,status,warn=watch.fit_powerlaw(x.copy(),plot=False,savefig=False,pl_package=pkg,**opt)
            ok=status=='success' and np.isfinite(a) and a>1 and 0<k<=len(x) and lo>0 and np.isfinite(D)
            rows.append(dict(model=key,block=block,role=role,method=method,rows=W.shape[0],cols=W.shape[1],
                         alpha=float(a) if ok else None,tail_k=int(k) if ok else None,N=len(x),
                         weight=float(k)/len(x) if ok else None,xmin=lo,ks=D,status=status,
                         warning=d.get('sharp_mp_error') or warn or '',bound=d.get('sharp_mp_alpha_at_bound','')))
    np.savez(out/(key+'_spectra.npz'),**spectra)
    save(key+'_fits.csv',rows)
    assert len(rows)==76
    return rows

def summarize(meta,rows):
    assert len(set(m['weight_sha'] for m in meta))==len(meta)==5
    tables=[]
    ref=None
    for m in meta:
        x=np.load(out/(m["model"]+'.npz'))
        if ref is None: ref=x
        assert all(np.array_equal(x[k],ref[k]) for k in ['targets','starts'])
        for method in ['MLE','Slope-MP']:
            table=dict(m,method=method)
            base=[r for r in rows if r['model']==m['model'] and r['method']==method]
            assert len(base)==38
            for group in ['all','blocks','K','Q','KQ']:
                pool=[r for r in base if group=='all' or (group=='blocks' and r['block']>=0) or
                      (group in ('K','Q','KQ') and r['role'] in tuple(group))]
                valid=[r for r in pool if r['alpha'] is not None]
                assert len(valid)>0 and (group not in ['K','Q'] or len(valid)==6)
                a=np.array([r['alpha'] for r in valid])
                weights=np.array([r['weight'] for r in valid])
                table[group+'_count']=len(a)
                table[group+'_mean']=a.mean()
                table[group+'_weighted']=np.average(a,weights=weights)
                table[group+'_abs_mean_minus2']=abs(a.mean()-2)
                table[group+'_mean_abs_error']=np.abs(a-2).mean()
                table[group+'_weighted_dist']=abs(table[group+'_weighted']-2)
                table[group+'_weighted_mae']=np.average(np.abs(a-2),weights=weights)
            tables.append(table)
            print('ROW',method,m['model'],m['sample_ppl'],m['full_ppl'],table['all_weighted'],table['K_mean'],table['Q_mean'],flush=True)
    save('summary.csv',tables)
    save('fits.csv',rows)
    corrs=[]
    for method in ['MLE','Slope-MP']:
        sub=[t for t in tables if t['method']==method]
        for target in ['sample_ppl','full_ppl']:
            y=np.array([r[target] for r in sub])
            for field in list(sub[0]):
                if not field.startswith(('all_','blocks_','K_','Q_','KQ_')) or field.endswith('count'): continue
                x=np.array([r[field] for r in sub])
                if np.ptp(x)==0: continue
                rx,ry=rankdata(x),rankdata(y)
                rho=np.corrcoef(rx,ry)[0,1]
                perms=np.array(list(itertools.permutations(ry)))
                vals=(perms-ry.mean())@(rx-rx.mean())/np.linalg.norm(rx-rx.mean())/np.linalg.norm(ry-ry.mean())
                p=np.mean(abs(vals)>=abs(rho)-1e-10)
                corrs.append(dict(method=method,target=target,metric=field,rho=rho,p_two_sided=p,pearson=np.corrcoef(x,y)[0,1]))
                if field in ['KQ_mean_abs_error','KQ_abs_mean_minus2','K_mean','Q_mean','all_weighted']:
                    print('ASSOC',method,target,field,round(rho,5),round(p,5))
    save('associations.csv',corrs)
    (out/'protocol.txt').write_text(
        'Primary: last 10% of Tiny Shakespeare, sorted character IDs, 64 evenly spaced nonoverlapping windows of 256 next-character predictions. Full: all validation targets with context reset every 256. '
        'This is a common validation slice. Original training splits are not independently certified. '
        'Perplexity = exp(mean NLL). Matrix weights are fitted tail count / min(rows,cols), normalized per group. All includes token and positional embedding once, blocks excludes both. '
        'K and Q means are arithmetic unless labeled weighted. abs_mean_minus2 is the distance of the group mean from 2. mean_abs_error averages individual distances. '
        'A positive Spearman correlation between distance and PPL supports the hypothesis. Two-sided permutation p values use all 120 orderings, exploratory and unadjusted. '
        'All matrices use full squared singular values without clipping. Raw weights are not redistributed.')
    print("COMPLETE",len(meta),len(rows),sum(r["alpha"] is not None for r in rows),flush=True)

if __name__=='__main__':
    import weightwatcher as ww
    print('Versions',ww.__version__,torch.__version__,np.__version__)
    (out/'pins.json').write_text(json.dumps(MODELS,indent=2))
    meta,rows=[],[]
    for key in MODELS:
        state,m=load(key)
        meta.append(score(state,m))
        save('scores.csv',meta)
        rows.extend(fit(state,key))
    summarize(meta,rows)
