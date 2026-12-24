"""One CPU worker. Exact SVD of every attention and feed-forward projection."""
import csv,gzip,hashlib,io,json,math,os,sys,tempfile,time,traceback
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,ThreadPoolExecutor
from functools import lru_cache
import numpy as np, requests, torch
from weightwatcher import WeightWatcher,__version__
from weightwatcher import weightwatcher as core
from huggingface_hub import hf_hub_download
assert __version__=='0.9.4'
torch.set_num_threads(1)
VURL='https://huggingface.co/datasets/Salesforce/wikitext/resolve/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/validation-00000-of-00001.parquet'
VSHA='204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c'
def safe_get(url):
    r=requests.get(url,timeout=90);r.raise_for_status();return r
@lru_cache(None)
def corpus():
    import pyarrow.parquet as pq
    p=Path('.wiki.validation')
    blob=p.read_bytes() if p.exists() else safe_get(VURL).content
    assert hashlib.sha256(blob).hexdigest()==VSHA
    p.write_bytes(blob)
    return '\n\n'.join(pq.read_table(io.BytesIO(blob),columns=['text']).column(0).to_pylist())
def fit(x):
    block,role,w=x
    assert w.ndim==2 and np.isfinite(w).all()
    M,N=sorted(w.shape)
    ww=WeightWatcher(log_level='ERROR')
    opts=core.DEFAULT_PARAMS.copy();opts[core.SVD_METHOD]='accurate'
    ev=ww.combined_eigenvalues([w],N,M,M,params=opts)[0]
    assert len(ev)==M and (ev>=0).all() and np.isfinite(ev).all() and ev.sum()>0
    p=ev[ev>0]/ev.sum()
    er=float(np.exp(-np.dot(p,np.log(p))))
    rows=[]
    for est,backend in [('mle','ww'),('slope_mp','sharp_mp')]:
        t=ww.fit_powerlaw(ev.copy(),pl_package=backend,plot=False,savefig=False,matrix_shape=w.shape,fix_fingers=False,xmax=None,pl_backend='cpu')
        a,_,xmin,_,D,_,k,_,_,status,_=t
        ok=status=='success' and np.isfinite([a,xmin,D]).all() and a>1 and xmin>0 and k>0 and np.ptp(ev)>0
        rows.append(dict(block=block,role=role,M=M,N=N,effective_rank=er,estimator=est,fit_ok=bool(ok),
                        alpha=float(a) if ok else None,k=int(k) if ok else None,ks=float(D) if ok else None,xmin=float(xmin) if ok else None))
    return rows
def projections(model):
    kind=model.config.model_type
    if kind=='gpt2':
        for i,b in enumerate(model.transformer.h):
            q,k,v=b.attn.c_attn.weight.detach().T.chunk(3,0)
            for role,t in zip(('Q','K','V','O','up','down'),(q,k,v,b.attn.c_proj.weight.T,b.mlp.c_fc.weight.T,b.mlp.c_proj.weight.T)):
                yield i,role,t.detach()
    elif kind in ['gpt_neox','bloom']:
        blocks=model.gpt_neox.layers if kind=='gpt_neox' else model.transformer.h
        for i,b in enumerate(blocks):
            att=b.attention if kind=='gpt_neox' else b.self_attention
            h,d=model.config.num_attention_heads,model.config.hidden_size
            packed=att.query_key_value.weight.detach().reshape(h,3,d//h,d)
            q,k,v=[packed[:,j].reshape(d,d) for j in range(3)]
            for role,t in zip(('Q','K','V','O','up','down'),(q,k,v,att.dense.weight,b.mlp.dense_h_to_4h.weight,b.mlp.dense_4h_to_h.weight)):
                yield i,role,t.detach()
    else:
        for i,b in enumerate(model.model.layers):
            a=b.self_attn;f=b.mlp
            for role,m in zip(['K','Q','V','O','up','gate','down'],[a.k_proj,a.q_proj,a.v_proj,a.o_proj,f.up_proj,f.gate_proj,f.down_proj]):
                yield i,role,m.weight.detach()
def digest(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def load(r,base):
    from transformers import AutoModelForCausalLM,PreTrainedTokenizerFast, GPT2TokenizerFast
    repo,sha,sub=r['repo'],r['sha'],r['subdir']
    bloom_weight_sha = None
    if repo == 'bigscience/bloom-560m-intermediate':
        # The plan records immutable annotated tag objects. Hub file metadata
        # reports their peeled commits. This table also pins the LFS weight bytes.
        pins = json.loads(Path(__file__).with_name('bloom_pins.json').read_text())
        tag, commit, bloom_weight_sha = {step: (tag, commit, weight) for step, tag, commit, weight in pins}[str(r['step'])]
        assert tag == sha
        sha = commit
        r['resolved_weight_commit'] = commit
    anvaya_weight_shas = None
    if repo == 'Vijayendra/Anvaya-1B':
        pins = json.loads(Path(__file__).with_name('anvaya_pins.json').read_text())
        tag, commit, anvaya_weight_shas = {step: (tag, commit, weights) for step, tag, commit, weights in pins}[str(r['step'])]
        assert tag == sha
        sha = commit
        r['resolved_weight_commit'] = commit
    def dl(name,source=repo,ref=sha):
        assert len(ref)==40 and not name.startswith('/') and '..' not in name
        return Path(hf_hub_download(source,name,revision=ref,local_dir=base/('weights' if (source,ref)==(repo,sha) else 'aux')))
    if repo.startswith('YifeiZuo/'):
        import parallax
        return parallax.load(r,base)
    if r['raw']:
        from extra import load as ext
        w=dl(r['raw']);r['weights_sha256']=digest(w)
        proj=projections
        if repo.startswith('NeelNanda/'):
            import gelu
            model,tok=gelu.load(repo,w,base)
            r['tok_source']=gelu.TOKENIZER+'@'+gelu.TOKEN_REV
            proj=gelu.projections
        else:
            model,tok=ext(repo,w,base)
        r['config_sha256']=hashlib.sha256(model.config.to_json_string().encode()).hexdigest()
        r['tokenizer_sha256']=hashlib.sha256(tok.backend_tokenizer.to_str().encode()).hexdigest()
        r['architecture']=model.config.model_type
        return model,tok,proj
    def files(source,ref):
        info=safe_get('https://huggingface.co/api/models/'+source+'/revision/'+ref).json()
        assert info['sha']==ref
        return {t['rfilename'] for t in info['siblings']}
    names=files(repo,sha)
    paths=sorted(f for f in names if f.startswith(sub+'model') and '/' not in f[len(sub):] and f.endswith('.safetensors'))
    if not paths:paths=[sub+'pytorch_model.bin']
    assert all(f in names for f in paths), (paths,sorted(names)[:5])
    cfg=dl(sub+'config.json')
    if len(paths)>1:dl(sub+'model.safetensors.index.json')
    r['config_sha256']=digest(cfg);c=json.loads(cfg.read_text())
    kind=c['model_type'];r['architecture']=kind
    if repo == 'nicholasKluge/TeenyTinyLlama-160m' and c.get('_name_or_path') == 'nicholasKluge/TeenyTinyLlama-460m':
        # These intermediate tags pair 160M weights with the 460M config.
        # The publisher's pinned 160M config supplies the actual dimensions.
        assert r['main'] == 'da8648b20fa9ee37980fbfdd39bda8030834e58f'
        correct = dl('config.json',source=repo,ref=r['main'])
        author_config = json.loads(correct.read_text())
        dimensions = ('hidden_size','intermediate_size','num_hidden_layers','num_attention_heads','num_key_value_heads')
        assert tuple(author_config[k] for k in dimensions) == (768,3072,12,12,12)
        assert {k:v for k,v in c.items() if k not in (*dimensions,'_name_or_path')} == {
            k:v for k,v in author_config.items() if k not in (*dimensions,'_name_or_path')}
        r['effective_config_source'] = repo + '@' + r['main']
        r['effective_config_sha256'] = digest(correct)
        cfg.write_bytes(correct.read_bytes())
        c = author_config
    assert kind in ['gpt2','gpt_neox','olmo2','bloom','llama','qwen3','qwen2','mistral','gemma','gemma2','opensci','nanochat_gpt','pico_decoder','anvaya','smollm3','olmo3'],kind
    src,ref=repo,sha
    ts=sub
    def has_t(sf,ns):return any(sf+a in ns for a in ('tokenizer.json','vocab.json','tokenizer.model'))
    if r['token_repo']:
        src,ref,ts=r['token_repo'],r['token_sha'],r['token_dir']
        names=files(src,ref)
    elif not has_t(ts,names):
        ts=''
        if not has_t('',names):
            ref=r['main']; names=files(repo,ref)
    r['tok_source']=src+'@'+ref+':'+ts
    if ts+'tokenizer.json' in names:
        p=dl(ts+'tokenizer.json',src,ref)
        tok=PreTrainedTokenizerFast(tokenizer_file=str(p))
    elif ts+'tokenizer.model' in names:
        import sentencepiece
        p=dl(ts+'tokenizer.model',src,ref)
        sp=sentencepiece.SentencePieceProcessor(model_file=str(p))
        class S:
            def encode(self,text,**kw):return sp.encode(text,out_type=int)
        tok=S()
    else:
        p=dl(ts+'vocab.json',src,ref);m=dl(ts+'merges.txt',src,ref)
        r['merges_sha256']=digest(m)
        if kind=='qwen2':
            from transformers import AutoTokenizer
            for fn in ('tokenizer_config.json','special_tokens_map.json','added_tokens.json'):
                if ts+fn in names:dl(ts+fn,src,ref)
            tok=AutoTokenizer.from_pretrained(str(p.parent),local_files_only=True,trust_remote_code=False,use_fast=True)
            assert type(tok).__name__=='Qwen2TokenizerFast'
        else:
            tok=GPT2TokenizerFast(vocab_file=str(p),merges_file=str(m))
    r['tokenizer_sha256']=digest(p)
    if kind=='qwen2':
        r['tokenizer_sha256']=hashlib.sha256(tok.backend_tokenizer.to_str().encode()).hexdigest()
    if r['bosspec']=='cls':
        i=tok.convert_tokens_to_ids('[CLS]')
        assert tok.convert_ids_to_tokens(i)=='[CLS]'
        r['bos']=str(i)
    with ThreadPoolExecutor(2) as t:
        r['weights_sha256']=','.join(t.map(lambda f:digest(dl(f)),paths))
    if bloom_weight_sha is not None:
        assert r['weights_sha256'] == bloom_weight_sha
    if anvaya_weight_shas is not None:
        assert r['weights_sha256'].split(',') == anvaya_weight_shas
    if repo == 'TinyLlama/tinyLlama-intermediate-checkpoints-after-1T-token':
        from tinyllama_weights import load_model
        assert kind == 'llama' and paths == ['pytorch_model.bin']
        model = load_model(cfg.parent/'pytorch_model.bin',cfg)
        r['rope_theta']=model.config.rope_theta
        return model,tok,projections
    if kind=='anvaya':
        import anvaya
        model,tok=anvaya.load(cfg.parent,tok)
        return model,tok,anvaya.projections
    if kind=='pico_decoder':
        import beetle
        model,tok=beetle.load(cfg.parent,tok)
        return model,tok,beetle.projections
    if kind=='nanochat_gpt':
        import nanochat
        model,tok=nanochat.load(cfg.parent,tok)
        return model,tok,nanochat.projections
    if kind=='opensci':
        import opensci
        return opensci.load(cfg.parent).eval(),tok,opensci.projections
    if kind=='llama' and c.get('rope_parameters'):
        rp=c['rope_parameters']
        assert rp.get('rope_type')=='default'
        assert 'rope_theta' not in c or c['rope_theta']==rp['rope_theta']
        c['rope_theta']=rp['rope_theta']
        cfg.write_text(json.dumps(c))
    if kind=='bloom' and 'n_embed' in c:
        c['hidden_size']=c['n_embed']
        if 'num_attention_heads' in c:c['n_head']=c.pop('num_attention_heads')
        cfg.write_text(json.dumps(c))
    model,inf=AutoModelForCausalLM.from_pretrained(str(cfg.parent),local_files_only=True,trust_remote_code=False,weights_only=True,dtype=('auto' if int(r['nominal_M'])>=3000 else torch.float32),attn_implementation=('eager' if kind in ('gpt2','bloom') else 'sdpa'),output_loading_info=True)
    if kind=='llama':
        r['rope_theta']=model.config.rope_theta
        assert r['rope_theta']==c.get('rope_theta',10000)
    for k in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs'):
        assert not inf.get(k),(k,inf[k][:5])
    return model.eval(),tok,projections
def h(x):return hashlib.sha256(x.astype('<i8').tobytes()).hexdigest()
@torch.inference_mode()
def evaluate(model,tok,r):
    ids=np.array(tok.encode(corpus(),add_special_tokens=False),dtype='<i8')
    width=int(r['context']);count=16384//width
    starts=np.linspace(0,len(ids)-width-1,count,dtype=int)
    assert count*width==16384 and np.diff(starts).min()>width
    raw=np.stack([ids[i:i+width+1] for i in starts])
    x=torch.from_numpy(raw.copy())
    if r['bos']!='':x[:,0]=int(r['bos'])
    nll=[]
    torch.set_num_threads(3)
    big=int(r['nominal_M'])>=3000
    if big:
        import memory
        nll=memory.evaluate(model,x)
    for a in ([] if big else x):
        if r['architecture'] in ('bloom','llama','qwen3') and model.config.vocab_size>=120000:
            # Use the full head, and split positions to keep the vocabulary buffer small.
            hidden=model.base_model(input_ids=a[:-1].unsqueeze(0),use_cache=False).last_hidden_state[0]
            assert len(hidden)==width
            vals=[]
            for i in range(0,width,64):
                logits=model.lm_head(hidden[i:i+64]).float()
                vals.append(float(torch.nn.functional.cross_entropy(logits,a[1+i:1+i+len(logits)],reduction='none').double().sum()))
                del logits
            nll.append(math.fsum(vals))
            del hidden
            continue
        pred=model(input_ids=a[:-1].unsqueeze(0),use_cache=False).logits[0].float()
        assert pred.size(0)==width
        nll.append(float(torch.nn.functional.cross_entropy(pred,a[1:],reduction='none').double().sum()))
        del pred
    torch.set_num_threads(1)
    loss=math.fsum(nll)/16384
    assert math.isfinite(loss)
    return dict(loss=loss,ppl=math.exp(loss),nll=nll,targets=16384,labels_sha=h(raw[:,1:]),window_starts=starts.tolist(),target_sha=h(x.numpy()))
def one(r,tmp,pool):
    model,tok,proj=load(r,tmp)
    print('LOADED',r['model'],r['step'],type(model).__name__,flush=True)
    e=evaluate(model,tok,r)
    print('SCORED',e['ppl'],flush=True)
    w=list(proj(model));roles={a[1] for a in w};B=max(a[0] for a in w)+1
    assert roles in [set(('K','Q','V','O','up','down')),set(('K','Q','V','O','up','gate','down'))]
    assert len(w)==len(roles)*B and {(i,role) for i,role,x in w}=={(i,role) for i in range(B) for role in roles}
    fits=[]
    # Very wide layers can be over 500 MiB each in float64. Avoid IPC copies.
    stride=1 if int(r['nominal_M'])>=3000 or max(max(t.shape) for _,_,t in w)>=16000 else (2 if int(r['nominal_M'])>=2000 else 3)
    for j in range(0,len(w),stride):
        batch=[(i,role,x.double().cpu().numpy()) for i,role,x in w[j:j+stride]]
        if stride==1:
            from threadpoolctl import threadpool_limits
            with threadpool_limits(limits=3, user_api='blas'):fits.extend(fit(batch[0]))
        else:
            fits.extend(y for group in pool.map(fit,batch) for y in group)
        del batch
    assert len(fits)==2*len(w)
    return dict(**r,**e,fits=fits,blocks=B,ww=os.environ['WW_REF'])
if __name__=='__main__':
    plan,model,worker=sys.argv[1:4]
    rows=[x for x in csv.DictReader(open(plan+'.csv')) if x['model']==model]; row=rows[int(worker)]
    row['step']=int(row['step'])
    out=Path('out');out.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=3) as pool:
        list(pool.map(abs,[-1,-2,-3]))
        for attempt in range(3):
            try:
                with tempfile.TemporaryDirectory() as folder:
                    z=one(row.copy(),Path(folder),pool)
                with gzip.open(out/(model+'_'+str(row['step'])+'.json.gz'),'wt') as f:json.dump(z,f,allow_nan=False)
                print('RESULT',model,z['step'],z['ppl'],z['target_sha'],len(z['fits']),flush=True)
                break
            except Exception as ex:
                traceback.print_exc()
                if isinstance(ex,(AssertionError,ImportError,ValueError,TypeError,AttributeError,KeyError)) or attempt==2:
                    (out/(model+'_'+str(row['step'])+'.error.txt')).write_text(traceback.format_exc()[-2500:])
                    break
                time.sleep(10*(attempt+1))
