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
    rows[0]['eigenvalues']=ev.tolist()
    for row in rows:
        row.update(lambda_max=float(ev.max()),trace=float(ev.sum()),frobenius_sq=float(np.square(w).sum()))
    return rows
def native_load(r,tmp):
    from transformers import PreTrainedTokenizerFast, AutoModelForCausalLM
    repo,sha=r['repo'],r['revision']
    info=safe_get('https://huggingface.co/api/models/'+repo+'/revision/'+sha).json()
    assert info['sha']==sha
    files={q['rfilename'] for q in info['siblings']}
    paths=sorted(f for f in files if '/' not in f and f.startswith('model') and f.endswith('.safetensors'))
    if not paths:paths=['pytorch_model.bin']
    assert all(f in files for f in paths+['config.json'])
    wanted=paths+sorted({'config.json','tokenizer.json','model.safetensors.index.json'}&files)
    def dl(f):
        hf_hub_download(repo,f,revision=sha,local_dir=tmp)
        if f in paths:
            with (tmp/f).open('rb') as fp:return hashlib.file_digest(fp,'sha256').hexdigest()
    with ThreadPoolExecutor(3) as t:
        r['weights_sha256']=','.join(s for s in t.map(dl,wanted) if s)
    if repo.startswith('jhu-clsp/'):
        import ettin
        model,tok=ettin.load(r,tmp)
        return model,tok,ettin.projections
    if r['model']=='OLMo-1B':
        import olmo1
        return olmo1.load(r,tmp)
    tokpath=tmp/'tokenizer.json'
    if not tokpath.exists():
        tokpath=Path(hf_hub_download(repo.removesuffix('-intermediate-checkpoints'),'tokenizer.json',revision=r['main']))
    tok=PreTrainedTokenizerFast(tokenizer_file=str(tokpath))
    model,inf=AutoModelForCausalLM.from_pretrained(str(tmp),local_files_only=True,trust_remote_code=False,weights_only=True,dtype=torch.float32,attn_implementation='sdpa',output_loading_info=True)
    for field in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs'):
        assert not inf.get(field),(field,inf[field])
    return model.eval(),tok,standard
def standard(model):
    for i,b in enumerate(model.model.layers):
        a=b.self_attn;f=b.mlp
        for role,m in zip(['K','Q','V','O','up','gate','down'],[a.k_proj,a.q_proj,a.v_proj,a.o_proj,f.up_proj,f.gate_proj,f.down_proj]):
            yield i,role,m.weight.detach()
@torch.inference_mode()
def score(model,tok,bos=False):
    ids=np.array(tok.encode(corpus(),add_special_tokens=False),dtype='<i8')
    width=min(1024,model.config.max_position_embeddings)
    assert width>=64 and ids.min()>=0 and ids.max()<model.config.vocab_size
    starts=np.linspace(0,len(ids)-width-1,16,dtype=int)
    assert np.diff(starts).min()>width
    xx=np.stack([ids[i:i+width+1] for i in starts]);x=torch.from_numpy(xx.copy())
    if bos:
        assert model.config.bos_token_id is not None
        x[:,0]=int(model.config.bos_token_id)
    nll=[]
    torch.set_num_threads(3)
    for a in x:
        pred=model(input_ids=a[:-1].unsqueeze(0),use_cache=False).logits[0].float()
        assert pred.size(0)==width
        nll.append(float(torch.nn.functional.cross_entropy(pred,a[1:],reduction='none').double().sum()))
    torch.set_num_threads(1)
    loss=math.fsum(nll)/(16*width)
    assert math.isfinite(loss)
    return dict(loss=loss,ppl=math.exp(loss),nll=nll,targets=16*width,width=width,starts=starts.tolist(),target_sha=hashlib.sha256(xx.tobytes()).hexdigest(),
                input_target_sha=hashlib.sha256(x.numpy().tobytes()).hexdigest(),
                labels_sha=hashlib.sha256(xx[:,1:].tobytes()).hexdigest())
def one(r,tmp,pool):
    if r.get('weights'):
        import adapters
        model,tok,proj=adapters.load(r,tmp)
    elif r['model'].startswith('OpenELM'):
        import openelm
        model,tok=openelm.load(r,tmp);proj=openelm.projections
    else:
        model,tok,proj=native_load(r,tmp)
    print('EVAL',r['model'],r['step'],type(model).__name__,flush=True)
    evaluation=score(model,tok)
    print('PPL',evaluation['ppl'],flush=True)
    alt=None
    if model.config.bos_token_id is not None and r['family'] in ('Ettin','BabyLM GPT2','BabyLM Llama','BabyLM multilingual','CHILDES','Aquila','TinyStories Qwen3','Tri'):
        alt=score(model,tok,bos=True)
        assert alt["labels_sha"]==evaluation["labels_sha"]
        print("BOS",r["model"],r["step"],alt["ppl"],flush=True)
    inputs=list(proj(model))
    B=model.config.num_hidden_layers
    if model.config.model_type in ('gpt2','gpt_neox'):
        assert B>0 and len(inputs)==6*B and {(i,role) for i,role,w in inputs}=={(i,role) for i in range(B) for role in ['K','Q','V','O','up','down']}
    else:
        assert B>0 and len(inputs)==7*B and {(i,role) for i,role,w in inputs}=={(i,role) for i in range(B) for role in ['K','Q','V','O','up','gate','down']}
    # Bound the number of copies queued for the SVD workers.
    fits=[]
    for index in range(0,len(inputs),6):
        batch=[(i,role,w.double().cpu().numpy()) for i,role,w in inputs[index:index+6]]
        fits.extend(y for group in pool.map(fit,batch) for y in group)
    assert len(fits)==len(inputs)*2
    return dict(**r,**evaluation,bos_eval=alt,fits=fits,ww=os.environ['WW_REF'])
def run(model,shard,workers,steps=None):
    out=Path('out')/model;out.mkdir(exist_ok=True,parents=True)
    rows=[r for r in csv.DictReader(open('plan.csv')) if r['model']==model]
    if steps:rows=[r for r in rows if int(r['step']) in steps]
    assert rows
    print('MODEL',model,'SHARD',shard,flush=True)
    with ProcessPoolExecutor(max_workers=3) as pool:
        list(pool.map(abs,[-1,-2,-3]))
        for row in rows[shard::workers]:
            row['step']=int(row['step'])
            for attempt in range(3):
                try:
                    with tempfile.TemporaryDirectory() as folder:
                        z=one(row.copy(),Path(folder),pool)
                    with gzip.open(out/(str(z['step'])+'.json.gz'),'wt') as f:json.dump(z,f,allow_nan=False)
                    print('RESULT',model,z['step'],z['ppl'],z['target_sha'],len(z['fits']),flush=True)
                    break
                except Exception as exc:
                    traceback.print_exc()
                    if isinstance(exc,(AssertionError,ImportError,ValueError,TypeError,AttributeError,KeyError)) or attempt==2:
                        (out/(row['tag']+'.error.txt' if row['tag'] else str(row['step'])+'.error.txt')).write_text(traceback.format_exc()[-1500:]);break
                    time.sleep(4*(attempt+1))
    (out/('done-%s'%shard)).write_text(model)
if __name__=='__main__':
    run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),list(map(int,sys.argv[4:])))

