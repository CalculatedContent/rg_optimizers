"""Model adapters from ww_newfamilies at 632eb86. All campaigns share this loader."""
import hashlib, json, math
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch

def safe_get(url):
    import requests
    r = requests.get(url, timeout=90)
    r.raise_for_status()
    return r

def projections(model):
    kind=model.config.model_type
    if kind=='gpt2':
        for i,b in enumerate(model.transformer.h):
            q,k,v=b.attn.c_attn.weight.detach().T.chunk(3,0)
            for role,t in zip(('Q','K','V','O','up','down'),(q,k,v,b.attn.c_proj.weight.T,b.mlp.c_fc.weight.T,b.mlp.c_proj.weight.T)):
                yield i,role,t.detach()
    elif kind=='modernbert-decoder':
        for i,b in enumerate(model.model.layers):
            a,f=b.attn,b.mlp
            up,gate=f.Wi.weight.detach().chunk(2,0)
            for role,t in zip(('Q','K','V','O','up','gate','down'),(a.q_proj.weight,a.k_proj.weight,a.v_proj.weight,a.Wo.weight,up,gate,f.Wo.weight)):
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
    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForCausalLM,PreTrainedTokenizerFast, GPT2TokenizerFast
    repo,sha,sub=r['repo'],r['sha'],r['subdir']
    if repo == 'OpenLLM-France/Luciole-1B-Base':
        import luciole
        return luciole.load(r, base)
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
        folder=base/('weights' if (source,ref)==(repo,sha) else 'aux')
        if name=='model.safetensors' and source.startswith('stage-babylm/'):
            # Verify both direct downloads against the same immutable revision.
            import requests
            folder.mkdir(exist_ok=True)
            expected=r.get('expected_lfs') or ''
            if not expected:
                with requests.head('https://huggingface.co/'+source+'/resolve/'+ref+'/'+name,allow_redirects=False,timeout=40) as meta:
                    meta.raise_for_status()
                    expected=meta.headers.get('x-linked-etag','').strip('"')
            if len(expected)!=64:raise ValueError("No 64-digit LFS identifier")
            r['expected_lfs']=expected
            dest=folder/name
            for suffix in ('','?download=true'):
                try:
                    with requests.get('https://huggingface.co/'+source+'/resolve/'+ref+'/'+name+suffix,stream=True,timeout=90) as resp:
                        resp.raise_for_status()
                        with dest.open('wb') as out:
                            for chunk in resp.iter_content(1024**2):
                                out.write(chunk)
                                if out.tell()>60000000:raise ValueError("Stage file exceeds size range")
                    if digest(dest)==expected:return dest
                except requests.RequestException:
                    if suffix:raise ValueError("Stage download failed on both requests")
            raise ValueError("Weight SHA256 mismatch on both downloads")
        return Path(hf_hub_download(source,name,revision=ref,local_dir=folder))
    if repo.startswith('YifeiZuo/'):
        import parallax
        return parallax.load(r,base)
    if repo.startswith("davidheineman/nanogpt-"):
        import ngpt
        return ngpt.load(r,base)
    if r.get('family') == 'Dynamic ALiBi':
        import dynamic_alibi
        return dynamic_alibi.load(r, dl)
    if r.get('family') in ['FrankLM','TinyTransformer','PyraLM'] or repo=='SimpleStories/SimpleStories-125M':
        raise ValueError("No validated forward pass and tokenizer for this projection-only adapter")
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
    if repo.startswith('mohdelgaar/gpt-neox-'):
        import neox_data
        return neox_data.load(r,base,dl,names)
    if r.get("family") in ("AKIO","Lab Tiny PT-BR"):
        import compact
        return compact.load(r,base,dl,names)
    paths=sorted(f for f in names if f.startswith(sub+'model') and '/' not in f[len(sub):] and f.endswith('.safetensors'))
    if not paths:paths=[sub+'pytorch_model.bin']
    assert all(f in names for f in paths), (paths,sorted(names)[:5])
    cfg=dl(sub+'config.json')
    if len(paths)>1:dl(sub+'model.safetensors.index.json')
    r['config_sha256']=digest(cfg);c=json.loads(cfg.read_text())
    kind=c['model_type'];r['architecture']=kind
    if repo.startswith('stage-babylm/'):
        # Some intermediate commits package an unrelated width/depth config.
        # Validate the pinned publisher's config against the requested layout.
        import re
        match=re.fullmatch(r"stage-babylm/llama-(\d+)-(\d+)L",repo)
        assert match and kind=='llama'
        layout=tuple(map(int,match.groups()))
        corrected=dl('config.json',repo,r['main'])
        native=json.loads(corrected.read_text())
        assert native['model_type']=='llama'
        assert (native['hidden_size'],native['num_hidden_layers'])==layout
        r['supplied_layout']=[c['hidden_size'],c['num_hidden_layers']]
        r['config_repair']=tuple(r['supplied_layout']) != layout
        r['effective_config_source']=repo+'@'+r['main']
        r['effective_config_sha256']=digest(corrected)
        cfg.write_bytes(corrected.read_bytes()); c=native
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
    assert kind in ['gpt2','gpt_neox','olmo2','bloom','llama','qwen3','qwen2','mistral','gemma','gemma2','opensci','nanochat_gpt','pico_decoder','anvaya','smollm3','olmo3','modernbert-decoder'],kind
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
        if not {ts+'vocab.json', ts+'merges.txt'} <= names:
            raise ValueError("No compatible tokenizer files at " + r['tok_source'])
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
    if r.get("expected_lfs") and r['weights_sha256']!=r['expected_lfs']:
        raise ValueError("Weight SHA256 differs from pinned LFS object")
    if r['family']=='BBO-Pile' and r.get('reuse_from'):
        # The publisher's conversion uses the LitGPT training rope_base. Some
        # exports retain a stale top-level default alongside the trained base.
        import csv
        with Path(__file__).with_name('bbo_resume.csv').open() as stream:
            pin, = [x for x in csv.DictReader(stream) if (x['repo'], x['sha']) == (repo, sha)]
        keys=('config_sha256','weights_sha256','tokenizer_sha256','token_repo','token_sha')
        if kind!='qwen3' or c['vocab_size']!=1069 or any(pin[k]!=r[k] for k in keys):
            raise ValueError('BBO-Pile weights, architecture or tokenizer differ from verified sources')
        theta=int(pin['publisher_rope_base'])
        if theta!=1000000 or (c.get('rope_parameters') or {}).get('rope_theta',c['rope_theta'])!=theta:
            raise ValueError('BBO-Pile rotary metadata differs from publisher training configuration')
        r.update(supplied_theta=c['rope_theta'],rope_theta=theta,effective_config_source=pin['publisher_config'],
                 evaluation_metadata='WikiText-2 transfer only. Tokenizer for optimization trajectories.')
        c['rope_theta']=theta
        cfg.write_text(json.dumps(c))
        r['effective_config_sha256']=digest(cfg)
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
    model,inf=AutoModelForCausalLM.from_pretrained(str(cfg.parent),local_files_only=True,trust_remote_code=False,weights_only=True,dtype=('auto' if float(r['nominal_M'])>=3000 else torch.float32),attn_implementation=('eager' if kind in ('gpt2','bloom') else 'sdpa'),output_loading_info=True)
    if kind=='modernbert-decoder':
        # Transformers 4.57.3 uses the same rotary configuration for both
        # attention types, so reject any divergent local/global bases.
        assert c['global_rope_theta']==c['local_rope_theta']
        assert model.config.global_rope_theta==c['global_rope_theta']
        assert model.config.local_rope_theta==c['local_rope_theta']
        assert model.config.layer_types==c['layer_types']
        assert model.config.sliding_window==c['local_attention']//2
        assert model.config.num_hidden_layers==c['num_hidden_layers']==int(r['expected_depth'])
        assert model.config.hidden_size==int(r['expected_width'])
        assert float(r['nominal_M']) in (17,32,68,150,400,1000)
        r.update(parameters=sum(p.numel() for p in model.parameters()),
                 rope_theta=model.config.global_rope_theta,
                 local_rope_theta=model.config.local_rope_theta,
                 sliding_window=model.config.sliding_window)
        assert model.get_input_embeddings().weight.data_ptr()==model.get_output_embeddings().weight.data_ptr()
    if kind=='llama':
        r['rope_theta']=model.config.rope_theta
        assert r['rope_theta']==c.get('rope_theta',10000)
    for k in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs'):
        assert not inf.get(k),(k,inf[k][:5])
    if repo.startswith('stage-babylm/'):
        r['parameters']=sum(p.numel() for p in model.parameters())
        assert r['parameters']==round(float(r['nominal_M'])*1000000)
    return model.eval(),tok,projections
def h(x):return hashlib.sha256(x.astype('<i8').tobytes()).hexdigest()
@torch.inference_mode()
def evaluate(model,tok,r,text):
    ids=np.array(tok.encode(text,add_special_tokens=False),dtype='<i8')
    width=int(r['context']);count=16384//width
    starts=np.linspace(0,len(ids)-width-1,count,dtype=int)
    assert count*width==16384 and np.diff(starts).min()>width
    raw=np.stack([ids[i:i+width+1] for i in starts])
    x=torch.from_numpy(raw.copy())
    if r['bos']!='':x[:,0]=int(r['bos'])
    nll=[]
    torch.set_num_threads(3)
    big=float(r['nominal_M'])>=3000
    if big:
        import memory
        nll=memory.evaluate(model,x)
    for a in ([] if big else x):
        if r['architecture'] in ('bloom','llama','qwen3','nemotron') and model.config.vocab_size>=120000:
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
