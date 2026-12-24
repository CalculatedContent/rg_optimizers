"""Load pinned files only. No Hub code. Projection roles follow native head layouts."""
import torch,hashlib,json,base64,unicodedata
from pathlib import Path
def digest(f):
    with open(f,'rb') as s:return hashlib.file_digest(s,'sha256').hexdigest()
def split(model):
    kind=model.config.model_type
    if kind=='gpt2':
        for i,b in enumerate(model.transformer.h):
            q,k,v=b.attn.c_attn.weight.detach().T.chunk(3,0)
            for name,t in zip(['Q','K','V','O','up','down'],[q,k,v,b.attn.c_proj.weight.T,b.mlp.c_fc.weight.T,b.mlp.c_proj.weight.T]):
                yield i,name,t.detach()
    elif kind=='gpt_neox':
        for i,b in enumerate(model.gpt_neox.layers):
            att=b.attention
            h=model.config.num_attention_heads
            d=model.config.hidden_size
            packed=att.query_key_value.weight.detach().reshape(h,3,d//h,d)
            q,k,v=[packed[:,j].reshape(d,d) for j in range(3)]
            for name,t in zip(['Q','K','V','O','up','down'],[q,k,v,att.dense.weight,b.mlp.dense_h_to_4h.weight,b.mlp.dense_4h_to_h.weight]):
                yield i,name,t.detach()
    else:
        from measure import standard
        yield from standard(model)
def load(r,folder):
    from transformers import AutoModelForCausalLM,PreTrainedTokenizerFast,GPT2TokenizerFast
    from huggingface_hub import hf_hub_download
    repo,sha=r['repo'],r['revision']
    prefix=r.get('subdir','')
    tmp=folder/prefix
    def dl(f):return Path(hf_hub_download(repo,prefix+f,revision=sha,local_dir=folder))
    w=dl(r['weights'])
    r['weights_sha256']=digest(w)
    config=dl('config.json')
    r['config_sha256']=digest(config);r['config']=json.loads(config.read_text())
    tokfile=r['tokenizer']
    if tokfile=='tokenizer.json':
        p=dl(tokfile);tok=PreTrainedTokenizerFast(tokenizer_file=str(p))
    elif tokfile=='vocab.json':
        p=dl(tokfile);m=dl('merges.txt');r['merges_sha256']=digest(m)
        tok=GPT2TokenizerFast(vocab_file=str(p),merges_file=str(m))
    elif tokfile=='tokenizer.model':
        import sentencepiece
        p=dl(tokfile);s=sentencepiece.SentencePieceProcessor(model_file=str(p))
        class SP:
            def encode(self,text,**kw):return s.encode(text,out_type=int)
        tok=SP()
    elif tokfile=='qwen.tiktoken':
        import tiktoken
        p=dl(tokfile)
        ranks={base64.b64decode(k):int(i) for k,i in (line.split() for line in p.read_bytes().splitlines() if line)}
        pat=r"""(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"""
        s=tiktoken.Encoding(name='aq',pat_str=pat,mergeable_ranks=ranks,special_tokens={})
        class AQ:
            def encode(self,text,**kw):return s.encode_ordinary(unicodedata.normalize('NFC',text))
        tok=AQ()
    else:raise ValueError(tokfile)
    r['tokenizer_sha256']=digest(p)
    kind=r['config']['model_type']
    assert kind in ('gpt2','gpt_neox','mistral','llama','gemma','qwen3'),kind
    if r['family']=='Tri':
        from safetensors.torch import load_file
        from transformers import LlamaForCausalLM,LlamaConfig
        state=load_file(str(w),device='cpu')
        ein,h=state['model.embed_tokens.weight'].shape
        eout,h2=state['lm_head.weight'].shape
        cfg=LlamaConfig.from_dict(r['config'])
        assert h==h2==cfg.hidden_size and not cfg.tie_word_embeddings
        assert ein in [128000,128128] and eout in [128000,128128]
        r['native_vocab_rows']={'embedding':ein,'head':eout,'config':cfg.vocab_size}
        cfg.vocab_size=ein
        cfg._attn_implementation='sdpa'
        model=LlamaForCausalLM(cfg)
        if ein!=eout:model.lm_head=torch.nn.Linear(h,eout,bias=False)
        model.load_state_dict(state,strict=True)
        assert torch.equal(model.lm_head.weight,state['lm_head.weight'].float())
        assert torch.equal(model.model.embed_tokens.weight,state['model.embed_tokens.weight'].float())
        print('TRI NATIVE ROWS',r['native_vocab_rows'],flush=True)
        return model.eval(),tok,split
    backend='eager' if kind=='gpt2' else 'sdpa'
    model,info=AutoModelForCausalLM.from_pretrained(str(tmp),local_files_only=True,trust_remote_code=False,weights_only=True,dtype=torch.float32,attn_implementation=backend,output_loading_info=True)
    for field in ['missing_keys','unexpected_keys','mismatched_keys','error_msgs']:
        assert not info.get(field),(field,info[field])
    return model.eval(),tok,split
