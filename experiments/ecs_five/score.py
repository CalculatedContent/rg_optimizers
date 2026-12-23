from pathlib import Path
import os,sys,json,time,hashlib
import torch
import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM
t0=time.monotonic()
def log(*args): print(round(time.monotonic()-t0,2),*args,flush=True)
def load(name):
    folder=Path(os.environ.get('MODEL_DIR','models'))/name
    tokenizer=Tokenizer.from_file(str(folder/'tokenizer.json'))
    raw='\n\n'.join(pq.read_table('test.parquet').column('text').to_pylist())
    tokens=torch.tensor(tokenizer.encode(raw,add_special_tokens=False).ids)
    model,info=AutoModelForCausalLM.from_pretrained(str(folder),local_files_only=True,torch_dtype=torch.float32,attn_implementation='eager' if name=='gpt-neo-125m' else 'sdpa',output_loading_info=True,use_safetensors=True)
    model.eval()
    log(name,len(tokens),info)
    assert not info['missing_keys'] and not info['mismatched_keys'] and not info['error_msgs']
    assert not any(not k.endswith(('attn.bias','attention.bias','attention.masked_bias','rotary_emb.inv_freq','attn.masked_bias')) for k in info['unexpected_keys'])
    assert (model.get_input_embeddings().weight is model.get_output_embeddings().weight)==model.config.tie_word_embeddings
    return model,tokens
@torch.inference_mode()
def score(model,tokens,tag,path,n=64):
    # One context provides 256 next-token targets. Boundary tokens are reused only as inputs.
    starts=np.linspace(0,(len(tokens)-1)//256-1,n,dtype=int)*256
    assert len(np.unique(starts))==n
    seq=tokens[torch.tensor(starts)[:,None]+torch.arange(257)]
    preds=[];nll=[]
    for i,b in enumerate(seq.split(2)):
        logits=model(b[:,:-1],use_cache=False).logits.flatten(0,1)
        y=b[:,1:].reshape(-1)
        preds.append(logits.argmax(-1))
        nll.append(torch.nn.functional.cross_entropy(logits,y,reduction='none'))
        del logits
        if i in (0,7):log(tag,'blocks',2*i+2)
    y=seq[:,1:].numpy();p=torch.cat(preds).numpy().reshape(y.shape)
    l=torch.cat(nll).numpy().reshape(y.shape)
    assert np.isfinite(l).all()
    np.savez(path/(tag+'.npz'),starts=starts,truth=y,pred=p,nll=l)
    v=dict(targets=y.size,correct=int((y==p).sum()),accuracy=float((y==p).mean()),nll=l.mean(dtype=float),ppl=np.exp(l.mean(dtype=float)))
    log(tag,v)
    (path/(tag+'.json')).write_text(json.dumps(v,indent=2))
if __name__=='__main__':
    name=sys.argv[1];m,t=load(name);p=Path('scores')/name;p.mkdir(parents=True,exist_ok=True)
    score(m,t,'dense',p)
