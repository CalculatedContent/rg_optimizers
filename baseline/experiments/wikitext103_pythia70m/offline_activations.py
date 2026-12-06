"""Fixed held-out CPU forward probes; never touches the training RNG or XLA."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch
from transformers import GPTNeoXConfig, GPTNeoXForCausalLM
from diagnostics import stats, KEYS, sampled_quantiles, write

def summary(x):
    x=x.detach().float()
    out=dict(zip(KEYS,stats(x).tolist()))
    z=sampled_quantiles(x,16384)
    z=z[torch.isfinite(z)]
    out["sample_quantiles"]=dict(zip(("p01","p50","p95","p99","p999"),torch.quantile(z,torch.tensor([.01,.5,.95,.99,.999])).tolist())) if z.numel() else {}
    out["fraction_abs_gt_10_rms"]=float((x.abs()>10*out["rms"]).float().mean())
    return out

@torch.inference_mode()
def analyze(root,threads):
    torch.set_num_threads(threads)
    protocol=json.loads((root/"protocol.json").read_text())
    cfg=GPTNeoXConfig.from_dict(protocol["model"])
    cfg._attn_implementation="eager"
    cfg.use_cache=False
    ctx=protocol["recipe"]["context"]
    data=np.memmap(root.parent.parent/"data"/"validation.bin",dtype="<u2",mode="r")
    # Same 4 contiguous held-out sequences for every optimizer and checkpoint.
    ids=torch.from_numpy(np.array(data[:4*ctx],dtype=np.int64)).reshape(4,ctx)
    model=GPTNeoXForCausalLM(cfg).eval()
    activations={}
    handles=[]
    def hook(name):
        def record(module,inputs,output):
            x=output[0] if isinstance(output,(tuple,list)) else output
            if isinstance(x,torch.Tensor): activations[name]=summary(x)
        return record
    for name,module in model.named_modules():
        if name.startswith("gpt_neox.layers.") and (len(name.split("."))==3 or name.endswith((".attention",".mlp",".input_layernorm",".post_attention_layernorm",".dense_h_to_4h",".dense_4h_to_h",".query_key_value"))):
            handles.append(module.register_forward_hook(hook(name)))
    for path in sorted(root.glob("step-*.pt")):
        target=root/"activation_records"/(path.stem+".json")
        if target.exists(): continue
        t=time.monotonic()
        ck=torch.load(path,map_location="cpu",weights_only=True)
        step=ck["metrics"]["step"]
        model.load_state_dict(ck["model"])
        del ck
        activations.clear()
        out=model.gpt_neox(input_ids=ids,output_attentions=True,use_cache=False,return_dict=True)
        attention=[]
        if out.attentions is None or len(out.attentions)!=cfg.num_hidden_layers:
            raise RuntimeError("Eager attention probe did not return every layer")
        for i,a in enumerate(out.attentions):
            a=a.float()
            entropy=-(a*a.clamp_min(1e-30).log()).sum(-1)
            normalized=entropy/torch.arange(1,ctx+1).float().log().clamp_min(1e-12)
            attention.append(dict(layer=i,entropy=summary(entropy),normalized_entropy=summary(normalized[...,1:]),max_probability=summary(a.max(-1).values)))
        write(target,dict(step=step,split="validation",token_offset=0,sequences=4,context=ctx,activations=activations,attention=attention,elapsed_seconds=time.monotonic()-t))
        print("ACTIVATIONS",step,flush=True)
    for h in handles: h.remove()

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("run_dir",type=Path)
    p.add_argument("--threads",type=int,default=8)
    a=p.parse_args()
    analyze(a.run_dir,a.threads)
