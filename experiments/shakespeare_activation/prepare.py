"""Verify two archived Shakespeare checkpoints and extract training input moments."""
import hashlib
import json
from pathlib import Path
import sys
import zipfile

import numpy as np
import torch
import common as base
from corpus import ensure_corpus
from read_pt import checkpoints

SOURCE = Path(base.__file__).resolve().parents[2]
ROLES = ('Q','K','V','O','FC1','FC2')
NAMES = ('attn.c_attn','attn.c_proj','mlp.c_fc','mlp.c_proj')


def corpus():
    return base.load_data(ensure_corpus(SOURCE))


def model(state):
    net = base.GPT(base.GPTConfig(**base.ARCHITECTURE))
    net.load_state_dict({k:torch.from_numpy(a.copy()) for k,a in state.items()}, strict=True)
    return net.eval()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_source(arm):
    if arm == 'sgdm':
        path = Path('sgdm/seed_1340/final.npz')
        assert digest(path) == '0829c15d7c0d0bbc593e4647e55d828fcb0a3f987f5bbe077616479cd3ff46fc'
        with np.load(path, allow_pickle=False) as f:
            return dict(f),20000,1.5164167557364803
    assert arm == 'adamw'
    with zipfile.ZipFile(next(Path('long').rglob('checkpoint_100000.zip'))) as z:
        ck, = [c for _,c in checkpoints(z) if c['progress']['best_step']==24000]
    assert ck['identity']['seed']==1340 and ck['identity']['arm'] in ('native','adamw')
    s = ck['progress']['best_state']
    sha = hashlib.sha256(b''.join(w.tobytes() for k,w in sorted(s.items())
        if w.ndim==2 and k.endswith('weight') and k!='lm_head.weight')).hexdigest()
    assert sha == '2edb4839db020c74db2155986c553e0d22753a0a5490406a809c9aa0fe5478f3'
    return s,24000,1.45931207555


@torch.no_grad()
def prepare(arm):
    torch.set_num_threads(1)
    state,step,ref = load_source(arm)
    assert np.array_equal(state['transformer.wte.weight'],state['lm_head.weight'])
    net = model(state)
    data = corpus()
    val = base.full_eval(net,data['validation'])
    print(arm,step,'dense validation',val,flush=True)
    assert abs(val['loss_nats_per_character']-ref)<1e-5
    # 1,024 disjoint windows taken uniformly across training text, no labels.
    tr = data['train']
    windows = np.linspace(0,len(tr)//64-1,1024,dtype=int)
    assert len(np.unique(windows)) == 1024
    xs = torch.tensor(tr[:len(tr)//64*64].reshape(-1,64)[windows].astype(np.int64))
    moments, hooks = {}, []
    def hook(name):
        def record(mod,inp,out):
            x = inp[0].reshape(-1,mod.in_features).double()
            mat = x.T @ x
            if name not in moments:
                moments[name] = mat
            else:
                moments[name] += mat
        return record
    for b,block in enumerate(net.transformer.h):
        for loc in NAMES:
            hooks.append(block.get_submodule(loc).register_forward_hook(hook(f'{b}.{loc}')))
    for x in xs.split(32):
        net(x)
    for h in hooks:
        h.remove()
    assert len(moments)==16
    out = Path('prepared')
    out.mkdir(exist_ok=True)
    np.savez(out/'moments.npz', **{k:v.numpy()/xs.numel() for k,v in moments.items()})
    np.savez(out/'state.npz',**state)
    meta = dict(optimizer=arm,seed=1340,step=step,validation=val,calibration_tokens=xs.numel(),
        source_validation_nll=ref,corpus_sha=base.INPUT_SHA,model_sha=base.MODEL_SHA,
        params=sum(p.numel() for p in net.parameters()),torch=torch.__version__,numpy=np.__version__,
        state_sha=digest(out/'state.npz'),moment_sha=digest(out/'moments.npz'))
    (out/'metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(meta,flush=True)


if __name__=='__main__':
    prepare(sys.argv[1])
