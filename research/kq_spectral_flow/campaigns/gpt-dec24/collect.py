"""Load pinned weights. All analysis is performed by WeightWatcher."""
import sys, os, re, json, hashlib, traceback, tempfile, random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
import weightwatcher as ww

def matrices(sd):
    heads = {}
    for name, w in sd.items():
        if not re.search(r'(?:blocks|transformer\.h)\.\d+\.',name):
            continue
        if not name.endswith('.weight') or not torch.is_tensor(w) or w.ndim != 2 or min(w.shape)<2:
            continue
        w = w.detach().float()
        m = re.fullmatch(r'(.+)\.heads\.(\d+)\.(key|query|value)\.weight',name)
        if m:
            heads.setdefault((m[1],m[3]),{})[int(m[2])] = w
        elif name.endswith(('.qkv.weight','.c_attn.weight')):
            if w.shape[1] == 3*w.shape[0]:
                w = w.T
            assert w.shape[0]==3*w.shape[1], name
            for label,p in zip(('query','key','value'),w.chunk(3,0)):
                yield name[:-7]+'.'+label,p
        else:
            yield name[:-7],w
    for (base,kind),parts in heads.items():
        w = torch.cat([parts[j] for j in range(len(parts))])
        assert w.shape[0]==w.shape[1]
        yield base+'.'+kind,w

def load_model(file):
    sd = load_file(str(file)) if file.suffix=='.safetensors' else torch.load(file,map_location='cpu',weights_only=True)
    for k in ('model_state_dict','state_dict','model'):
        if isinstance(sd.get(k),dict):
            sd = sd[k]
            break
    model = nn.Module()
    names = {}
    for name,w in matrices(sd):
        label = name.replace('.','_')
        assert label not in names
        layer = nn.Linear(w.shape[1],w.shape[0],bias=False,device='meta')
        layer.weight = nn.Parameter(w.contiguous(),requires_grad=False)
        model.add_module(label,layer)
        names[label] = [name,list(w.shape)]
    for role in ('query','key'):
        assert any(n.endswith(('_'+role,'_c_'+role[0])) for n in names),list(names)[:8]
    return model,names

def digest(p):
    with open(p,'rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def run(i):
    row = json.loads(Path('queue.json').read_text())[i-1]
    out = Path('out')
    out.mkdir(exist_ok=True)
    failures = 0
    for j,path in enumerate(row['paths']):
        base = out / f'{i:02d}-{j:03d}'
        meta = dict(repo=row['repo'],revision=row['revision'],path=path,
                    ww_version=ww.__version__,code=os.getenv('GITHUB_SHA'),attempt=os.getenv('GITHUB_RUN_ATTEMPT'),
                    run=os.getenv('GITHUB_RUN_ID'),frames={},errors=[])
        print(meta,flush=True)
        try:
            with tempfile.TemporaryDirectory() as cache:
                f = Path(hf_hub_download(row['repo'],path,revision=row['revision'],cache_dir=cache))
                meta['sha256']=digest(f)
                model,names=load_model(f)
            meta['matrices']=names
            for package in ('ww','sharp_mp'):
                try:
                    random.seed(42)
                    torch.manual_seed(42)
                    np.random.seed(42)
                    df=ww.WeightWatcher(model=model).analyze(pl_package=package,ERG=True,traps=True,
                                                           plot=False,min_evals=50)
                    assert df is not None and len(df)>0
                    target=Path(str(base)+'-'+package)
                    df.to_pickle(str(target)+'.pkl')
                    csv=target.with_suffix('.csv')
                    df.to_csv(csv,index=False)
                    meta['frames'][package]=dict(rows=len(df),sha256=digest(csv),file=csv.name,
                                                 finite_alpha=int(np.isfinite(df.alpha).sum()))
                    print(package,meta['frames'][package],list(df),flush=True)
                    assert {'alpha','ERG_gap','num_traps'} <= set(df),list(df)
                    assert len(df)==len(names),(len(df),len(names))
                except Exception:
                    meta['errors'].append(package+': '+traceback.format_exc())
            del model
        except Exception:
            meta['errors'].append(traceback.format_exc())
        if meta['errors']:
            failures+=1
            print(meta['errors'],flush=True)
        base.with_suffix('.json').write_text(json.dumps(meta,indent=2))
    if failures:
        raise SystemExit(f'{failures} incomplete snapshots')
if __name__=='__main__':
    run(int(sys.argv[1]))
